"""Streamed scenes in the 3D view (a world loaded around the camera, e.g. S.T.A.L.K.E.R. 2's World Partition map):
a stream object (a plugin's, see plugins/unreal5/world.py) works in its own thread; the view sends it the camera
several times a second and takes its events - ("add", key, meshes), ("remove", key), ("status", text).

Pieces go to the end of the scene's vertex and index arrays (kept with room to grow, the card's buffers as big) and
are drawn by texture: every piece's triangles of one texture join one batch (one glMultiDrawElements over the cells in
view), so thousands of pieces stay a few hundred batches. A removed piece leaves a hole; when holes take a good part
of the arrays (or the room runs out) the live pieces are packed into new arrays, sent to new buffers a slice per frame
while the old ones are still drawn, and swapped in at once. Streamed triangles are not pickable."""
import time

import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtOpenGL import QOpenGLBuffer

from . import scene as sc

STREAM_V, STREAM_I = 6 << 20, 36 << 20      # room for streamed geometry: vertices, indices
TICK_MS = 100
APPLY_S = 0.03                               # time per tick for taking pieces in
HOLES = 0.35                                 # share of holes that packs the arrays
SLICE = 8 << 20


class StreamMixin:
    _stream = None
    _swap = None
    _sstatus = ""

    # ---- start / stop
    def set_stream(self, stream, speed=25.0):
        self.stop_stream()
        self._stream = stream
        self._skeys, self._sgroups, self._sdirty, self._sbatch = {}, {}, set(), {}
        self._sholes = [0, 0]
        self._sready = False
        self._swap = None
        self._sstatus = ""
        self._spend = []
        self.speed = speed
        stream.start()
        self._stimer = QTimer(self)
        self._stimer.setInterval(TICK_MS)
        self._stimer.timeout.connect(self._stream_tick)
        self._stimer.start()

    def stop_stream(self):
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:  # noqa: BLE001
                pass
            self._stimer.stop()
            self._stimer.deleteLater()
        self._stream = None
        self._swap = None
        self._sstatus = ""

    @property
    def streaming(self):
        return self._stream is not None

    # ---- the view -> the stream; events -> the scene
    def _stream_view(self):
        cam = self.cams[0]
        d = self._dir(cam)
        rects = self._rects()
        _x, _y, w, h = rects[0]
        return {"eye": (cam.eye.x(), cam.eye.y(), -cam.eye.z()), "dir": (d.x(), d.y(), -d.z()),
                "fov": np.radians(60.0), "aspect": max(1, w) / max(1, h)}

    def _stream_tick(self):
        s = self._stream
        if s is None or self._scene is None:
            return
        s.update(self._stream_view())
        if not self._gpu or self._up or self._vbo is None:
            return                     # the scene's first upload is still going
        if not self._sready:
            self._stream_init()
        if self._swap is not None:
            self.update()
            return
        end = time.time() + APPLY_S
        changed = False
        while time.time() < end:
            ev = self._spend.pop(0) if self._spend else (s.events(1) or [None])[0]
            if ev is None:
                break
            if ev[0] == "status":
                self._sstatus = ev[1]
                changed = True
            elif ev[0] == "remove":
                self._stream_remove(ev[1])
                changed = True
            elif ev[0] == "add":
                if not self._stream_add(ev[1], ev[2]):
                    self._spend.insert(0, ev)      # no room: packed first, then taken
                    self._stream_pack()
                    break
                changed = True
        if changed:
            self._stream_batches()
            sv = self._sv_used
            if self._sholes[0] > HOLES * max(sv, 1) and sv > (1 << 20) and self._swap is None:
                self._stream_pack()
            self.update()

    # ---- arrays with room
    def _stream_init(self):
        """the scene's arrays get room for the stream, the card's buffers as big (the base scene is small)"""
        sc_ = self._scene
        nv, ni = len(sc_["v"]), len(sc_["i"])
        self._sbase = (nv, ni, list(sc_["batches"]))
        self._salloc(nv + STREAM_V, ni + STREAM_I, nv, ni)
        self._sv[:nv] = sc_["v"]
        self._si[:ni] = sc_["i"]
        self._sync_views()
        self.makeCurrent()
        self._drop_buffers()
        self._vbo, self._ibo = self._new_buffers()
        for buf, arr in ((self._vbo, self._sv[:nv]), (self._ibo, self._si[:ni])):
            buf.bind()
            if len(arr):
                buf.write(0, arr.tobytes(), arr.nbytes)
        self.doneCurrent()
        self._sready = True

    def _salloc(self, cap_v, cap_i, nv, ni):
        self._sv = np.zeros(cap_v, sc.VERTEX)
        self._si = np.zeros(cap_i, np.uint32)
        self._sv_used, self._si_used = nv, ni

    def _sync_views(self):
        self._scene["v"] = self._sv[:self._sv_used]
        self._scene["i"] = self._si[:self._si_used]

    def _new_buffers(self):
        out = []
        for typ, size in ((QOpenGLBuffer.Type.VertexBuffer, len(self._sv) * 36), (QOpenGLBuffer.Type.IndexBuffer, len(self._si) * 4)):
            b = QOpenGLBuffer(typ)
            b.create()
            b.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            b.bind()
            b.allocate(size)
            out.append(b)
        return out

    # ---- pieces
    def _stream_add(self, key, meshes):
        """-> False when the arrays have no room for it"""
        sc_ = self._scene
        prep = []
        nv = ni = 0
        gx, gz, cell, nx, nz = sc_["grid"]
        for m in meshes:
            tag = (m.get("shader") or "") + " " + (m.get("texture") or "")
            if sc.HIDE_RE.search(tag) or not len(m["pos"]) or not len(m["idx"]):
                continue
            pos = np.asarray(m["pos"], np.float32)
            idx = np.asarray(m["idx"], np.int64).reshape(-1, 3)
            c = pos[idx].mean(1)
            cx = np.clip(((c[:, 0] - gx) / cell).astype(np.int64), 0, nx - 1)
            cz = np.clip(((c[:, 2] - gz) / cell).astype(np.int64), 0, nz - 1)
            tc = (cz * nx + cx).astype(np.int32)
            order = np.argsort(tc, kind="stable")
            tc, idx = tc[order], idx[order]
            prep.append((m, pos, idx, tc, sc.kind_of(m, tag)))
            nv += len(pos)
            ni += len(idx) * 3
        if self._sv_used + nv > len(self._sv) or self._si_used + ni > len(self._si):
            if key in self._skeys:
                self._stream_remove(key)
            return False
        if key in self._skeys:
            self._stream_remove(key)
        segs = []
        new_tex = set()
        for m, pos, idx, tc, kind in prep:
            v0, e0 = self._sv_used, self._si_used
            self._sv[v0:v0 + len(pos)] = sc.records(m)
            self._si[e0:e0 + len(idx) * 3] = (idx + v0).astype(np.uint32).reshape(-1)
            self._sv_used += len(pos)
            self._si_used += len(idx) * 3
            u, st, cnt = np.unique(tc, return_index=True, return_counts=True)
            tri = pos[idx]
            np.minimum.at(sc_["boxes"][:, :3], u, np.minimum.reduceat(tri.min(1), st, 0))
            np.maximum.at(sc_["boxes"][:, 3:], u, np.maximum.reduceat(tri.max(1), st, 0))
            sc_["empty"][u] = False
            tex = sc._fix(m.get("texture"))
            g = (kind, tex, "light" in m)
            segs.append({"v0": v0, "nv": len(pos), "e0": e0, "ne": len(idx) * 3, "g": g, "cells": u.astype(np.int32),
                         "starts": (e0 + st * 3).astype(np.int64), "counts": (cnt * 3).astype(np.int32)})
            self._sgroups.setdefault(g, {}).setdefault(key, []).append(len(segs) - 1)
            self._sdirty.add(g)
            if tex and tex not in self._tex:
                new_tex.add(tex)
            self._appends += [("v", v0, v0 + len(pos)), ("i", e0, e0 + len(idx) * 3)]
        self._skeys[key] = segs
        self._sync_views()
        if new_tex and self.resolver:
            self._load_more(sorted(new_tex))
        return True

    def _stream_remove(self, key):
        segs = self._skeys.pop(key, None)
        if not segs:
            return
        for s in segs:
            grp = self._sgroups.get(s["g"])
            if grp is not None:
                grp.pop(key, None)
                if not grp:
                    self._sgroups.pop(s["g"], None)
            self._sdirty.add(s["g"])
            self._sholes[0] += s["nv"]
            self._sholes[1] += s["ne"]

    def _stream_batches(self):
        """one batch per texture over all pieces; the scene's own batches first"""
        cache = getattr(self, "_sbatch", {})
        for g in self._sdirty:
            grp = self._sgroups.get(g)
            if not grp:
                cache.pop(g, None)
                continue
            segs = [self._skeys[k][i] for k, lst in grp.items() for i in lst]
            kind, tex, lit = g
            cache[g] = {"tint": None, "zkind": None, "tex": [tex, "", "", "", "", "", "", ""], "kind": kind, "lit": lit,
                        "grass": False, "lm_sun": 1.0, "dscale": 1.0, "dmode": 0, "first": 0, "count": 0, "vfirst": 0,
                        "vcount": 0, "merged": True, "cells": np.concatenate([s["cells"] for s in segs]),
                        "starts": np.concatenate([s["starts"] for s in segs]),
                        "counts": np.concatenate([s["counts"] for s in segs])}
        self._sdirty = set()
        self._sbatch = cache
        bl = list(self._sbase[2]) + sorted(cache.values(), key=lambda b: (b["kind"], b["tex"][0]))
        self._scene["batches"] = bl
        if self._gpu:
            self._gpu = bl

    # ---- packing the live pieces into new arrays (sent while the old ones are drawn)
    def _stream_pack(self):
        if self._swap is not None:
            return
        nv0, ni0, _b = self._sbase
        live_v = nv0 + sum(s["nv"] for segs in self._skeys.values() for s in segs)
        live_i = ni0 + sum(s["ne"] for segs in self._skeys.values() for s in segs)
        need_v = sum(len(m["pos"]) for ev in self._spend if ev[0] == "add" for m in ev[2])
        need_i = sum(len(m["idx"]) * 3 for ev in self._spend if ev[0] == "add" for m in ev[2])
        cap_v = max(len(self._sv), int((live_v + need_v) * 1.4) + (1 << 20))
        cap_i = max(len(self._si), int((live_i + need_i) * 1.4) + (4 << 20))
        V = np.zeros(cap_v, sc.VERTEX)
        I = np.zeros(cap_i, np.uint32)
        V[:nv0] = self._sv[:nv0]
        I[:ni0] = self._si[:ni0]
        pv, pi = nv0, ni0
        moved = {}
        for key, segs in self._skeys.items():
            out = []
            for s in segs:
                V[pv:pv + s["nv"]] = self._sv[s["v0"]:s["v0"] + s["nv"]]
                I[pi:pi + s["ne"]] = self._si[s["e0"]:s["e0"] + s["ne"]] - np.uint32(s["v0"]) + np.uint32(pv)
                n = dict(s)
                n["starts"] = s["starts"] - s["e0"] + pi
                n["v0"], n["e0"] = pv, pi
                pv += s["nv"]
                pi += s["ne"]
                out.append(n)
            moved[key] = out
        self.makeCurrent()
        vbo, ibo = [], []
        for typ, size, dst in ((QOpenGLBuffer.Type.VertexBuffer, cap_v * 36, vbo), (QOpenGLBuffer.Type.IndexBuffer, cap_i * 4, ibo)):
            b = QOpenGLBuffer(typ)
            b.create()
            b.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            b.bind()
            b.allocate(size)
            dst.append(b)
        self.doneCurrent()
        self._swap = {"V": V, "I": I, "pv": pv, "pi": pi, "segs": moved, "vbo": vbo[0], "ibo": ibo[0],
                      "jobs": [[memoryview(V[:pv].view(np.uint8).reshape(-1)), vbo[0], 0],
                               [memoryview(I[:pi].view(np.uint8).reshape(-1)), ibo[0], 0]]}

    def _swap_step(self):
        """paintGL: a slice of the packed arrays to the new buffers; swapped in when all are there"""
        sw = self._swap
        end = time.time() + 0.02
        while sw["jobs"] and time.time() < end:
            data, buf, off = sw["jobs"][0]
            n = min(SLICE, len(data) - off)
            buf.bind()
            if n:
                buf.write(off, data[off:off + n].tobytes(), n)
            sw["jobs"][0][2] += n
            if sw["jobs"][0][2] >= len(data):
                sw["jobs"].pop(0)
        if sw["jobs"]:
            return
        self._drop_buffers()
        self._vbo, self._ibo = sw["vbo"], sw["ibo"]
        self._sv, self._si = sw["V"], sw["I"]
        self._sv_used, self._si_used = sw["pv"], sw["pi"]
        self._skeys = sw["segs"]
        self._sholes = [0, 0]
        self._appends = []
        self._sync_views()
        self._sdirty = set(self._sgroups)
        self._swap = None
        self._stream_batches()
