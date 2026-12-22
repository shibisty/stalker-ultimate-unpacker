"""The streamed World Partition world of S.T.A.L.K.E.R. 2 (WorldMap_WP.umap): the whole landscape as chunks per
landscape component with a level of detail by the distance from the camera (cascades: grid step 1…32 quads, a skirt
against cracks between neighbours), the content cells of the streaming grids loaded around the camera (those in its
view first, finer meshes when it comes close), dropped behind it, and HLOD meshes for the far content until a source
cell is loaded. A port of gmvjs @gmvjs/unreal5 world.ts.

It works in its own thread and talks through a queue: the view calls update(view) with the camera (X-Ray axes,
metres) and drains events() -> ("add", key, meshes) | ("remove", key) | ("status", text). Internally UE axes (cm)."""
import collections
import math
import re
import struct
import threading
import time

import numpy as np

from . import landscape as L
from .game import xr
from .map import Builder, color_tile, grid_of, hlod_actors, light_components, load_map

COARSE = 4
UNITS = 100.0
LODS = ((350, 1), (800, 2), (1700, 4), (3600, 8), (7000, 16))
FAR_STEP = 32
# content grids and their load radius in metres (foliage: trees and bushes only); Terrain cells hold roads and other
# meshes beside the landscape (which the terrain chunks show)
CONTENT = ((r"^Architecture$", 220), (r"^MainGrid$", 160), (r"^Props$", 120), (r"^TreesEnv$", 260),
           (r"^BakedFoliageGridNonDistantTrees$", 200), (r"^Terrain$", 300))
CELL_LODS = ((60, 0), (130, 1), (math.inf, 2))
CONTENT_TRIS = 10_000_000
HLOD = ((r"^HLOD_Architecture$", 2000), (r"^HLOD_MainGrid$", 1600), (r"^HLOD_Props$", 1000), (r"^HLOD_TreesEnv$", 1600))
HLOD_TRIS = 6_000_000
FULL_KEEP = 48


def _rule(rules, name):
    return next((r for rx, r in rules if re.search(rx, name, re.I)), 0)


def to_ue(v):
    """X-Ray (m) -> UE (cm): the inverse of game.xr"""
    return np.array([v[2], v[0], v[1]], np.float64) * UNITS


def world_bounds(quads=8128):
    """the landscape square in X-Ray axes: (lo, hi)"""
    s = quads * UNITS
    lo, hi = xr([0, 0, -5000]), xr([s, s, 15000])
    return np.minimum(lo, hi), np.maximum(lo, hi)


def bounds_mesh(lo, hi):
    """a mesh of two zero-area triangles at the corners: gives a streamed scene its extent (the view's cell grid)"""
    pos = np.array([lo, lo, lo, hi, hi, hi], np.float32)
    k = len(pos)
    return {"pos": pos, "nor": np.tile([[0, 1, 0]], (k, 1)).astype(np.float32), "uv": np.zeros((k, 2), np.float32),
            "uv2": np.zeros((k, 2), np.float32), "light": np.full((k, 4), 255, np.uint8), "sun": np.full(k, 255, np.uint8),
            "lmap": "", "idx": np.array([[0, 1, 2], [3, 4, 5]], np.uint32), "texture": "", "shader": "default",
            "material": "", "inst": np.full(2, -1, np.int32)}


class StalkerWorld:
    def __init__(self, g, folder, grids, quads=8128):
        self.g, self.folder, self.grids, self.quads = g, folder, grids, quads
        self.view = None
        self.comps = {}
        self.full = {}
        self.cells = {}
        self.hlods = {}
        self.terrain_queue = g.package_names(r"/_generated_/terrain_l\d+_x-?\d+y-?\d+$")
        self.terrain_total = len(self.terrain_queue)
        self.out = collections.deque()
        self._cv = threading.Condition()
        self._stop = False
        self._status = ""
        self._thread = None
        self.errors = 0

    # ---- the view's side
    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="ue5-world", daemon=True)
            self._thread.start()

    def update(self, view):
        """view: {"eye": X-Ray (m), "dir": X-Ray, "fov": radians (vertical), "aspect"}"""
        v = {"eye": to_ue(view["eye"]), "dir": to_ue(view["dir"]) / UNITS, "fov": float(view.get("fov", 1.05)),
             "aspect": float(view.get("aspect", 1.6))}
        with self._cv:
            self.view = v
            self._cv.notify()

    def events(self, limit=64):
        out = []
        while self.out and len(out) < limit:
            out.append(self.out.popleft())
        return out

    def stop(self):
        with self._cv:
            self._stop = True
            self._cv.notify()

    def busy(self):
        return self._thread is not None and self._thread.is_alive() and self._busy

    # ---- the worker
    _busy = False

    def _run(self):
        while True:
            with self._cv:
                while not self._stop and self.view is None:
                    self._cv.wait(0.5)
                if self._stop:
                    return
            job = self._next_job()
            if job is None:
                self._busy = False
                self._emit_status()
                with self._cv:
                    if self._stop:
                        return
                    self._cv.wait(0.3)
                continue
            self._busy = True
            try:
                job()
            except Exception:  # noqa: BLE001 - a failed piece stays as it is
                self.errors += 1
            self._emit_status()
            # leave the GUI thread room when the view has not taken what was made
            while len(self.out) > 48 and not self._stop:
                time.sleep(0.02)

    def _emit(self, *ev):
        self.out.append(ev)

    def _emit_status(self):
        s = self.stats()
        if s["terrain_cells"] < s["terrain_total"]:
            text = (f"Ландшафт: {s['terrain_cells']}/{s['terrain_total']} ячеек; содержимое: {s['cells']} ячеек"
                    + (f", в очереди {s['queued']}" if s["queued"] else ""))
        else:
            text = (f"Содержимое: {s['cells']} ячеек, {s['tris'] / 1e6:.1f} млн треугольников; дальний план (HLOD): "
                    f"{s['hlods']}" + (f"; в очереди {s['queued']}" if s["queued"] else ""))
        if text != self._status:
            self._status = text
            self._emit("status", text)

    def stats(self):
        cells = queued = tris = 0
        for c in list(self.cells.values()):
            if c["tris"]:
                cells += 1
                tris += c["tris"]
            if c["state"] == "queued":
                queued += 1
        hl = hl_tris = 0
        for h in list(self.hlods.values()):
            if h["state"] == "queued":
                queued += 1
            for a in h["actors"]:
                if a["shown"]:
                    hl += 1
                    hl_tris += a["tris"]
        return {"terrain": len(self.comps), "terrain_cells": self.terrain_total - len(self.terrain_queue),
                "terrain_total": self.terrain_total, "cells": cells, "queued": queued, "tris": tris, "hlods": hl,
                "hlod_tris": hl_tris}

    # ---- distances
    def _dist(self, cx, cy, half, z=0.0):
        v = self.view
        if v is None:
            return math.inf
        e = v["eye"]
        dx, dy = max(0.0, abs(e[0] - cx) - half), max(0.0, abs(e[1] - cy) - half)
        return math.sqrt(dx * dx + dy * dy + (e[2] - z) ** 2)

    def _ahead(self, cx, cy, half):
        v = self.view
        if v is None:
            return True
        dx, dy = cx - v["eye"][0], cy - v["eye"][1]
        ln = math.hypot(dx, dy)
        if ln < half * 1.5:
            return True
        hl = math.hypot(v["dir"][0], v["dir"][1]) or 1.0
        cos = (dx * v["dir"][0] + dy * v["dir"][1]) / (ln * hl)
        half_fov = math.atan(math.tan(v["fov"] / 2) * max(1.0, v["aspect"]))
        return cos > math.cos(min(math.pi, half_fov + 0.35 + math.atan(half / ln)))

    def _want_step(self, c):
        d = self._dist(c["cx"], c["cy"], c["half"], (c["zmin"] + c["zmax"]) / 2) / UNITS
        return next((s for m, s in LODS if d < m), FAR_STEP)

    def _next_job(self):
        best = [None, None]

        def offer(pri, job):
            if best[0] is None or pri < best[0]:
                best[0], best[1] = pri, job
        if self.terrain_queue:
            ds = [self._cell_dist(n) for n in self.terrain_queue]
            bi = int(np.argmin(ds))
            bd = ds[bi]
            name = self.terrain_queue[bi]

            def read(name=name):
                self.terrain_queue.remove(name)
                self._read_terrain_cell(name)
            offer(0 if bd / UNITS < 800 else 2e6 + bd, read)
        for c in list(self.comps.values()):
            want = self._want_step(c)
            if want == c["step"]:
                continue
            d = self._dist(c["cx"], c["cy"], c["half"]) / UNITS
            pri = 1e6 + d if c["step"] == 0 else d * (1 if self._ahead(c["cx"], c["cy"], c["half"]) else 4) \
                if want < c["step"] else 1.5e6 + d
            offer(pri, lambda c=c, want=want: self._build_terrain(c, want))
        self._plan_cells()
        full = self._content_tris() >= CONTENT_TRIS
        for c in list(self.cells.values()):
            if c["state"] != "queued" or (full and not c["tris"]):
                continue
            cx, cy, half = (c["box"][0] + c["box"][2]) / 2, (c["box"][1] + c["box"][3]) / 2, (c["box"][2] - c["box"][0]) / 2
            d = self._dist(cx, cy, half) / UNITS
            offer(5e5 + d * (1 if self._ahead(cx, cy, half) else 3), lambda c=c: self._load_cell(c))
        self._plan_hlod()
        if self._hlod_tris() < HLOD_TRIS:
            for h in list(self.hlods.values()):
                if h["state"] != "queued":
                    continue
                cx, cy, half = (h["box"][0] + h["box"][2]) / 2, (h["box"][1] + h["box"][3]) / 2, (h["box"][2] - h["box"][0]) / 2
                d = self._dist(cx, cy, half) / UNITS
                offer(5e5 + d * 0.25 * (1 if self._ahead(cx, cy, half) else 3), lambda h=h: self._load_hlod(h))
        return best[1]

    # ---- terrain
    def _grid(self, rx):
        return next((g for g in self.grids if re.search(rx, g["name"], re.I)), None)

    def _cell_dist(self, name):
        m = re.search(r"_l(\d+)_x(-?\d+)y(-?\d+)", name, re.I)
        g = self._grid(r"^terrain$")
        if not m or g is None:
            return math.inf
        size = g["cell"] * 2 ** int(m.group(1))
        x0, y0 = g["origin"][0] + int(m.group(2)) * size, g["origin"][1] + int(m.group(3)) * size
        return self._dist(x0 + size / 2, y0 + size / 2, size / 2)

    def _read_terrain_cell(self, name):
        pk = self.g.level_package(name)
        if pk is None:
            return
        for i, _nm, p, M in light_components(self.g, pk, r"^LandscapeComponent$"):
            bx, by = int(p.get("SectionBaseX") or 0), int(p.get("SectionBaseY") or 0)
            key = f"{bx},{by}"
            if key in self.comps:
                continue
            hm = self.g.texture_rgba(pk, p.get("HeightmapTexture"))
            if hm is None:
                continue
            gr = L.landscape_grid(p)
            full = L.heights(gr, hm)
            coarse = L.resample(full, L.axis(gr.size, 1), L.axis(gr.size, COARSE))
            s = float(np.linalg.norm(M[0, :3]))
            zs = float(np.linalg.norm(M[2, :3]))
            half = gr.size * s / 2
            cx = M[3, 0] + gr.size / 2 * (M[0, 0] + M[1, 0])
            cy = M[3, 1] + gr.size / 2 * (M[0, 1] + M[1, 1])
            self.comps[key] = {"key": key, "pkg": name, "index": i, "grid": gr, "M": M, "bx": bx, "by": by, "cx": cx,
                               "cy": cy, "half": half, "zmin": M[3, 2] + float(coarse.min()) * zs,
                               "zmax": M[3, 2] + float(coarse.max()) * zs, "coarse": coarse, "step": 0}
            self.full[key] = full
        self._trim_full()

    def _trim_full(self):
        if len(self.full) <= FULL_KEEP:
            return
        far = sorted(self.full, key=lambda k: -self._dist(self.comps[k]["cx"], self.comps[k]["cy"], 0) if k in self.comps else -math.inf)
        for k in far[:len(self.full) - FULL_KEEP]:
            self.full.pop(k, None)

    def _heights(self, c, step):
        size = c["grid"].size
        xs, cxs = L.axis(size, step), L.axis(size, COARSE)
        if step >= COARSE and step % COARSE == 0:
            return (c["coarse"] if step == COARSE else L.resample(c["coarse"], cxs, xs)), xs
        full = self.full.get(c["key"])
        if full is None:
            pk = self.g.level_package(c["pkg"])
            p = self.g.export_props(pk, c["index"]) if pk is not None else None
            hm = self.g.texture_rgba(pk, p.get("HeightmapTexture")) if p else None
            if hm is None:
                return c["coarse"], cxs
            full = L.heights(c["grid"], hm)
            self.full[c["key"]] = full
            self._trim_full()
        return (full if step == 1 else L.resample(full, L.axis(size, 1), xs)), xs

    def _build_terrain(self, c, step):
        h, xs = self._heights(c, step)
        level = 0 if step <= 2 else 1 if step <= 4 else 2 if step <= 8 else 3
        tex, uv = color_tile(c["bx"], c["by"], c["grid"].size, level) if self.g.terrain_color() is not None else ("", None)
        if uv is None:
            def uv(x, y, n=c["grid"].size):
                return x / n, y / n
        P, N, UV, I = L.chunk(h, xs, c["M"], max(200.0, step * 150.0), uv)
        B = Builder()
        B.add_raw(P, N, UV, I, tex, "terrain")
        c["step"] = step
        self._emit("add", f"terrain:{c['key']}", B.build())

    # ---- content cells
    def _plan_cells(self):
        v = self.view
        if v is None:
            return
        ex, ey = v["eye"][0], v["eye"][1]
        want = set()
        for g in self.grids:
            R = _rule(CONTENT, g["name"]) * UNITS
            if not R:
                continue
            for level in range(10):
                size = g["cell"] * 2 ** level

                def ix(val, k):
                    return int(math.floor((val - g["origin"][k]) / size))
                for y in range(ix(ey - R, 1), ix(ey + R, 1) + 1):
                    for x in range(ix(ex - R, 0), ix(ex + R, 0) + 1):
                        x0, y0 = g["origin"][0] + x * size, g["origin"][1] + y * size
                        dx, dy = max(0.0, x0 - ex, ex - (x0 + size)), max(0.0, y0 - ey, ey - (y0 + size))
                        if math.hypot(dx, dy) > R:
                            continue
                        name = f"{self.folder}{g['name']}_L{level}_X{x}Y{y}"
                        if not self.g.exists(name):
                            continue
                        want.add(name)
                        box = (x0, y0, x0 + size, y0 + size)
                        lod = self._cell_lod(box)
                        had = self.cells.get(name)
                        if had is None:
                            self.cells[name] = {"name": name, "grid": g["name"], "box": box, "state": "queued", "tris": 0,
                                                "lod": lod}
                        elif had["state"] == "shown" and lod < had["lod"]:
                            had["state"], had["lod"] = "queued", lod
        for c in list(self.cells.values()):
            if c["name"] in want or c["state"] == "loading":
                continue
            cx, cy, half = (c["box"][0] + c["box"][2]) / 2, (c["box"][1] + c["box"][3]) / 2, (c["box"][2] - c["box"][0]) / 2
            R = (_rule(CONTENT, c["grid"]) or 300) * UNITS * 1.35
            if math.hypot(max(0.0, abs(ex - cx) - half), max(0.0, abs(ey - cy) - half)) > R:
                self._drop(c)

    def _content_tris(self):
        return sum(c["tris"] for c in list(self.cells.values()))

    def _cell_lod(self, box):
        d = self._dist((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, (box[2] - box[0]) / 2) / UNITS
        return next(l_ for m, l_ in CELL_LODS if d < m)

    def _drop(self, c):
        if c["tris"]:
            self._emit("remove", f"cell:{c['name']}")
        self.cells.pop(c["name"], None)
        self._sync_hlod()

    def _load_cell(self, c):
        shown = c["tris"] > 0
        c["state"] = "loading"
        c["lod"] = self._cell_lod(c["box"])
        pk = self.g.level_package(c["name"])
        if pk is None or c["name"] not in self.cells:
            c["state"] = "failed"
            return
        try:
            r = load_map(self.g, pk, {"allow_empty": True, "foliage": ["TreeBakedFoliage", "BushBakedFoliage"],
                                      "foliage_budget": 600_000 if c["lod"] else 1_500_000, "mesh_lod": c["lod"],
                                      "landscape": False})
        except (ValueError, KeyError, IndexError, struct.error):
            r = None
        if c["name"] not in self.cells:
            return
        if not r or not r["meshes"]:
            c["state"], c["tris"] = ("empty" if r else "failed"), 0
            if shown:
                self._emit("remove", f"cell:{c['name']}")
            self._sync_hlod()
            return
        c["tris"] = sum(len(m["idx"]) for m in r["meshes"])
        c["state"] = "shown"
        self._emit("add", f"cell:{c['name']}", r["meshes"])
        self._sync_hlod()
        self.g.trim_caches()

    # ---- HLOD (far content)
    def _plan_hlod(self):
        v = self.view
        if v is None:
            return
        ex, ey = v["eye"][0], v["eye"][1]
        want = set()
        for g in self.grids:
            R = _rule(HLOD, g["name"]) * UNITS
            if not R:
                continue
            for level in range(10):
                size = g["cell"] * 2 ** level

                def ix(val, k):
                    return int(math.floor((val - g["origin"][k]) / size))
                for y in range(ix(ey - R, 1), ix(ey + R, 1) + 1):
                    for x in range(ix(ex - R, 0), ix(ex + R, 0) + 1):
                        x0, y0 = g["origin"][0] + x * size, g["origin"][1] + y * size
                        if math.hypot(max(0.0, x0 - ex, ex - (x0 + size)), max(0.0, y0 - ey, ey - (y0 + size))) > R:
                            continue
                        name = f"{self.folder}{g['name']}_L{level}_X{x}Y{y}"
                        if not self.g.exists(name):
                            continue
                        want.add(name)
                        if name not in self.hlods:
                            self.hlods[name] = {"name": name, "box": (x0, y0, x0 + size, y0 + size), "state": "queued",
                                                "actors": []}
        for h in list(self.hlods.values()):
            if h["name"] in want or h["state"] == "loading":
                continue
            cx, cy, half = (h["box"][0] + h["box"][2]) / 2, (h["box"][1] + h["box"][3]) / 2, (h["box"][2] - h["box"][0]) / 2
            R = (_rule(HLOD, grid_of(h["name"])) or 1000) * UNITS
            if math.hypot(max(0.0, abs(ex - cx) - half), max(0.0, abs(ey - cy) - half)) > R * 1.3:
                for a in h["actors"]:
                    if a["shown"]:
                        self._emit("remove", f"hlod:{a['name']}")
                self.hlods.pop(h["name"], None)

    def _hlod_tris(self):
        return sum(a["tris"] for h in list(self.hlods.values()) for a in h["actors"])

    def _load_hlod(self, h):
        h["state"] = "loading"
        pk = self.g.level_package(h["name"])
        if pk is None or h["name"] not in self.hlods:
            h["state"] = "failed"
            return
        try:
            actors = hlod_actors(self.g, pk)
        except (ValueError, KeyError, IndexError, struct.error):
            actors = None
        if h["name"] not in self.hlods:
            return
        if actors is None:
            h["state"] = "failed"
            return
        for a in actors:
            a["shown"] = False
        h["actors"] = actors
        h["state"] = "loaded" if actors else "empty"
        self._sync_hlod()
        self.g.trim_caches()

    def _sync_hlod(self):
        """an HLOD actor is shown while its source cell is not (shown with its own meshes)"""
        for h in list(self.hlods.values()):
            for a in h["actors"]:
                src = self.cells.get(self.folder + a["source_cell"])
                show = not (src and src["tris"] > 0)
                if show == a["shown"]:
                    continue
                a["shown"] = show
                if show:
                    self._emit("add", f"hlod:{a['name']}", a["meshes"])
                else:
                    self._emit("remove", f"hlod:{a['name']}")


def open_world(g, pk, stage=None):
    """the persistent map of a World Partition world -> the viewer's level dict with r["stream"]"""
    grids = g.grids_of(pk)
    folder = pk.name + "/_Generated_/"
    stream = StalkerWorld(g, folder, grids)
    lo, hi = world_bounds()
    c = (lo + hi) / 2
    info = [f"Мир World Partition: {pk.name.rsplit('/', 1)[-1]}",
            "Сетки: " + ", ".join(f"{x['name']} {x['cell'] / 100:g} м" for x in grids),
            "Ландшафт подгружается целиком (дальние участки грубее), содержимое ячеек — вокруг камеры"]
    return {"meshes": [bounds_mesh(lo, hi)], "stream": stream, "info": info, "version": 0, "instances": [], "sun": None,
            "source": pk.name, "format": "UE5 World Partition (поток)", "verts": 0, "tris": 0,
            "start": ((float(c[0]), 250.0, float(c[2])), (0.7, 0.0, 0.7))}
