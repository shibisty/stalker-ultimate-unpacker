"""S.T.A.L.K.E.R. 2 baked foliage (BakedFoliageActor): trees, bushes and grass of a landscape component, split into a
grid of subcomponents per mesh. Each subcomponent holds quantized transforms in one bulk data entry: per instance
yaw, pitch, roll (u8 each, between MinRotation and MaxRotation), scale (u8: one value, or XY + Z, or X + Y + Z by
ScaleMode), position X, Y (u16) and Z (u16, or u8 when bIsHeight8Bit), between MinPosition and MaxPosition; the
position is relative to the subcomponent's cell of the actor. A port of gmvjs @gmvjs/unreal5 foliage.ts (numpy)."""
import numpy as np

from .xform import transforms

TYPES = ("TreeBakedFoliage", "BushBakedFoliage", "GrassBakedFoliage")
SCALE_MODES = ("Uniform", "HorizontalUniform", "NonUniform")


def _scale_mode(v):
    if isinstance(v, int):
        return v
    s = str(v or "").split("::")[-1]
    return SCALE_MODES.index(s) if s in SCALE_MODES else 0


def record_size(sub):
    return 3 + (sub["scale_mode"] + 1) + 4 + (1 if sub["height8"] else 2)


def meshes(actor):
    """[{type, mesh, subs}] of the actor's BakedFoliage; subs' bulk entries numbered in serialization order"""
    baked = actor.get("BakedFoliage") or {}
    out, bulk = [], 0
    for t in TYPES:
        for h in (baked.get(t) or {}).get("HISMsOrISMs") or []:
            slots = h.get("Subcomponents") or []
            subs = []
            for cell, lst in enumerate(slots):
                for s in lst or []:
                    r = s.get("Ranges") or {}

                    def v(k, d):
                        x = r.get(k)
                        return [float(a) for a in x] if isinstance(x, (list, tuple)) and len(x) >= 3 else d
                    subs.append({"cell": cell, "cells": len(slots), "num": int(s.get("NumTransforms") or 0),
                                 "scale_mode": _scale_mode(r.get("ScaleMode")), "height8": r.get("bIsHeight8Bit") is True,
                                 "min": [v("MinRotation", [0, 0, 0]), v("MinScale", [1, 1, 1]), v("MinPosition", [0, 0, 0])],
                                 "max": [v("MaxRotation", [0, 0, 0]), v("MaxScale", [1, 1, 1]), v("MaxPosition", [0, 0, 0])],
                                 "bulk": bulk})
                    bulk += 1
            m = h.get("Mesh")
            path = (m.get("soft") or "").split(".")[0] if isinstance(m, dict) else ""
            if path:
                out.append({"type": t, "mesh": path, "subs": subs})
    return out


def span(ms, bulk):
    """bulk range covering the subcomponents (one read) -> (offset, size) or None"""
    lo, hi = None, None
    for m in ms:
        for s in m["subs"]:
            if s["bulk"] >= len(bulk) or not s["num"]:
                continue
            off, _d, size, _f = bulk[s["bulk"]]
            lo = off if lo is None else min(lo, off)
            hi = off + size if hi is None else max(hi, off + size)
    return (lo, hi - lo) if lo is not None and hi > lo else None


def sub_transforms(s, data, cell_size):
    """instance matrices (k, 4, 4) of one subcomponent, UE axes, relative to the actor"""
    rec, n = record_size(s), s["num"]
    if len(data) < rec * n:
        raise ValueError(f"листва: {len(data)} байт на {n} экземпляров")
    a = np.frombuffer(bytes(data[:rec * n]), np.uint8).reshape(n, rec).astype(np.float64)
    side = max(1, int(round(np.sqrt(s["cells"]))))
    ox, oy = (s["cell"] % side) * cell_size, (s["cell"] // side) * cell_size
    (rmin, smin, pmin), (rmax, smax, pmax) = s["min"], s["max"]

    def lerp(lo, hi, q, full):
        return lo + (hi - lo) * (q / full)
    rot = np.stack([lerp(rmin[0], rmax[0], a[:, 1], 255), lerp(rmin[1], rmax[1], a[:, 0], 255),
                    lerp(rmin[2], rmax[2], a[:, 2], 255)], 1)
    sx = lerp(smin[0], smax[0], a[:, 3], 255)
    sy, sz, k = sx, sx, 4
    if s["scale_mode"] == 1:
        sz, k = lerp(smin[2], smax[2], a[:, 4], 255), 5
    elif s["scale_mode"] == 2:
        sy, sz, k = lerp(smin[1], smax[1], a[:, 4], 255), lerp(smin[2], smax[2], a[:, 5], 255), 6

    def w(j):
        return a[:, j] + a[:, j + 1] * 256
    x = lerp(pmin[0], pmax[0], w(k), 65535)
    y = lerp(pmin[1], pmax[1], w(k + 2), 65535)
    z = lerp(pmin[2], pmax[2], a[:, k + 4], 255) if s["height8"] else lerp(pmin[2], pmax[2], w(k + 4), 65535)
    return transforms(np.stack([x + ox, y + oy, z], 1), rot, np.stack([sx, sy, sz], 1))
