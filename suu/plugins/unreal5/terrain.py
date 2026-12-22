"""The ground of S.T.A.L.K.E.R. 2's landscape for X-Ray, the way X-Ray's own terrain is made: a colour texture over the
whole component (the game's terrain colour map, ~1 m per pixel) times detail textures tiled over it, chosen per point
by a mask. S.T.A.L.K.E.R. 2 paints its landscape in layers (Steppe, Dry_soil, Red_sand…): each landscape component
has weightmaps (BGRA, one layer per channel, laid out like the heightmap) and its material takes a neutral
"DP" texture per layer (T_<layer>_…_DP: detail colour around grey in RGB, height in alpha) - an X-Ray detail texture
as it is.

* the 4 layers with the most weight in the region become the R2 detail layers (R, G, B, A of the mask), the first one
  also the R1 detail; the mask of a component is their weights (normalised);
* an engine shader (a terrain blender of the target's shaders.xr, copied, with our detail and layer textures) is
  added to gamedata/shaders.xr; the base texture's association in textures.ltx gives the detail scale (DETAIL_TILE
  metres per repeat);
* detail bumps are made from the layers' height (the alpha)."""
import math
import re
import struct

import numpy as np


SKIP_LAYERS = re.compile(r"^(__LANDSCAPE_VISIBILITY__|Water)$", re.I)
LAYER_DIR = "/game/_stalker_2/materials/material_terrain/textures/array/"
DETAIL_TILE = 4.0            # metres per repeat of a layer texture
MASK_SIZE = 256
BASE_SIZE = 256


def weights(g, pk, p, gr):
    """{layer name: (size+1, size+1) float32 0..1} of a landscape component"""
    wts = p.get("WeightmapTextures") or []
    sb = p.get("WeightmapScaleBias") or [0, 0, 0, 0]
    imgs = {}
    out = {}
    for a in p.get("WeightmapLayerAllocations") or p.get("MobileWeightmapLayerAllocations") or []:
        ti, ch = int(a.get("WeightmapTextureIndex") or 0), int(a.get("WeightmapTextureChannel") or 0)
        t = g.ref_target(pk, a.get("LayerInfo"))
        if t is None or ti >= len(wts):
            continue
        name = layer_name(g, t)
        if not name or SKIP_LAYERS.match(name):
            continue
        if ti not in imgs:
            try:
                imgs[ti] = g.texture_rgba(pk, wts[ti])
            except (ValueError, KeyError, IndexError):
                imgs[ti] = None
        img = imgs[ti]
        if img is None:
            continue
        H, W = img.shape[:2]
        n, sq = gr.size + 1, gr.subsection_quads
        ox, oy = int(sb[2] * W), int(sb[3] * H)
        v = np.arange(n)
        s = np.minimum(gr.subsections - 1, v // max(sq, 1))
        tt = s * (sq + 1) + (v - s * sq)
        tx, ty = np.minimum(W - 1, ox + tt), np.minimum(H - 1, oy + tt)
        w = img[ty[:, None], tx[None, :], ch].astype(np.float32) / 255
        out[name] = out.get(name, 0) + w
    return out


_layer_names = {}


def layer_name(g, t):
    key = (t[0].lower(), t[1])
    if key not in _layer_names:
        name = ""
        try:
            lp = g.level_package(t[0])
            e = g.pick_export(lp, t[1]) if lp is not None else None
            name = str(g.read_props(lp, e)[0].get("LayerName") or "") if e is not None else ""
        except (ValueError, KeyError, IndexError, struct.error):
            name = ""
        _layer_names[key] = name
    return _layer_names[key]


def layer_texture(g, layer):
    """the package of a layer's DP texture: T_<Layer>_T_ter_…_DP (Swamp_green -> T_Swamp_…)"""
    names = g.package_names(re.escape(LAYER_DIR) + r"t_[^/]+_dp$")
    low = layer.lower()
    for pre in (f"t_{low}_t_ter", f"t_{low.split('_')[0]}_t_ter"):
        hit = [n for n in names if n.rsplit("/", 1)[-1].startswith(pre)]
        if hit:
            return hit[0]
    return None


def base_image(g, bx, by, size, out=BASE_SIZE):
    """the terrain colour map over a component's quads exactly (u = x / size, v = y / size) -> RGBA (out, out)"""
    from .game import COLOR_TILE, TERRAIN_QUADS
    from ...core import dds
    per = TERRAIN_QUADS * COLOR_TILE // 8192
    k = COLOR_TILE / per                       # pixels per quad
    x = bx + (np.arange(out) + 0.5) * size / out
    y = by + (np.arange(out) + 0.5) * size / out
    tiles = {}
    img = np.zeros((out, out, 4), np.uint8)
    tx_, ty_ = (x // per).astype(int), (y // per).astype(int)
    for ty in np.unique(ty_):
        for tx in np.unique(tx_):
            if (tx, ty) not in tiles:
                try:
                    d = g.color_tile_dds(0, int(tx), int(ty))
                    w, h, px, _i = dds.decode(d) if d else (0, 0, None, None)
                    tiles[(tx, ty)] = np.frombuffer(px, np.uint8).reshape(h, w, 4) if px is not None else None
                except (ValueError, KeyError, IndexError):
                    tiles[(tx, ty)] = None
            t = tiles[(tx, ty)]
            if t is None:
                continue
            cols, rows = np.nonzero(tx_ == tx)[0], np.nonzero(ty_ == ty)[0]
            px_ = np.clip(((x[cols] - tx * per) * k).astype(int), 0, t.shape[1] - 1)
            py_ = np.clip(((y[rows] - ty * per) * k).astype(int), 0, t.shape[0] - 1)
            img[np.ix_(rows, cols)] = t[np.ix_(py_, px_)]
    if not img[..., 3].any():
        return None
    return img


def mask_image(ws, layers, out=MASK_SIZE):
    """the mask of a component: R G B A = the weights of the 4 layers (sum 255; none: all R) -> (out, out, 4)"""
    any_w = next(iter(ws.values()), None)
    n = any_w.shape[0] if any_w is not None else 2
    m = np.zeros((n, n, 4), np.float32)
    for c, name in enumerate(layers[:4]):
        if name in ws:
            m[..., c] = ws[name]
    s = m.sum(-1, keepdims=True)
    m = np.where(s > 1e-3, m / np.maximum(s, 1e-6), np.array([1, 0, 0, 0], np.float32))
    idx = np.minimum(n - 1, ((np.arange(out) + 0.5) * (n - 1) / out).round().astype(int))
    return np.clip(m[np.ix_(idx, idx)] * 255 + 0.5, 0, 255).astype(np.uint8)


def height_normal(img, strength=2.0):
    """a normal map (RGB, A = height) from a height in the alpha, for the detail's bump"""
    h = img[..., 3].astype(np.float32) / 255
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * strength
    n = np.stack([-dx, -dy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    out = np.empty(img.shape[:2] + (4,), np.uint8)
    out[..., :3] = np.clip((n + 1) * 127.5, 0, 255).astype(np.uint8)
    out[..., 3] = img[..., 3]
    return out


# ------------------------------------------------------------------ shaders.xr: a terrain blender of ours
def _chunks_raw(u):
    out, p = [], 0
    while p + 8 <= len(u):
        cid, size = struct.unpack_from("<II", u, p)
        if p + 8 + size > len(u):
            break
        out.append((cid, u[p + 8:p + 8 + size]))
        p += 8 + size
    return out


def _put64(blk, at, text):
    b = text.encode("cp1251")[:63]
    blk[at:at + 64] = b + b"\0" * (64 - len(b))


def terrain_blender(shaders_xr, name, detail, layers):
    """shaders.xr bytes with a terrain blender `name` (a copy of the target's first BmmD terrain blender with
    R2 layers) using our detail and layer textures; an older one of that name is replaced. -> bytes or None"""
    from ...core import lzhuf
    top = _chunks_raw(shaders_xr)
    k2 = next((i for i, (cid, _d) in enumerate(top) if cid & 0x7FFFFFFF == 2), None)
    if k2 is None:
        return None
    cid2, data2 = top[k2]
    if cid2 & 0x80000000:
        data2 = lzhuf.decompress(data2)
    blks = [d for _c, d in _chunks_raw(data2)]
    tmpl = None
    for b in blks:
        if b"Detail map\0" in b and all(b"R2-" + c + b"\0" in b for c in (b"R", b"G", b"B", b"A")) and len(b) >= 140:
            tmpl = b
            if b"grass" in b[8:136].lower():
                break
    if tmpl is None:
        return None
    blk = bytearray(tmpl)
    nb = name.encode("cp1251")[:127]
    blk[8:136] = nb + b"\0" * (128 - len(nb))
    i = blk.find(b"Detail map\0")
    j = blk.find(b"Name\0", i)
    if j < 0:
        return None
    _put64(blk, j + 5, detail)
    for c, lay in zip((b"R", b"G", b"B", b"A"), (list(layers) + [layers[-1]] * 4)[:4]):
        at = blk.find(b"R2-" + c + b"\0")
        _put64(blk, at + 5, lay)
    low = name.lower().encode("cp1251")
    blks = [b for b in blks if b[8:136].split(b"\0")[0].lower() != low] + [bytes(blk)]
    body = b"".join(struct.pack("<II", k, len(b)) + b for k, b in enumerate(blks))
    top[k2] = (2, body)
    return b"".join(struct.pack("<II", cid, len(d)) + d for cid, d in top)


def detail_scale(size_quads):
    """repeats of a layer texture over a component's base texture"""
    return max(1.0, math.floor(size_quads / DETAIL_TILE + 0.5))

