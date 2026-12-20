"""Metro 2033 level (4A Engine): maps/<level>/level + level.geom_pc (+ level.lmap_pc), ported from gmvjs `@gmvjs/4a`
level.ts. Structured like a compiled X-Ray level:

  level:          1 version (u32 16), 2 shaders (u16 count; "shader\\0texture\\0material\\0" + u32 flags), 3 visuals,
                  8 sectors, 0xb ?
  visual:         0x15 = [u32 format, first vertex, vertex count, first index, index count], 1 = header (u16 version,
                  u16 shader, AABB, sphere); visuals without 0x15 are hierarchy nodes
  level.geom_pc:  9 = vertices, 32 bytes: position f32 x3, normal / tangent / binormal D3DCOLOR (b g r a), uv s16 x2 /
                  1024, lightmap uv s16 x2 / 32768 (across the whole level.lmap_pc); 10 = u16 indices
  level.lmap_pc:  4096 x 4096, one byte of brightness per texel (the game's baked light)

Coordinates as X-Ray's (left-handed, Y up): the meshes go to the viewer as an X-Ray level's do."""
import struct

import numpy as np

LMAP_SIDE = 4096
LMAP_NAME = "$metro_lmap"          # the lightmap's texture name for the viewer's resolver
LMAP_SCALE = 1.25                   # gmvjs shows the brightness x 2.5 (the viewer's shader doubles it already)


class MetroLevelError(ValueError):
    pass


def _chunks(u):
    out, p = {}, 0
    while p + 8 <= len(u):
        cid, size = struct.unpack_from("<II", u, p)
        if p + 8 + size > len(u):
            break
        out.setdefault(cid, u[p + 8:p + 8 + size])
        p += 8 + size
    return out


def _chunk_list(u):
    out, p = [], 0
    while p + 8 <= len(u):
        cid, size = struct.unpack_from("<II", u, p)
        if p + 8 + size > len(u):
            break
        out.append((cid, u[p + 8:p + 8 + size]))
        p += 8 + size
    return out


def parse_shaders(u):
    """-> [{"shader", "texture", "material", "flags"}]"""
    n = struct.unpack_from("<H", u, 0)[0]
    out, p = [], 2

    def sz():
        nonlocal p
        e = u.index(b"\0", p)
        s = u[p:e].decode("cp1251", "replace")
        p = e + 1
        return s
    for _ in range(n):
        if p >= len(u):
            break
        sh, tx, mt = sz(), sz(), sz()
        out.append({"shader": sh, "texture": tx, "material": mt, "flags": struct.unpack_from("<I", u, p)[0]})
        p += 4
    return out


VERTEX = np.dtype([("p", "<f4", 3), ("n", "u1", 4), ("t", "u1", 4), ("b", "u1", 4), ("uv", "<i2", 2), ("uv2", "<i2", 2)])


def parse(level, geom):
    """-> a level dict as core.level.parse gives one (meshes by shader, no instances), plus "metro_shaders"."""
    top, g = _chunks(level), _chunks(geom)
    if 2 not in top or 3 not in top or 9 not in g or 10 not in g:
        raise MetroLevelError("not a 4A level (no shaders, visuals or geometry buffers)")
    version = struct.unpack_from("<I", top[1], 0)[0] if 1 in top else 0
    shaders = parse_shaders(top[2])
    V = np.frombuffer(g[9], VERTEX, len(g[9]) // 32)
    I = np.frombuffer(g[10], "<u2", len(g[10]) // 2)
    groups, used, hier, bad = {}, 0, 0, 0
    for _cid, v in _chunk_list(top[3]):
        sub = _chunks(v)
        if 0x15 not in sub or 1 not in sub:
            hier += 1
            continue
        voff, vcnt, ioff, icnt = struct.unpack_from("<4I", sub[0x15], 4)
        si = struct.unpack_from("<H", sub[1], 2)[0]
        if voff + vcnt > len(V) or ioff + icnt > len(I):
            bad += 1
            continue
        groups.setdefault(si, []).append((voff, vcnt, ioff, icnt))
        used += 1
    meshes = []
    for si, parts in sorted(groups.items()):
        s = shaders[si] if si < len(shaders) else {"shader": "", "texture": "", "material": ""}
        vs, idx, base = [], [], 0
        for voff, vcnt, ioff, icnt in parts:
            vs.append(V[voff:voff + vcnt])
            idx.append(I[ioff:ioff + icnt].astype(np.uint32) + base)
            base += vcnt
        v = np.concatenate(vs)
        n = v["n"][:, [2, 1, 0]].astype(np.float32) / 255 * 2 - 1
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        ix = np.concatenate(idx).reshape(-1, 3)
        if not len(ix):
            continue
        light = np.zeros((len(v), 4), np.uint8)
        meshes.append({"pos": v["p"].astype(np.float32), "nor": n, "uv": v["uv"].astype(np.float32) / 1024,
                       "uv2": v["uv2"].astype(np.float32) / 32768, "light": light, "sun": np.zeros(len(v), np.uint8),
                       "lmap": LMAP_NAME, "lm_sun": False, "idx": ix, "texture": s["texture"],
                       "shader": s["shader"], "material": s["material"], "inst": np.full(len(ix), -1, np.int32)})
    return {"version": version, "meshes": meshes, "instances": [], "sun": None, "visuals": used + hier, "shown": used,
            "skipped": bad, "shaders": len(shaders), "metro_shaders": shaders,
            "verts": sum(len(m["pos"]) for m in meshes), "tris": sum(len(m["idx"]) for m in meshes)}


VIEW_AMBIENT = 20          # the viewer's floor of light: Metro lights what its lightmap leaves black with its
#                            ambient and run-time lamps, which the viewer does not have


def lightmap_dds(lmap, side=2048, ambient=VIEW_AMBIENT):
    """level.lmap_pc (4096^2 brightness bytes) -> an A8R8G8B8 DDS for the viewer (grey light, alpha 255), halved;
    no texel darker than `ambient`."""
    if len(lmap) != LMAP_SIDE * LMAP_SIDE:
        return None
    a = np.frombuffer(lmap, np.uint8).reshape(LMAP_SIDE, LMAP_SIDE).astype(np.float32)
    k = LMAP_SIDE // side
    if k > 1:
        a = a.reshape(side, k, side, k).mean((1, 3))
    g = np.clip(np.maximum(a * LMAP_SCALE, ambient) + 0.5, 0, 255).astype(np.uint8)
    px = np.empty((side, side, 4), np.uint8)
    px[..., 0] = px[..., 1] = px[..., 2] = g
    px[..., 3] = 255
    from ...core.lightmap import dds_bgra
    return dds_bgra(px)
