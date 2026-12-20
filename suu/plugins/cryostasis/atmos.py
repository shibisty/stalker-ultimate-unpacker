"""AtmosFear (Action Forms: Cryostasis) files, after gmvjs packages/atmosfear.

* chunk streams: u32 id, u32 size, data, flat; CMF models and CSF sectors start with "UBFC" + u32;
* geometry blocks 0x2000 ... 0x3000: vertices (0x2023), quads (0x2013, a triangle repeats its third index),
  per-face UVs (0x2020: four u, then four v), a material per face (0x201a / 0x201c), per-corner colours (0x201b),
  shader names (0x2041, u16 length + bytes); skinning 0xf030 / 0xf040 / 0xf041 / 0xf050 / 0xf051;
  bones 0xf011 names (32 bytes), 0xf012 positions, 0xf014 parents (i16), 0xf015 3x3 rotations;
* older texture names 0x0002 count + 0x0003 (64 or 128 bytes each); 0x1003 the sector's name;
* sector entities: 0x1301 type names (32 bytes), 0x1302 positions, 0x1303 3x3 rotations (rows, v' = v.R + t);
* scripts: shaders "shader Name { texture_diffusemap ... }" (Scripts/description/Materials/Default/**.cfg),
  entities "entity name { model ... }" (entities.cfg) and "res.setupcharacter { name ... model ... }" (characters.cfg)."""
import re
import struct

import numpy as np

UBFC = 0x43464255


def chunks(u, start=None):
    """-> [(id, offset, size)]; stops at the first chunk that does not fit"""
    if start is None:
        start = 8 if len(u) >= 8 and struct.unpack_from("<I", u, 0)[0] == UBFC else 0
    out, p, n = [], start, len(u)
    while p + 8 <= n:
        cid, size = struct.unpack_from("<II", u, p)
        if p + 8 + size > n:
            break
        out.append((cid, p + 8, size))
        p += 8 + size
    return out


def _cstr(u, o, width):
    b = bytes(u[o:o + width])
    return b.split(b"\0", 1)[0].decode("cp1251", "replace")


def _fixed(u, o, size, width):
    return [_cstr(u, o + k, width) for k in range(0, size - width + 1, width)]


def _pascal(u, o, size):
    out, p, end = [], o, o + size
    while p + 2 <= end:
        n = struct.unpack_from("<H", u, p)[0]
        out.append(_cstr(u, p + 2, n))
        p += 2 + n
    return out


def _arr(u, o, size, dt):
    k = np.dtype(dt).itemsize
    return np.frombuffer(u, dt, size // k, o).copy()


def _block(sector):
    return {"name": sector, "verts": np.zeros((0, 3), np.float32), "faces": np.zeros((0, 4), np.uint32),
            "uv": np.zeros((0, 8), np.float32), "mat": None, "colors": None, "shaders": [],
            "bone0": None, "bone1": None, "w0": None, "w1": None, "single": None}


def read(u):
    """CMF / CSF bytes -> {"blocks", "textures", "bones", "entity"}"""
    u = bytes(u)
    blocks, textures, sector, cur, tex_count = [], [], "", None, 0
    names, pos, parents, mats = [], None, None, None
    cs = chunks(u)
    for cid, o, s in cs:
        if cid == 0x0002:
            tex_count = struct.unpack_from("<I", u, o)[0]
        elif cid == 0x0003:
            textures += _fixed(u, o, s, 64 if tex_count and s == tex_count * 64 else 128)
        elif cid == 0x1003:
            sector = _cstr(u, o, min(64, s))
        elif cid == 0x2000:
            cur = _block(sector)
        elif cid == 0x3000:
            if cur is not None and len(cur["verts"]) and len(cur["faces"]):
                blocks.append(cur)
            cur = None
        elif cur is not None:
            if cid == 0x2013:
                f = _arr(u, o, s, "<u4")
                cur["faces"] = f[:len(f) // 4 * 4].reshape(-1, 4)
            elif cid == 0x2020:
                f = _arr(u, o, s, "<f4")
                cur["uv"] = f[:len(f) // 8 * 8].reshape(-1, 8)
            elif cid == 0x201a or (cid == 0x201c and cur["mat"] is None):
                cur["mat"] = _arr(u, o, s, "<u4")
            elif cid == 0x201b:
                c = np.frombuffer(u, np.uint8, s, o)
                cur["colors"] = c[:len(c) // 16 * 16].reshape(-1, 4, 4).copy()
            elif cid == 0x2023:
                f = _arr(u, o, s, "<f4")
                cur["verts"] = f[:len(f) // 3 * 3].reshape(-1, 3)
            elif cid == 0x2041:
                cur["shaders"] = _pascal(u, o, s)
            elif cid == 0xf030:
                cur["single"] = _arr(u, o, s, "<u2")
            elif cid == 0xf040:
                cur["bone0"] = _arr(u, o, s, "<u4")
            elif cid == 0xf041:
                cur["bone1"] = _arr(u, o, s, "<u4")
            elif cid == 0xf050:
                cur["w0"] = _arr(u, o, s, "<f4")
            elif cid == 0xf051:
                cur["w1"] = _arr(u, o, s, "<f4")
        if cid == 0xf011:
            names = _fixed(u, o, s, 32)
        elif cid == 0xf012:
            pos = _arr(u, o, s, "<f4")
        elif cid == 0xf014:
            parents = _arr(u, o, s & ~1, "<i2")
        elif cid == 0xf015:
            mats = _arr(u, o, s, "<f4")
    bones = []
    for i, nm in enumerate(names):
        par = int(parents[i]) if parents is not None and i < len(parents) and 0 <= parents[i] < i else -1
        p = [float(x) for x in pos[i * 3:i * 3 + 3]] if pos is not None and len(pos) >= i * 3 + 3 else [0.0] * 3
        r = [float(x) for x in mats[i * 9:i * 9 + 9]] if mats is not None and len(mats) >= i * 9 + 9 else [1, 0, 0, 0, 1, 0, 0, 0, 1]
        bones.append({"name": nm, "parent": par, "pos": p, "rot": r})
    entity = next((_pascal(u, o, s)[:1] for cid, o, s in cs if cid == 0x2041), [])
    return {"blocks": blocks, "textures": textures, "bones": bones, "entity": entity[0] if entity else ""}


def entities(u):
    """a sector's entities -> [{"type", "pos" (3,), "rot" (3, 3) rows}]"""
    u = bytes(u)
    out, names, pos = [], [], None
    for cid, o, s in chunks(u):
        if cid == 0x1301:
            names = _fixed(u, o, s, 32)
        elif cid == 0x1302:
            pos = _arr(u, o, s, "<f4")
        elif cid == 0x1303 and pos is not None:
            m = _arr(u, o, s, "<f4")
            for i, t in enumerate(names):
                if len(pos) >= i * 3 + 3 and len(m) >= i * 9 + 9:
                    out.append({"type": t, "pos": pos[i * 3:i * 3 + 3].astype(np.float64),
                                "rot": m[i * 9:i * 9 + 9].reshape(3, 3).astype(np.float64)})
            names, pos = [], None
    return out


# ------------------------------------------------------------------------------------------------ scripts
SHADER_RE = re.compile(r"^\s*shader\s+(\S+)\s*\{(.*?)^\s*\}", re.M | re.S)
ENTITY_RE = re.compile(r"^\s*entity\s+(\S+)\s*\{(.*?)^\s*\}", re.M | re.S)
CHAR_RE = re.compile(r"^\s*res\.setupcharacter\s*\{(.*?)^\s*\}", re.M | re.S)


def parse_shaders(text, out=None):
    """-> {name lower: {"name", "diffuse", "normal", "effect", "flags"}}; lines under "if (...)" are variants"""
    out = {} if out is None else out
    for m in SHADER_RE.finditer(text):
        sh = {"name": m.group(1), "diffuse": "", "normal": "", "specular": "", "effect": "", "flags": []}
        skip = False
        for raw in m.group(2).splitlines():
            line = re.sub(r"//.*$", "", raw).strip()
            if not line:
                continue
            if re.match(r"^if\s*\(", line, re.I):
                skip = True
                continue
            if skip:
                skip = False
                continue
            k, _s, v = line.partition(" ")
            k, v = k.lower(), v.strip().strip('"')
            if k == "texture_diffusemap" and not sh["diffuse"]:
                sh["diffuse"] = v.replace("\\", "/").lower()
            elif k == "texture_normalmap" and not sh["normal"]:
                sh["normal"] = v.replace("\\", "/").lower()
            elif k == "texture_specularmap" and not sh["specular"]:
                sh["specular"] = v.replace("\\", "/").lower()
            elif k == "effect":
                sh["effect"] = v.lower()
            elif k.startswith(("$", "material_")):
                sh["flags"].append(k)
        out[m.group(1).lower()] = sh
    return out


def parse_models(text, out=None):
    """entity / res.setupcharacter -> {type lower: model path under Data/Models (lower, "/")}"""
    out = {} if out is None else out
    for m in ENTITY_RE.finditer(text):
        mm = re.search(r"^\s*model\s+(\S+)", m.group(2), re.M)
        if mm:
            out[m.group(1).lower()] = mm.group(1).strip('"').replace("\\", "/").lower()
    for m in CHAR_RE.finditer(text):
        nm = re.search(r"^\s*name\s+(\S+)", m.group(1), re.M)
        mo = re.search(r"^\s*model\s+(\S+)", m.group(1), re.M)
        if nm and mo and nm.group(1).lower() not in out:
            out[nm.group(1).lower()] = "characters/" + mo.group(1).strip('"').replace("\\", "/").lower()
    return out


# ------------------------------------------------------------------------------------------------ meshes
HIDDEN = re.compile(r"^(hidden|nomaterial|portal|collision|occluder|clip|trigger|invisible|skiptrace|shadow_?caster)|_volume$", re.I)
HIDDEN_FX = re.compile(r"^(hidden|volume|portal|occluder|fog|shadow)", re.I)
TRANSPARENT = re.compile(r"alpha|glass|ice|decal|blend", re.I)


def material_of(f, b, i, shaders):
    """-> {"name", "texture" (path under Data/Textures, no extension), "normal", "hidden", "transparent", "effect",
    "flags" ($transparent, $decal, material_metalsolid...)}"""
    sh_names, texs = b["shaders"], f["textures"]
    name = (sh_names[i] if i < len(sh_names) else sh_names[0] if sh_names else "") or f["entity"] or ""
    sh = shaders.get(name.lower()) if name else None
    tex = (sh or {}).get("diffuse") or (texs[i] if i < len(texs) else texs[0] if texs else "").replace("\\", "/").lower()
    tex = re.sub(r"\.(dds|tga|bmp)$", "", tex)
    eff = (sh or {}).get("effect", "").strip('"')
    hidden = bool(HIDDEN.search(name)) or bool(sh and HIDDEN_FX.search(eff))
    strip = lambda t: re.sub(r"\.(dds|tga|bmp)$", "", t or "")  # noqa: E731
    return {"name": name or tex.rsplit("/", 1)[-1] or "material", "texture": tex, "normal": strip((sh or {}).get("normal")),
            "specular": strip((sh or {}).get("specular")),
            "hidden": hidden, "transparent": bool(sh and TRANSPARENT.search(eff)), "effect": eff,
            "flags": list((sh or {}).get("flags", []))}


def meshes(f, shaders, colors=False):
    """geometry blocks -> parts [{"pos", "uv", "idx", "col"?, "mat": material_of(...), "block"}], vertices split
    by per-face UVs; quads a-b-c-d -> (a, c, b), (a, d, c) as gmvjs (the game's winding, flipped for X-Ray later)"""
    out = []
    for b in f["blocks"]:
        V, F, UV = b["verts"], b["faces"], b["uv"]
        nv = len(V)
        if not len(F) or not nv:
            continue
        nf = min(len(F), len(UV)) if len(UV) else len(F)
        F = F[:nf]
        ok = (F < nv).all(1)
        mat = b["mat"][:nf] if b["mat"] is not None and len(b["mat"]) >= nf else np.zeros(nf, np.uint32)
        uvs = UV[:nf] if len(UV) >= nf else np.zeros((nf, 8), np.float32)
        cols = b["colors"][:nf] if colors and b["colors"] is not None and len(b["colors"]) >= nf else None
        for mi in np.unique(mat[ok]):
            sel = np.nonzero(ok & (mat == mi))[0]
            m = material_of(f, b, int(mi), shaders)
            # corners: (face, k) for the tris (0,2,1) and, for quads, (0,3,2)
            quad = F[sel, 3] != F[sel, 2]
            tri_f = np.concatenate([sel, sel[quad]])
            tri_k = np.concatenate([np.tile([0, 2, 1], (len(sel), 1)), np.tile([0, 3, 2], (int(quad.sum()), 1))])
            fi = np.repeat(tri_f, 3)
            ki = tri_k.reshape(-1)
            vi = F[fi, ki]
            u_ = uvs[fi, ki]
            v_ = uvs[fi, 4 + ki]
            key = np.stack([vi.astype(np.float64), u_.astype(np.float64), v_.astype(np.float64)], 1)
            uniq, inv = np.unique(key, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            first = np.zeros(len(uniq), np.int64)
            first[inv[::-1]] = np.arange(len(inv))[::-1]
            part = {"pos": V[vi[first]].astype(np.float32), "uv": np.stack([u_[first], v_[first]], 1).astype(np.float32),
                    "idx": inv.reshape(-1, 3).astype(np.uint32), "mat": m, "block": b["name"],
                    "src": vi[first].astype(np.int64)}
            if cols is not None:
                part["col"] = cols[fi[first], ki[first]].astype(np.uint8)
            out.append(part)
    return out
