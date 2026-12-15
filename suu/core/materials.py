"""Material data the level view needs: detail textures (textures.ltx of SoC, .thm of CS/CoP) and the terrain
blenders of shaders.xr (detail map and the four R2 detail layers selected by the terrain mask)."""
import re
import struct

from .level import chunk_list
from .ogf import chunks

_STR = rb".{0,8}?([\x20-\x7e]{4,})\x00"


def parse_shaders_xr(data):
    """{shader name: {"detail": name, "layers": [r, g, b, a]}} for terrain blenders (BmmD)."""
    out = {}
    try:
        blenders = chunks(data).get(2, b"")
    except Exception:  # noqa: BLE001
        return out
    for blk in chunk_list(blenders):
        if len(blk) < 140 or b"Detail map\0" not in blk:
            continue
        name = blk[8:136].split(b"\0")[0].decode("cp1251", "replace").lower()
        info = {"detail": "", "layers": []}
        i = blk.find(b"Detail map\0")
        m = re.compile(rb"Name\x00" + _STR, re.S).search(blk, i)
        if m:
            info["detail"] = m.group(1).decode("cp1251", "replace").lower()
        for ch in b"RGBA":
            m = re.compile(b"R2-" + bytes([ch]) + b"\x00" + _STR, re.S).search(blk)
            if m:
                info["layers"].append(m.group(1).decode("cp1251", "replace").lower())
        if len(info["layers"]) != 4:
            info["layers"] = []
        out[name] = info
    return out


def parse_associations(text):
    """textures.ltx [association]: texture = detail, scale, usage[...]  ->  {texture: (detail, scale)}"""
    out = {}
    i = text.find("[association]")
    if i < 0:
        return out
    for line in text[i + 13:].splitlines():
        line = line.split(";")[0].strip()
        if line.startswith("["):
            break
        m = re.match(r"(\S+)\s*=\s*([^,\s]+)\s*,\s*([\d.]+)\s*(?:,\s*usage\[(\w+)\])?", line)
        if m and (m.group(4) or "diffuse").startswith("diffuse"):
            out[m.group(1).lower()] = (m.group(2).lower(), float(m.group(3)))
    return out


def thm_detail(data):
    """.thm chunk 0x815: detail texture name + scale."""
    try:
        c = chunks(data).get(0x815)
        if c and len(c) > 5:
            name = c[:-4].split(b"\0")[0].decode("cp1251", "replace").lower()
            scale = struct.unpack_from("<f", c, len(c) - 4)[0]
            if name and 0.01 < scale < 4096:
                return name, scale
    except Exception:  # noqa: BLE001
        pass
    return None
