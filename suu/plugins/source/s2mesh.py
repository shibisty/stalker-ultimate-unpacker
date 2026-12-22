"""Source 2 render meshes: vertex / index buffers (MVTX / MIDX blocks, meshopt and Zstandard, or inline m_pData),
draw calls -> parts in the game's space (Z up, inches). After gmvjs source2 mesh.ts."""
import struct

import numpy as np

from . import meshopt
from .resource import Resource, arr, num, nums, obj, string
from .s2codec import zstd

DXGI = {"RGBA32F": 2, "RGB32F": 6, "RG32F": 16, "RGBA8": 28, "RG16F": 34, "RG16UN": 35, "RG16SN": 37, "R32U": 42}


def _buffer(res, d, vertex):
    count, stride = int(num(d.get("m_nElementCount"))), int(num(d.get("m_nElementSizeInBytes")))
    fields = []
    for f in arr(d.get("m_inputLayoutFields")):
        f = obj(f) or {}
        fields.append({"name": string(f.get("m_pSemanticName")).upper(), "index": int(num(f.get("m_nSemanticIndex"))),
                       "format": int(num(f.get("m_Format"))), "offset": int(num(f.get("m_nOffset"))),
                       "semantic": string(f.get("m_szShaderSemantic"))})
    inline = d.get("m_pData")
    meshopt_on = num(d.get("m_bMeshoptCompressed")) == 1
    zs = num(d.get("m_bCompressedZSTD")) == 1
    if isinstance(inline, (bytes, bytearray)):
        raw = bytes(inline)
        meshopt_on = len(raw) != count * stride
        zs = False
    else:
        bi = int(num(d.get("m_nBlockIndex"), -1))
        if not 0 <= bi < len(res.blocks):
            raise ValueError("Source 2: no buffer block")
        raw = res.data(bi)
    if zs and raw:
        raw = zstd(raw, count * stride if not meshopt_on else None)
    if not meshopt_on:
        data = raw
    elif vertex:
        data = meshopt.decode_vertex_buffer(count, stride, raw)
    else:
        data = meshopt.decode_index_buffer(count, 4 if stride == 4 else 2, raw).tobytes()
    return {"count": count, "stride": stride, "fields": fields, "data": data}


def _binary_vbib(res, index):
    """the older binary VBIB / MBUF block"""
    _t, o, size = res.blocks[index]
    u = res.u
    if size < 16:
        return None

    def lst(at, n, vertex):
        out = []
        for i in range(n):
            e = at + i * 24
            count, sz = struct.unpack_from("<Ii", u, e)
            stride = sz & 0x3FFFFFF
            mo, zs = (sz & 0x4000000) == 0, (sz & 0x8000000) != 0
            a_off = e + 8 + struct.unpack_from("<I", u, e + 8)[0]
            a_n = struct.unpack_from("<I", u, e + 12)[0]
            d_off = e + 16 + struct.unpack_from("<I", u, e + 16)[0]
            total = struct.unpack_from("<i", u, e + 20)[0]
            fields = []
            for k in range(a_n):
                fo = a_off + k * 56
                name = u[fo:fo + 32].split(b"\0", 1)[0].decode("latin1").upper()
                idx, fmt, off = struct.unpack_from("<iII", u, fo + 32)
                fields.append({"name": name, "index": idx, "format": fmt, "offset": off, "semantic": ""})
            raw = u[d_off:d_off + total]
            if count * stride > total:
                if zs:
                    raw = zstd(raw)
                if not mo:
                    data = raw
                elif vertex:
                    data = meshopt.decode_vertex_buffer(count, stride, raw)
                else:
                    data = meshopt.decode_index_buffer(count, 4 if stride == 4 else 2, raw).tobytes()
            else:
                data = raw
            out.append({"count": count, "stride": stride, "fields": fields, "data": data})
        return out
    return {"vbs": lst(o + struct.unpack_from("<I", u, o)[0], struct.unpack_from("<I", u, o + 4)[0], True),
            "ibs": lst(o + 8 + struct.unpack_from("<I", u, o + 8)[0], struct.unpack_from("<I", u, o + 12)[0], False)}


def _field(stream_list, name, idx=0, no_semantic=False):
    for s in stream_list:
        for f in s["b"]["fields"]:
            if f["name"] == name and (f["index"] == idx if not no_semantic else f["index"] > 0 and not f["semantic"]):
                return s, f
    return None


def _column(s, f, n, nbytes):
    """n rows of nbytes at the field's offset -> (n, nbytes) uint8"""
    b = s["b"]
    raw = np.frombuffer(b["data"], np.uint8)
    rows = np.arange(s["first"], s["first"] + n) * b["stride"] + f["offset"]
    return raw[rows[:, None] + np.arange(nbytes)[None, :]]


def _normals_frame2(p):
    x = ((p >> 12) & 0x3FF) / 1023.0 * 2 - 1
    y = ((p >> 22) & 0x3FF) / 1023.0 * 2 - 1
    z = 1 - np.abs(x) - np.abs(y)
    nz = np.clip(-z, 0, 1)
    x = np.where(x >= 0, x - nz, x + nz)
    y = np.where(y >= 0, y - nz, y + nz)
    N = np.stack([x, y, z], 1)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)


def _normals_frame1(bx, by):
    x, y = bx.astype(np.float64) - 128, by.astype(np.float64) - 128
    zsb, tsb = (x < 0).astype(np.float64), (y < 0).astype(np.float64)
    zs, _ts = 1 - 2 * zsb, 1 - 2 * tsb
    x = x * zs - zsb - 64
    y = y * (1 - 2 * tsb) - tsb - 64
    xsb, ysb = (x < 0).astype(np.float64), (y < 0).astype(np.float64)
    xs, ys = 1 - 2 * xsb, 1 - 2 * ysb
    x, y = (x * xs - xsb) / 63, (y * ys - ysb) / 63
    z = 1 - x - y
    l_ = 1 / np.sqrt(x * x + y * y + z * z)
    return np.stack([x * l_ * xs, y * l_ * ys, z * l_ * zs], 1)


def _attributes(streams, n):
    P = _field(streams, "POSITION")
    if P is None:
        return None
    pos = _column(*P, n, 12).copy().view("<f4").reshape(n, 3).astype(np.float64)
    nor = np.tile([0.0, 0.0, 1.0], (n, 1))
    N = _field(streams, "NORMAL")
    if N is not None:
        s, f = N
        if f["format"] == DXGI["R32U"]:
            nor = _normals_frame2(_column(s, f, n, 4).copy().view("<u4").reshape(n).astype(np.int64))
        elif f["format"] == DXGI["RGBA8"]:
            c = _column(s, f, n, 2)
            nor = _normals_frame1(c[:, 0], c[:, 1])
        elif f["format"] in (DXGI["RGB32F"], DXGI["RGBA32F"]):
            nor = _column(s, f, n, 12).copy().view("<f4").reshape(n, 3).astype(np.float64)
    uv = np.zeros((n, 2), np.float32)
    T = _field(streams, "TEXCOORD")
    if T is not None:
        s, f = T
        fm = f["format"]
        if fm == DXGI["RG32F"]:
            uv = _column(s, f, n, 8).copy().view("<f4").reshape(n, 2)
        elif fm == DXGI["RG16F"]:
            uv = _column(s, f, n, 4).copy().view("<f2").reshape(n, 2).astype(np.float32)
        elif fm == DXGI["RG16SN"]:
            uv = _column(s, f, n, 4).copy().view("<i2").reshape(n, 2).astype(np.float32) / 32767
        elif fm == DXGI["RG16UN"]:
            uv = _column(s, f, n, 4).copy().view("<u2").reshape(n, 2).astype(np.float32) / 65535
    col = None
    C = _field(streams, "COLOR") or _field(streams, "VERTEXPAINTTINTCOLOR")
    if C is not None and C[1]["format"] == DXGI["RGBA8"]:
        col = _column(*C, n, 4).copy()
    paint = None
    B_ = next(((s, f) for s in streams for f in s["b"]["fields"]
               if f["name"] == "TEXCOORD" and f["format"] == DXGI["RGBA8"]
               and (f["semantic"] == "VertexPaintBlendParams" or f["index"] == 4)), None)
    if B_ is not None:
        paint = _column(*B_, n, 4).copy()
    return {"pos": pos, "nor": nor, "uv": uv.astype(np.float32), "color": col, "paint": paint}


def meshes_from_render(res, data, vbib, label=""):
    """a render mesh (CRenderMesh) + its buffers -> draw calls [part or None] indexed as the aggregates name them;
    part: {"pos", "nor", "uv", "idx" (m, 3), "material" (vmat path), "tint", "color"}"""
    if isinstance(vbib, dict) and "vbs" in vbib:
        vbs, ibs = vbib["vbs"], vbib["ibs"]
    else:
        vbs = [_buffer(res, obj(v) or {}, True) for v in arr(vbib.get("m_vertexBuffers"))]
        ibs = [_buffer(res, obj(v) or {}, False) for v in arr(vbib.get("m_indexBuffers"))]
    out = []
    for so in arr(data.get("m_sceneObjects")):
        for dcv in arr((obj(so) or {}).get("m_drawCalls")):
            dc = obj(dcv) or {}
            out.append(None)
            prim = dc.get("m_nPrimitiveType")
            if prim not in ("RENDER_PRIM_TRIANGLES", 5):
                continue
            refs = [obj(r) for r in arr(dc.get("m_vertexBuffers")) if obj(r)]
            ibr = obj(dc.get("m_indexBuffer")) or {}
            hb = int(num(ibr.get("m_hBuffer")))
            ib = ibs[hb] if 0 <= hb < len(ibs) else None
            binds = [(vbs[int(num(r.get("m_hBuffer")))], int(num(r.get("m_nBindOffsetBytes")))) for r in refs
                     if 0 <= int(num(r.get("m_hBuffer"))) < len(vbs)]
            if not binds or ib is None:
                continue
            base_v = int(num(dc.get("m_nBaseVertex")))
            start, n_i = int(num(dc.get("m_nStartIndex"))), int(num(dc.get("m_nIndexCount")))
            ib_off = int(num(ibr.get("m_nBindOffsetBytes"))) // (ib["stride"] or 2)
            dt = "<u4" if ib["stride"] == 4 else "<u2"
            allidx = np.frombuffer(ib["data"], dt)
            raw = allidx[ib_off + start:ib_off + start + n_i].astype(np.int64)
            if len(raw) < 3:
                continue
            lo, hi = int(raw.min()), int(raw.max())
            n = hi - lo + 1
            streams = [{"b": b, "first": off // (b["stride"] or 1) + base_v + lo} for b, off in binds]
            if any(s["first"] + n > s["b"]["count"] for s in streams):
                continue
            a = _attributes(streams, n)
            if a is None:
                continue
            mat = string(dc.get("m_material")) or string(dc.get("m_pMaterial"))
            tint = nums(dc.get("m_vTintColor"))
            out[-1] = {"pos": a["pos"], "nor": a["nor"], "uv": a["uv"], "color": a["color"], "paint": a["paint"],
                       "idx": (raw - lo).reshape(-1, 3), "material": mat, "tint": tint, "name": label}
    return out


def embedded_draws(res, index=0, label="mesh"):
    """draw calls of one embedded mesh (CTRL entry `index`) or None"""
    ctrl = obj(res.kv("CTRL")) or {}
    em = arr(ctrl.get("embedded_meshes"))
    if index >= len(em):
        return None
    e = obj(em[index]) or {}
    md = obj(res.kv_at(int(num(e.get("m_nDataBlock", e.get("data_block")), -1))))
    if md is None:
        return None
    vi = int(num(e.get("m_nVBIBBlock", e.get("vbib_block")), -1))
    vb = (obj(res.kv_at(vi)) or _binary_vbib(res, vi) or e) if vi >= 0 else e
    return meshes_from_render(res, md, vb, string(e.get("m_Name", e.get("name"))) or label)


def _mask_and(a, b):
    try:
        return (int(a) & int(b)) != 0
    except (TypeError, ValueError, OverflowError):
        return True


def model_meshes(res, read):
    """a vmdl_c -> its parts (LOD 0, the default body group); read(path) -> bytes of another resource"""
    data = obj(res.kv("DATA")) or {}
    lod = data.get("m_refLODGroupMasks")
    lod = [] if lod is None else (lod.tolist() if hasattr(lod, "tolist") else list(lod))
    gm = data.get("m_refMeshGroupMasks")
    gm = [] if gm is None else (gm.tolist() if hasattr(gm, "tolist") else list(gm))
    defmask = data.get("m_nDefaultMeshGroupMask")

    def in_lod0(i):
        ok = len(lod) <= i or (int(lod[i]) & 1) != 0
        return ok and (len(gm) <= i or defmask is None or _mask_and(gm[i], defmask))
    out = []
    ctrl = obj(res.kv("CTRL")) or {}
    for em in arr(ctrl.get("embedded_meshes")):
        e = obj(em) or {}
        mi = int(num(e.get("m_nMeshIndex", e.get("mesh_index"))))
        if not in_lod0(mi):
            continue
        md = obj(res.kv_at(int(num(e.get("m_nDataBlock", e.get("data_block")), -1))))
        if md is None:
            continue
        vi = int(num(e.get("m_nVBIBBlock", e.get("vbib_block")), -1))
        vb = (obj(res.kv_at(vi)) or _binary_vbib(res, vi) or e) if vi >= 0 else e
        out += [m for m in meshes_from_render(res, md, vb) if m]
    if not out:
        for i, r in enumerate(arr(data.get("m_refMeshes"))):
            if not in_lod0(i):
                continue
            path = string(r)
            u = read(path.rsplit(".", 1)[0] + ".vmesh_c") if path else None
            if not u:
                continue
            mr = Resource(u)
            md = obj(mr.kv("DATA"))
            bi = next((k for k, b in enumerate(mr.blocks) if b[0] in ("MBUF", "VBIB")), -1)
            vb = None if bi < 0 else (obj(mr.kv_at(bi)) or _binary_vbib(mr, bi))
            if md and vb:
                out += [m for m in meshes_from_render(mr, md, vb) if m]
    return out
