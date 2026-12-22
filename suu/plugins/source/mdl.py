"""Source 1 models: MDL v44-49 + VVD + VTX, LOD 0 of the default skin, in the bind pose (props of a map).
After gmvjs packages/source1 mdl.ts."""
import struct

import numpy as np


class MDLError(ValueError):
    pass


def _cstr(u, o, n=256):
    e = u.find(b"\0", o, o + n)
    return u[o:e if e >= 0 else o + n].decode("latin1", "replace")


def _vvd(u):
    if len(u) < 64 or u[:4] != b"IDSV":
        raise MDLError("not a VVD")
    n_lod0 = struct.unpack_from("<i", u, 16)[0]
    nfix, fix_off, v_off, t_off = struct.unpack_from("<iiii", u, 48)
    total = (t_off - v_off) // 48 if t_off > v_off else n_lod0
    allv = np.frombuffer(u, np.uint8, total * 48, v_off).reshape(total, 48)
    if nfix > 0:
        order = []
        for i in range(nfix):
            _lod, src, n = struct.unpack_from("<iii", u, fix_off + i * 12)
            order += range(src, src + n)
        allv = allv[np.array(order, np.int64)]
    f = allv.view(np.uint8)
    pos = np.frombuffer(f[:, 16:28].tobytes(), "<f4").reshape(-1, 3)
    nor = np.frombuffer(f[:, 28:40].tobytes(), "<f4").reshape(-1, 3)
    uv = np.frombuffer(f[:, 40:48].tobytes(), "<f4").reshape(-1, 2)
    return pos, nor, uv


def _vtx(u, parts, nv, sg_size, lod_pick=0):
    I = lambda o: struct.unpack_from("<i", u, o)[0]  # noqa: E731
    nbp, obp = I(28), I(32)
    if nbp != len(parts):
        raise MDLError("VTX: body parts differ")
    out = []
    for b in range(nbp):
        bp = obp + b * 8
        nmod, moff = I(bp), I(bp + 4)
        res = []
        if nmod < 1:
            out.append(res)
            continue
        model = bp + moff
        nlod = max(1, I(model))
        lod = model + I(model + 4) + min(lod_pick, nlod - 1) * 12
        nmesh, meshoff = I(lod), I(lod + 4)
        if nmesh != len(parts[b]["meshes"]):
            raise MDLError("VTX: meshes differ")
        for k in range(nmesh):
            mesh = lod + meshoff + k * 9
            nsg, sgoff = I(mesh), I(mesh + 4)
            if not 0 <= nsg < 4096:
                raise MDLError("VTX: strip groups")
            idx = []
            for g in range(nsg):
                sg = mesh + sgoff + g * sg_size
                n_v, v_off, n_i, i_off = I(sg), I(sg + 4), I(sg + 8), I(sg + 12)
                if n_v < 0 or n_i < 0 or sg + v_off + n_v * 9 > len(u) or sg + i_off + n_i * 2 > len(u):
                    raise MDLError("VTX: out of the file")
                ind = np.frombuffer(u, "<u2", n_i, sg + i_off).astype(np.int64)
                if n_i and ind.max() >= n_v:
                    raise MDLError("VTX: index out of the group")
                vv = np.frombuffer(u, np.uint8, n_v * 9, sg + v_off).reshape(n_v, 9)
                orig = vv[:, 4].astype(np.int64) | (vv[:, 5].astype(np.int64) << 8)
                gi = parts[b]["base"] + parts[b]["meshes"][k]["voff"] + orig[ind]
                if len(gi) and gi.max() >= nv:
                    raise MDLError("VTX: vertex out of the VVD")
                idx.append(gi)
            res.append(np.concatenate(idx) if idx else np.zeros(0, np.int64))
        out.append(res)
    return out


def read(mdl, vvd, vtx, skin=0, lod=0):
    """-> {"parts": [{"pos", "nor", "uv", "idx" (m, 3), "materials": [candidate paths]}], "version"}; lod: the VTX
    LOD to take (the last one when the model has fewer; their vertices are all in the VVD's full set)"""
    u = bytes(mdl)
    if len(u) < 240 or u[:4] != b"IDST":
        raise MDLError("not a Source MDL")
    version = struct.unpack_from("<i", u, 4)[0]
    if not 44 <= version <= 49:
        raise MDLError(f"Source MDL v{version}")
    I = lambda o: struct.unpack_from("<i", u, o)[0]  # noqa: E731
    ntex, otex, ncd, ocd, nskinref, nfam, oskin, nbody, obody = (I(204), I(208), I(212), I(216), I(220), I(224),
                                                                 I(228), I(232), I(236))
    tex = [_cstr(u, otex + i * 64 + I(otex + i * 64), 128) for i in range(ntex)]
    cd = [_cstr(u, I(ocd + i * 4)).replace("\\", "/").lower() for i in range(ncd)]
    fam = max(0, min(skin, nfam - 1)) if nfam > 0 else 0
    skinref = [struct.unpack_from("<h", u, oskin + (fam * nskinref + i) * 2)[0] for i in range(nskinref)]
    parts, cum = [], 0
    for b in range(nbody):
        bp = obody + b * 16
        nmod, moff = I(bp + 4), I(bp + 12)
        if not nmod:
            parts.append({"meshes": [], "base": cum})
            continue
        mo = bp + moff
        nmesh, omesh, numv, vidx = I(mo + 72), I(mo + 76), I(mo + 80), I(mo + 84)
        meshes = [{"material": I(mo + omesh + k * 116), "voff": I(mo + omesh + k * 116 + 12)} for k in range(nmesh)]
        parts.append({"meshes": meshes, "base": vidx // 48 if vidx % 48 == 0 else cum})
        cum += numv
    pos, nor, uv = _vvd(bytes(vvd))
    v = bytes(vtx)
    tri, err = None, None
    for sg in (25, 33):
        try:
            tri = _vtx(v, parts, len(pos), sg, lod)
            break
        except (MDLError, struct.error) as e:
            err = e
    if tri is None:
        raise MDLError(f"VTX: {err}")
    out = []
    for b, p in enumerate(parts):
        for k, m in enumerate(p["meshes"]):
            gi = tri[b][k] if k < len(tri[b]) else None
            if gi is None or len(gi) < 3:
                continue
            uniq, inv = np.unique(gi, return_inverse=True)
            name = tex[skinref[m["material"]]] if m["material"] < len(skinref) and skinref[m["material"]] < len(tex) \
                else (tex[m["material"]] if m["material"] < len(tex) else "")
            mats = [f"{d.rstrip('/') + '/' if d else ''}{name}".replace("\\", "/").lower() for d in (cd or [""])]
            out.append({"pos": pos[uniq].astype(np.float64), "nor": nor[uniq].astype(np.float64),
                        "uv": uv[uniq].astype(np.float32), "idx": inv.reshape(-1, 3)[:, ::-1].astype(np.int64),
                        "materials": mats})
    if not out:
        raise MDLError("no geometry")
    return {"parts": out, "version": version}
