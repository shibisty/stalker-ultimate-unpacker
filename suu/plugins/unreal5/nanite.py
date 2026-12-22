"""Nanite geometry of a cooked S.T.A.L.K.E.R. 2 StaticMesh. A Nanite mesh keeps only a coarse "fallback" LOD in the
usual buffers (about 256 triangles for a small prop: slivers and holes up close); the real surface is a DAG of
clusters (<= 128 triangles each) at many levels of detail, in pages: the root page inside the export, the rest in
bulk data. Read here: the resource header, the page and cluster headers, the hierarchy (which gives every group of
clusters the error of its parents), and the clusters of one cut of the DAG - positions, normals, UVs, triangles,
materials. The game says UE 5.1, but its Nanite data is laid out as in UE 5.4 ("NF" fixup chunks, byte-plane
vertex streams); the format follows the engine's NaniteDecode as CUE4Parse reads it.

A cut: the clusters with LODError <= T whose parents' error is > T. T = 0 is the source mesh; a bigger T - fewer
triangles (the engine picks T by distance). `pick` finds the finest cut within a triangle budget."""
import struct

import numpy as np

from .props import Reader
from .texture import F_INLINE, F_MEMMAP, F_OPTIONAL, F_SEPARATE, load_bulk, read_bulk

MAX_CLUSTERS_PER_PAGE_BITS = 8
MAX_CLUSTERS_PER_GROUP_BITS = 9
MIN_POSITION_PRECISION = -20
UV_EXPONENT_BITS, UV_MANTISSA_BITS = 5, 14
HIERARCHY_SLICE = 52                # bounds 16, centre 12 + errors 4, extent 12 + child 4, misc 4
HIERARCHY_NODE_SIZE = 4 * HIERARCHY_SLICE
PAGE_STATE = 20
FIXUP_MAGIC = 0x464E                # "NF"


class NaniteError(ValueError):
    pass


def _bits(v, n, o):
    return (v >> o) & ((1 << n) - 1)


def _half(u, p):
    return float(np.frombuffer(u, np.float16, 1, p)[0])


class Resources:
    """the header: pages, hierarchy, counts"""


def find(u, start, end, bulk):
    """the offset of FNaniteResources at or after start (index buffers and more lie between the LOD and it), or -1"""
    i = start
    while True:
        i = u.find(b"NF", i, end)                 # the first root page opens with the fixup magic
        if i < 0:
            return -1
        o = i - 14                                # strip flags 2, resource flags 4, bulk index 4, root size 4
        if o >= start:
            flags, bi, n = struct.unpack_from("<Iii", u, o + 2)
            if u[o] <= 7 and u[o + 1] <= 7 and flags <= 0xFF and -1 <= bi < len(bulk) and 0 < n <= end - i:
                m = struct.unpack_from("<i", u, i + n)[0] if i + n + 4 <= end else 0
                if 0 < m < 1 << 16 and i + n + 4 + m * PAGE_STATE <= end and \
                        struct.unpack_from("<2I", u, i + n + 4)[0] == 0:
                    return o
        i += 1


def read_resources(u, o, end, pk, read):
    """FNaniteResources at o -> Resources (the pages' bytes are loaded when asked for)"""
    R = Resources()
    R.flags = struct.unpack_from("<I", u, o + 2)[0]
    r = Reader(u, o + 6, end, None)
    bi = struct.unpack_from("<i", u, o + 6)[0]
    if bi >= 0:
        bf = pk.bulk[bi][3]
        if bf & F_INLINE or not bf & (F_SEPARATE | F_OPTIONAL | F_MEMMAP):
            raise NaniteError("Nanite: inline streaming pages")
    R.bulk_ref = read_bulk(r, pk.bulk)
    p = r.p
    n = struct.unpack_from("<i", u, p)[0]
    R.root = bytes(u[p + 4:p + 4 + n])
    p += 4 + n
    m = struct.unpack_from("<i", u, p)[0]
    if m <= 0 or p + 4 + m * PAGE_STATE > end:
        raise NaniteError("Nanite: pages")
    st = np.frombuffer(u, "<u4", m * 5, p + 4).reshape(m, 5)
    R.pages = st[:, :4].astype(np.int64)          # bulk offset, bulk size, page size, first dependency
    R.n_deps = (st[:, 4] & 0xFFFF).astype(np.int64)
    p += 4 + m * PAGE_STATE
    nh = struct.unpack_from("<i", u, p)[0]
    if nh <= 0 or p + 4 + nh * HIERARCHY_NODE_SIZE > end:
        raise NaniteError("Nanite: hierarchy")
    R.nodes = bytes(u[p + 4:p + 4 + nh * HIERARCHY_NODE_SIZE])
    R.n_nodes = nh
    p += 4 + nh * HIERARCHY_NODE_SIZE
    k = struct.unpack_from("<i", u, p)[0]
    p += 4 + k * 4
    k = struct.unpack_from("<i", u, p)[0]
    if k < 0 or p + 4 + k * 4 > end:
        raise NaniteError("Nanite: dependencies")
    R.deps = np.frombuffer(u, "<u4", k, p + 4).astype(np.int64)
    p += 4 + k * 4
    k = struct.unpack_from("<i", u, p)[0]
    p += 4 + k * 2
    if p + 28 > end:
        raise NaniteError("Nanite: header")
    R.root_pages, R.pos_precision, R.nor_precision, R.in_tris, R.in_verts, R.in_meshes, R.in_uvs, R.clusters = \
        struct.unpack_from("<iiiIIHHI", u, p)
    R.end = p + 28
    if not 0 < R.root_pages <= m:
        raise NaniteError("Nanite: header")
    R._read, R._stream, R._page, R._groups = read, None, {}, None
    return R


class Page:
    pass


def page(R, i):
    """page i parsed down to its cluster headers"""
    if i in R._page:
        return R._page[i]
    if not 0 <= i < len(R.pages):
        raise NaniteError("Nanite: page index")
    off, size = int(R.pages[i][0]), int(R.pages[i][1])
    if i < R.root_pages:
        b = R.root[off:off + size]
    else:
        if R._stream is None:
            if R.bulk_ref is None:
                raise NaniteError("Nanite: no streaming pages")
            R._stream = bytes(load_bulk(R.bulk_ref, R._read))
        b = R._stream[off:off + size]
    if len(b) < size or size < 64:
        raise NaniteError("Nanite: page is cut")
    P = Page()
    P.b, P.index = b, i
    magic, nc, nhf, ncf = struct.unpack_from("<4H", b, 0)
    if magic != FIXUP_MAGIC:
        raise NaniteError("Nanite: page magic")
    P.fixups = np.frombuffer(b, "<u4", nhf * 4, 8).reshape(nhf, 4)
    P.disk = 8 + nhf * 16 + ncf * 8                    # the page disk header: the origin of its offsets
    n, _f4, P.n_refs, _dec, P.strip_at, P.refmask_at = struct.unpack_from("<6I", b, P.disk)
    if n != nc or n == 0 or n > 1 << MAX_CLUSTERS_PER_PAGE_BITS:
        raise NaniteError("Nanite: page header")
    P.n = n
    # per cluster: index data, page-cluster map, vertex refs, low / mid / high bytes, n refs, refs and new before dwords
    P.cdh = np.frombuffer(b, "<u4", n * 9, P.disk + 24).reshape(n, 9).astype(np.int64)
    P.gpu = P.disk + 24 + n * 36
    if struct.unpack_from("<I", b, P.gpu)[0] & 0xFFFF != n or P.gpu + 16 + 7 * n * 16 > len(b):
        raise NaniteError("Nanite: page GPU header")
    P.rows = np.frombuffer(b, "<u4", 7 * n * 4, P.gpu + 16).reshape(7, n, 4)
    P.num_verts = (P.rows[0, :, 0] & 511).astype(np.int64)
    P.num_tris = (P.rows[0, :, 1] & 255).astype(np.int64)
    h = np.frombuffer(b, np.float16, 7 * n * 8, P.gpu + 16).reshape(7, n, 8)
    P.lod_error = h[3, :, 6].astype(np.float64)
    P.flags = P.rows[4, :, 3]
    P.clusters = {}
    R._page[i] = P
    return P


def groups(R):
    """every group part of the mesh: clusters that are swapped together -> [(page, first cluster, count,
    max parent error)]. The hierarchy's leaves name them; those of streamed pages are placed by the pages' fixups"""
    if R._groups is not None:
        return R._groups
    where = {}
    for i in range(len(R.pages)):
        for pg, nc, start, _dep in page(R, i).fixups.tolist():
            where[(nc >> 6, nc & 63)] = (pg, start)
    out = []
    nd = R.nodes
    for k in range(R.n_nodes):
        for c in range(4):
            at = k * HIERARCHY_NODE_SIZE + c * HIERARCHY_SLICE
            ref, misc2 = struct.unpack_from("<2I", nd, at + 44)
            if misc2 == 0 or misc2 == 0xFFFFFFFF:
                continue                                   # empty, or an inner node
            perr = float(np.frombuffer(nd, np.float16, 1, at + 30)[0])
            if (k, c) in where:
                pg, start = where[(k, c)]
            elif ref != 0xFFFFFFFF:
                pg, start = ref >> MAX_CLUSTERS_PER_PAGE_BITS, ref & 255
            else:
                continue
            out.append((pg, start, misc2 & ((1 << MAX_CLUSTERS_PER_GROUP_BITS) - 1), perr))
    R._groups = out
    return out


def cut(R, T):
    """the clusters drawn at error T -> [(page, cluster)], triangles"""
    out, tris = [], 0
    for pg, start, n, perr in groups(R):
        if not perr > T:
            continue
        P = page(R, pg)
        for c in range(start, min(start + n, P.n)):
            if P.lod_error[c] <= T:
                out.append((pg, c))
                tris += int(P.num_tris[c])
    return out, tris


def errors(R):
    """the errors at which the cut changes, rising"""
    return sorted({0.0} | {float(e) for i in range(len(R.pages)) for e in page(R, i).lod_error})


def pick(R, budget, error=0.0):
    """the cut at `error`, or the finest coarser one within a triangle budget -> (clusters, triangles, T)"""
    errs = [float(error)] + [e for e in errors(R) if e > error]
    best = None
    lo, hi = 0, len(errs) - 1
    while lo <= hi:                                    # triangles fall as T grows
        mid = (lo + hi) // 2
        cl, tris = cut(R, errs[mid])
        if tris and tris <= budget:
            best = (cl, tris, errs[mid])
            hi = mid - 1
        else:
            lo = mid + 1
    if best is None:
        cl, tris = cut(R, errs[-1])
        best = (cl, tris, errs[-1])
    return best


# ------------------------------------------------------------------ a cluster
def _pop(x):
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) & 0xFFFFFFFF) >> 24


def _triangles(P, c):
    """the strip-coded triangles of cluster c -> (n, 3) vertex indices. Three bits a triangle (it starts a strip,
    it turns left, it brings a reference) and 5-bit back references to recent vertices; every triangle is found
    from the counts before it, so all are decoded at once (the engine's UnpackTriangleIndices, on arrays)"""
    b = P.b
    nt = int(P.num_tris[c])
    if nt == 0:
        return np.zeros((0, 3), np.int64)
    index_at = P.disk + int(P.cdh[c][0])
    nbytes = min(len(b) - index_at, (nt * 15 + 7) // 8 + 4)
    bits = np.zeros(nbytes * 8 + 64, np.int64)
    bits[:nbytes * 8] = np.unpackbits(np.frombuffer(b, np.uint8, nbytes, index_at), bitorder="little")
    w5 = 1 << np.arange(5)

    def rd(at):
        ok = at >= 0
        return (bits[np.where(ok, at, 0)[:, None] + np.arange(5)] @ w5) * ok
    M32 = 0xFFFFFFFF
    masks = np.frombuffer(b, "<u4", 12, P.disk + P.strip_at + c * 48).reshape(4, 3).astype(np.int64)
    t = np.arange(nt)
    dw, bi = t >> 5, t & 31
    S, L, W = masks[dw, 0], masks[dw, 1], masks[dw, 2]
    SL = S & L
    head_ref = (SL | (~S & M32)) & W
    prev = (1 << bi) - 1
    sh = np.maximum(dw * 10 - 10, 0)
    rb = np.where(dw > 0, (int(P.cdh[c][7]) >> sh) & 1023, 0)
    nb = np.where(dw > 0, (int(P.cdh[c][8]) >> sh) & 1023, 0)
    cur_ref = (_pop(SL & prev) << 1) + _pop(W & prev)
    n_ref = rb + cur_ref
    n_new = nb + (_pop(S & prev) << 1) + bi - cur_ref
    is_start, is_left, is_ref = (S >> bi) & 1, (L >> bi) & 1, (W >> bi) & 1
    base = n_new - 1
    at = (n_ref - (1 - is_start)) * 5
    d0, d1, d2 = rd(at), rd(at + 5), rd(at + 10)
    # a triangle that starts a strip: 0..3 of its vertices are references, the others are new
    refs = (is_left << 1) + is_ref
    sx = np.where(refs >= 1, base - d0, n_new)
    sy = np.where(refs >= 2, base - d1, n_new + (refs < 1))
    sz = np.where(refs >= 3, base - d2, n_new + (refs < 1) + (refs < 2))
    # one that goes on: two vertices of the triangle before, and one new or referenced
    pb = np.maximum(bi - 1, 0)
    new_in_prev = np.where((S >> pb) & 1, 3 - ((((L >> pb) & 1) << 1) | ((W >> pb) & 1)), 0)
    y = base + np.where((head_ref >> pb) & 1, new_in_prev - d0, 0)
    z = n_new + np.where(is_ref, -1 - d1, 0)
    # the third: left triangles look for the previous right / start one, right ones - left / start
    search = (S | (L ^ (M32 * is_left))) & prev
    fb = np.where(search > 0, np.frexp(np.maximum(search, 1).astype(np.float64))[1] - 1, 0)
    found_s = (S >> fb) & 1
    fprev = (1 << fb) - 1
    f_ref = (_pop(SL & fprev) << 1) + _pop(W & fprev)
    fn_new = nb + (_pop(S & fprev) << 1) + fb - f_ref
    fn_ref = rb + f_ref
    f_nrefs = (((L >> fb) & 1) << 1) + ((W >> fb) & 1)
    before_ref = np.where(fb >= 1, (head_ref >> np.maximum(fb - 1, 0)) & 1, 0)
    read_off = np.where(found_s, -is_left, 1)
    findex = (fn_new - 1) - rd((fn_ref - read_off) * 5)
    cond = np.where(found_s, f_nrefs >= 1 + is_left, before_ref)
    fnew = fn_new + np.where(found_s, is_left & (f_nrefs == 0), -1)
    x = np.where(cond, findex, fnew)
    y, z = np.where(is_left, z, y), np.where(is_left, y, z)
    st = is_start.astype(bool)
    return np.stack([np.where(st, sx, x), np.where(st, sy, y), np.where(st, sz, z)], 1)


def _planes(b, at, per, count, n):
    """`count` values per vertex of `per` bytes each, kept as byte planes (low, mid, high) and zigzag deltas ->
    (n, count) running sums, the planes after it"""
    v = np.zeros((n, count), np.int64)
    nxt = list(at)
    for k in range(per):
        v |= np.frombuffer(b, np.uint8, n * count, at[k]).reshape(n, count).astype(np.int64) << (8 * k)
        nxt[k] = at[k] + n * count
    v = (v >> 1) ^ -(v & 1)
    return np.cumsum(v, 0), nxt


class Cluster:
    pass


def cluster(R, pg, c):
    """cluster c of page pg, decoded: .raw (n, 3) int positions, .scale, .nor, .uv (first channel), .tri, .mat"""
    P = page(R, pg)
    if c in P.clusters:
        return P.clusters[c]
    if not 0 <= c < P.n:
        raise NaniteError("Nanite: cluster index")
    b = P.b
    rows = P.rows
    nv, nt = int(P.num_verts[c]), int(P.num_tris[c])
    C = Cluster()
    start = np.frombuffer(b, "<i4", 3, P.gpu + 16 + (P.n + c) * 16).astype(np.int64)
    bits = int(rows[1, c, 3])
    prec = _bits(bits, 6, 3) + MIN_POSITION_PRECISION
    pb = (_bits(bits, 5, 9), _bits(bits, 5, 14), _bits(bits, 5, 19))
    npr, tpr = _bits(bits, 4, 24), _bits(bits, 4, 28)
    dec = int(rows[5, c, 1])
    dec_at, tangents, n_uv, color_var = _bits(dec, 22, 0), _bits(dec, 1, 22), _bits(dec, 3, 23), _bits(dec, 1, 26)
    mat = int(rows[5, c, 3])
    # which vertices are references to those of other clusters
    n_refs = int(P.cdh[c][6])
    is_ref = np.unpackbits(np.frombuffer(b, np.uint8, 32, P.disk + P.refmask_at + c * 32), bitorder="little")[:nv] > 0
    ref_v, own_v = np.nonzero(is_ref)[0], np.nonzero(~is_ref)[0]
    if len(ref_v) != n_refs:
        raise NaniteError("Nanite: vertex references")
    raw = np.zeros((nv, 3), np.int64)
    nor = np.zeros((nv, 3), np.float32)
    uv = np.zeros((nv, 2), np.float32)
    n_own = len(own_v)
    at = [P.disk + int(P.cdh[c][3]), P.disk + int(P.cdh[c][4]), P.disk + int(P.cdh[c][5])]
    v, at = _planes(b, at, (max(pb) + 7) // 8, 3, n_own)
    for k in range(3):
        raw[own_v, k] = ((v[:, k] + (1 << (pb[k] - 1) if pb[k] else 0)) & ((1 << pb[k]) - 1)) + start[k]
    v, at = _planes(b, at, (npr + 7) // 8, 2, n_own)
    nm = (1 << npr) - 1
    f = (v & nm) * (2.0 / max(nm, 1)) - 1.0                # octahedral
    n3 = np.c_[f, 1.0 - np.abs(f[:, 0]) - np.abs(f[:, 1])]
    t = np.clip(-n3[:, 2], 0, 1)
    n3[:, 0] += np.where(n3[:, 0] >= 0, -t, t)
    n3[:, 1] += np.where(n3[:, 1] >= 0, -t, t)
    n3 /= np.maximum(np.linalg.norm(n3, axis=1), 1e-9)[:, None]
    nor[own_v] = n3
    if tangents:
        _v, at = _planes(b, at, (tpr + 1 + 7) // 8, 1, n_own)
    if color_var:
        _v, at = _planes(b, at, 1, 4, n_own)
    if n_uv:
        pu, pv = struct.unpack_from("<2I", b, P.gpu + dec_at)
        ub = (pu & 31, pv & 31)
        v, at = _planes(b, at, (max(ub) + 7) // 8, 2, n_own)
        em_mask = (1 << (UV_EXPONENT_BITS + UV_MANTISSA_BITS)) - 1
        for k, (pk_, nb) in enumerate(((pu, ub[0]), (pv, ub[1]))):
            e = ((v[:, k] & ((1 << nb) - 1)) + (pk_ >> 5)) & 0xFFFFFFFF
            neg = e <= em_mask
            em = np.where(neg, ~e, e) & em_mask
            x = (0x3F000000 + (em << (23 - UV_MANTISSA_BITS))).astype(np.uint32).view(np.float32).astype(np.float64)
            x = np.minimum(x * 2.0 - 1.0, x)               # denormals stretched from [0.5, 1) to [0, 1)
            uv[own_v, k] = np.where(neg, -x, x)
    C.raw, C.nor, C.uv, C.scale = raw, nor, uv, 2.0 ** -prec
    P.clusters[c] = C                          # before the references: they may point back into this page
    ref_at = P.disk + int(P.cdh[c][2])
    map_at = P.disk + int(P.cdh[c][1])
    deps0 = int(R.pages[pg][3])
    if n_refs:
        which = np.frombuffer(b, np.uint8, n_refs, ref_at).astype(np.int64)
        d = np.frombuffer(b, np.uint8, n_refs, ref_at + P.n_refs).astype(np.int64)
        sv = np.cumsum((d >> 1) ^ -(d & 1)) & 255          # the source vertex: deltas along the cluster's references
        for k in np.unique(which):
            data = struct.unpack_from("<I", b, map_at + int(k) * 4)[0]
            ppage, lc = data >> MAX_CLUSTERS_PER_PAGE_BITS, data & 255
            src = cluster(R, int(R.deps[deps0 + ppage - 1]) if ppage else pg, lc)
            m = which == k
            w, v = ref_v[m], sv[m]
            if int(v.max()) >= len(src.raw):
                raise NaniteError("Nanite: vertex reference")
            raw[w], nor[w], uv[w] = src.raw[v], src.nor[v], src.uv[v]
            if src.scale != C.scale:           # a parent of another precision
                raw[w] = np.round(src.raw[v] * (src.scale / C.scale))
    C.tri = _triangles(P, c)
    if nt and (C.tri.min() < 0 or C.tri.max() >= nv):
        raise NaniteError("Nanite: triangle indices")
    m = np.zeros(nt, np.int64)
    if mat < 0xFE000000:
        l0, l1 = _bits(mat, 7, 18) + 1, _bits(mat, 7, 25)
        m[:] = _bits(mat, 6, 12)
        m[:min(l0 + l1, nt)] = _bits(mat, 6, 6)
        m[:min(l0, nt)] = _bits(mat, 6, 0)
    else:
        tat, tl = P.gpu + _bits(mat, 19, 0) * 4, _bits(mat, 6, 19) + 1
        for k in range(tl):
            e = struct.unpack_from("<I", b, tat + k * 4)[0]
            m[_bits(e, 8, 0):_bits(e, 8, 0) + _bits(e, 8, 8)] = _bits(e, 6, 16)
    C.mat = m
    return C


def mesh(R, clusters):
    """the clusters of a cut as one mesh -> {"pos", "nor", "uv", "idx" (n, 3), "mat" (n)} (UE cm; vertices of
    one position, normal and UV welded)"""
    P, N, U, I, M = [], [], [], [], []
    base = 0
    for pg, c in clusters:
        C = cluster(R, pg, c)
        if not len(C.tri):
            continue
        P.append(C.raw * C.scale)
        N.append(C.nor)
        U.append(C.uv)
        I.append(C.tri + base)
        M.append(C.mat)
        base += len(C.raw)
    if not I:
        raise NaniteError("Nanite: no triangles")
    P, N, U, I, M = np.concatenate(P), np.concatenate(N), np.concatenate(U), np.concatenate(I), np.concatenate(M)
    key = np.concatenate([np.round(P * 64), np.round(N * 127), np.round(U * 4096)], 1).astype(np.int64)
    _u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    I = inv.reshape(-1)[I]
    ok = (I[:, 0] != I[:, 1]) & (I[:, 1] != I[:, 2]) & (I[:, 0] != I[:, 2])
    return {"pos": P[first].astype(np.float32), "nor": N[first], "uv": U[first], "idx": I[ok], "mat": M[ok]}


def size(R):
    """the mesh's box (dx, dy, dz) cm, from the boxes of the root page's clusters (the coarsest ones are there)"""
    P = page(R, 0)
    f = np.frombuffer(P.b, "<f4", 7 * P.n * 4, P.gpu + 16).reshape(7, P.n, 4)
    c, e = f[3, :, :3].astype(np.float64), f[4, :, :3].astype(np.float64)
    return (c + e).max(0) - (c - e).min(0)


def error_of(R, spec):
    """the error (cm) to take a mesh at. spec = (error, most triangles, share of the diagonal, share of the
    thinnest side): the error allowed is absolute, but a small or thin thing (a pipe, a railing, a sheet) falls
    apart at an error that a wall does not notice - for it the error is a share of its size"""
    d = size(R)
    return float(min(spec[0], spec[2] * np.linalg.norm(d), spec[3] * max(float(d.min()), 1.0)))


def lod_of(u, start, end, pk, read, spec, min_tris=0, count=False):
    """the Nanite mesh after a StaticMesh's LODs as one LOD of mesh.read_static_mesh ({pos, nor, uvs, colors, idx,
    sections}): the finest cut of the error `error_of` gives within spec[1] triangles. None: no Nanite data, or its
    cut has no more than min_tris triangles (the fallback LOD is as good). count: only the cut's triangles"""
    if not isinstance(u, (bytes, bytearray)):
        u = bytes(u[:end])
    o = find(u, start, end, pk.bulk)
    if o < 0:
        return None
    R = read_resources(u, o, end, pk, read)
    if count:
        return [pick(R, sp[1], error_of(R, sp))[1] for sp in spec]
    if R.in_tris <= min_tris:
        return None
    cl, tris, T = pick(R, spec[1], error_of(R, spec))
    if tris <= min_tris:
        return None
    m = mesh(R, cl)
    order = np.argsort(m["mat"], kind="stable")
    idx, mat = m["idx"][order], m["mat"][order]
    sections = []
    for k in np.unique(mat):
        w = np.nonzero(mat == k)[0]
        sections.append((int(k), int(w[0]) * 3, len(w), 0, len(m["pos"]) - 1))
    return {"pos": m["pos"], "nor": m["nor"], "uvs": [m["uv"]], "colors": None, "idx": idx.reshape(-1).astype(np.uint32),
            "sections": sections, "nanite": {"tris": int(len(idx)), "source_tris": int(R.in_tris), "error": float(T)}}
