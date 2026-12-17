"""Rays against a triangle mesh (the level's collision): the Rust module (native_rs/src/geo.rs), else native/geo.c
through ctypes, or numpy when neither is built (the same columns of a 2D grid; each batch of rays tests the triangles of the columns under
its bounding box - fine for the short rays of AI nodes and covers, slow for long sun rays over a whole level)."""
import ctypes
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ANY, CULL = 1, 2


def _load():
    name = {"win32": "geo.dll", "darwin": "geo.dylib"}.get(sys.platform, "geo.so")
    for d in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "native"),
              os.path.join(getattr(sys, "_MEIPASS", ""), "suu", "core", "native")):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            try:
                lib = ctypes.CDLL(p)
            except OSError:
                continue
            lib.geo_create.restype = ctypes.c_void_p
            lib.geo_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
                                       ctypes.c_float, ctypes.c_int, ctypes.c_int]
            lib.geo_free.argtypes = [ctypes.c_void_p]
            lib.geo_cast.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 3 + [ctypes.c_int] + [ctypes.c_void_p] * 2
            lib.geo_box.restype = ctypes.c_int
            lib.geo_box.argtypes = [ctypes.c_void_p] + [ctypes.c_float] * 4 + [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
            return lib
    return None


_lib = _load()


def _rust():
    from .fast import native
    return native if native is not None and hasattr(native, "Geo") else None


_rs = _rust()
BACKEND = "native" if (_lib or _rs) else "python"


class Mesh:
    """verts (N, 3) float32, tris (M, 3) uint32 in X-Ray coordinates."""

    def __init__(self, verts, tris, cell=None):
        self.v = np.ascontiguousarray(verts, np.float32)
        self.t = np.ascontiguousarray(tris, np.uint32)
        lo, hi = self.v.min(0), self.v.max(0)
        ext = max(float(hi[0] - lo[0]), float(hi[2] - lo[2]), 1.0)
        if cell is None:   # about 4 triangles per column on average, not under 0.5 m
            cell = max(0.5, ext / max(1.0, np.sqrt(len(self.t) / 4.0)))
        self.cell = float(cell)
        self.x0, self.z0 = float(lo[0]) - 1e-3, float(lo[2]) - 1e-3
        self.nx = int((hi[0] - self.x0) / cell) + 1
        self.nz = int((hi[2] - self.z0) / cell) + 1
        self.lo, self.hi = lo, hi
        self._h = None
        self._csr = None
        self._g = None
        if _rs is not None:              # the Rust module (native_rs/src/geo.rs): rays in parallel
            self._g = _rs.Geo(self.v, self.t, self.x0, self.z0, self.cell, self.nx, self.nz)
            return
        if _lib is not None:
            self._h = _lib.geo_create(self.v.ctypes.data, self.t.ctypes.data, len(self.t), self.x0, self.z0, self.cell,
                                      self.nx, self.nz)
        if not self._h:
            self._build_csr()

    def __del__(self):
        if self._h and _lib is not None:
            _lib.geo_free(self._h)
            self._h = None

    # ---- python side
    def _build_csr(self):
        tri = self.v[self.t]
        lo, hi = tri.min(1), tri.max(1)
        ix0 = np.clip(((lo[:, 0] - self.x0) // self.cell).astype(np.int64), 0, self.nx - 1)
        ix1 = np.clip(((hi[:, 0] - self.x0) // self.cell).astype(np.int64), 0, self.nx - 1)
        iz0 = np.clip(((lo[:, 2] - self.z0) // self.cell).astype(np.int64), 0, self.nz - 1)
        iz1 = np.clip(((hi[:, 2] - self.z0) // self.cell).astype(np.int64), 0, self.nz - 1)
        wx, wz = ix1 - ix0 + 1, iz1 - iz0 + 1
        k = wx * wz                                     # columns per triangle
        ids = np.repeat(np.arange(len(k), dtype=np.int64), k)
        j = np.arange(len(ids), dtype=np.int64) - np.repeat(np.cumsum(k) - k, k)
        w = wx[ids]
        cols = (iz0[ids] + j // w) * self.nx + ix0[ids] + j % w
        o = np.argsort(cols, kind="stable")
        self._csr = (np.searchsorted(cols[o], np.arange(self.nx * self.nz + 1)), ids[o].astype(np.uint32))

    def box(self, lo, hi):
        """Triangle ids under the x-z box."""
        if self._g is not None:
            return self._g.box(float(lo[0]), float(lo[2]), float(hi[0]), float(hi[2]))
        if self._h:
            nmax = 1 << 16
            seen = np.zeros(len(self.t), np.uint8)
            while True:
                out = np.empty(nmax, np.uint32)
                n = _lib.geo_box(self._h, float(lo[0]), float(lo[2]), float(hi[0]), float(hi[2]), out.ctypes.data, nmax,
                                 seen.ctypes.data)
                if n <= nmax:
                    return out[:n]
                nmax = n
        start, items = self._csr
        ix0, ix1 = [int(np.clip((x - self.x0) // self.cell, 0, self.nx - 1)) for x in (lo[0], hi[0])]
        iz0, iz1 = [int(np.clip((z - self.z0) // self.cell, 0, self.nz - 1)) for z in (lo[2], hi[2])]
        parts = [items[start[z * self.nx + ix0]:start[z * self.nx + ix1 + 1]] for z in range(iz0, iz1 + 1)]
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.uint32)

    def _cast_py(self, o, d, tmax, mode):
        n = len(o)
        out_t = np.full(n, -1.0, np.float32)
        out_id = np.full(n, -1, np.int32)
        # rays in the order of the columns they start in: a batch then covers a small patch, not the whole level
        col = (np.clip(((o[:, 2] - self.z0) // self.cell).astype(np.int64), 0, self.nz - 1) * self.nx
               + np.clip(((o[:, 0] - self.x0) // self.cell).astype(np.int64), 0, self.nx - 1))
        order = np.argsort(col, kind="stable")
        o, d, tmax = o[order], d[order], tmax[order]
        CH = 256
        for s in range(0, n, CH):
            oo, dd, tm = o[s:s + CH].astype(np.float64), d[s:s + CH].astype(np.float64), tmax[s:s + CH].astype(np.float64)
            end = oo + dd * tm[:, None]
            ids = self.box(np.minimum(oo, end).min(0), np.maximum(oo, end).max(0))
            if not len(ids):
                continue
            best = tm.copy()
            bid = np.full(len(oo), -1, np.int64)
            for c in range(0, len(ids), 4096):
                tri = self.v[self.t[ids[c:c + 4096]]].astype(np.float64)
                a, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
                p = np.cross(dd[:, None, :], e2[None])                     # (R, T, 3)
                det = np.einsum("tk,rtk->rt", e1, p)
                ok = det > 1e-12 if mode & CULL else np.abs(det) > 1e-12
                inv = 1.0 / np.where(ok, det, 1.0)
                sv = oo[:, None, :] - a[None]
                u = np.einsum("rtk,rtk->rt", sv, p) * inv
                q = np.cross(sv, e1[None])
                v = np.einsum("rk,rtk->rt", dd, q) * inv
                t = np.einsum("tk,rtk->rt", e2, q) * inv
                ok &= (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < best[:, None])
                t = np.where(ok, t, np.inf)
                j = t.argmin(1)
                tj = t[np.arange(len(oo)), j]
                better = tj < best
                best[better] = tj[better]
                bid[better] = ids[c + j[better]]
            hit = bid >= 0
            out_t[s:s + CH][hit] = best[hit]
            out_id[s:s + CH][hit] = bid[hit]
        res_t, res_id = np.empty_like(out_t), np.empty_like(out_id)
        res_t[order], res_id[order] = out_t, out_id
        return res_t, res_id

    def cast(self, origins, dirs, tmax, mode=0, threads=None):
        """-> (t, triangle id): t = -1 where nothing is hit within tmax (in units of |dir|)."""
        o = np.ascontiguousarray(origins, np.float32).reshape(-1, 3)
        d = np.ascontiguousarray(dirs, np.float32).reshape(-1, 3)
        tm = np.ascontiguousarray(np.broadcast_to(np.asarray(tmax, np.float32), (len(o),)))
        if self._g is not None:
            return self._g.cast(o, d, tm, int(mode))
        if not self._h:
            return self._cast_py(o, d, tm, mode)
        out_t = np.empty(len(o), np.float32)
        out_id = np.empty(len(o), np.int32)
        threads = threads or min(8, os.cpu_count() or 2)
        if len(o) < 4096 or threads < 2:
            _lib.geo_cast(self._h, len(o), o.ctypes.data, d.ctypes.data, tm.ctypes.data, mode, out_t.ctypes.data, out_id.ctypes.data)
            return out_t, out_id
        step = (len(o) + threads - 1) // threads

        def run(s):
            e = min(len(o), s + step)
            _lib.geo_cast(self._h, e - s, o[s:].ctypes.data, d[s:].ctypes.data, tm[s:].ctypes.data, mode,
                          out_t[s:].ctypes.data, out_id[s:].ctypes.data)
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(run, range(0, len(o), step)))
        return out_t, out_id
