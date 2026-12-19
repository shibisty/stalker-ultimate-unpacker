"""xrLC's LightPoint on an NVIDIA card: native/xrlc_light.ptx (from xrlc_light.cu) through the CUDA driver API
(nvcuda.dll / libcuda.so.1, part of the driver; no CUDA toolkit). The tree is the Rust module's BVH
(suu_native.Shadow.arrays), so the GPU sees the same faces and sums the same way as the CPU path.

`gpu_for(fast)` -> GpuShadow or None (no card, no driver, SUU_GPU=0, or an error - `reason` says which).
Any CUDA error during a build makes GpuShadow.light_points raise; xrlc_light then goes on with the CPU and turns
the GPU off for the rest of the session."""
import ctypes
import os
import sys

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native")
PTX = os.path.join(HERE, "xrlc_light.ptx")
RAYS_PER_LAUNCH = 4_000_000        # one kernel stays well under Windows' 2 s display watchdog (TDR)
BLOCK = 128
reason = ""                        # why there is no GPU, for the report
_broken = False


class CudaError(RuntimeError):
    pass


class Driver:
    """The few driver calls we need, over ctypes. Device pointers are ints."""

    def __init__(self):
        name = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
        self.lib = ctypes.CDLL(name)
        self.ok(self.lib.cuInit(0), "cuInit")
        n = ctypes.c_int()
        self.ok(self.lib.cuDeviceGetCount(ctypes.byref(n)), "cuDeviceGetCount")
        if n.value < 1:
            raise CudaError("no CUDA device")
        dev = ctypes.c_int()
        self.ok(self.lib.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        buf = ctypes.create_string_buffer(256)
        self.lib.cuDeviceGetName(buf, 256, dev)
        self.name = buf.value.decode(errors="replace")
        self.ctx = ctypes.c_void_p()
        self.ok(self.lib.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, dev), "cuCtxCreate")
        self.mod = ctypes.c_void_p()
        with open(PTX, "rb") as f:
            ptx = f.read() + b"\0"
        self.ok(self.lib.cuModuleLoadData(ctypes.byref(self.mod), ptx), "cuModuleLoadData")
        self.fn = {}
        for k in ("light_dirs", "light_lamps"):
            h = ctypes.c_void_p()
            self.ok(self.lib.cuModuleGetFunction(ctypes.byref(h), self.mod, k.encode()), "cuModuleGetFunction")
            self.fn[k] = h

    def ok(self, rc, what):
        if rc:
            s = ctypes.c_char_p()
            try:
                self.lib.cuGetErrorString(rc, ctypes.byref(s))
            except Exception:  # noqa: BLE001
                pass
            raise CudaError(f"{what}: {rc} {s.value.decode() if s.value else ''}".strip())

    def current(self):                       # the build runs in a worker thread: the context goes with it
        self.ok(self.lib.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

    def alloc(self, nbytes):
        p = ctypes.c_uint64()
        self.ok(self.lib.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(max(4, nbytes))), "cuMemAlloc")
        return p.value

    def free(self, p):
        self.lib.cuMemFree_v2(ctypes.c_uint64(p))

    def htod(self, p, a):
        a = np.ascontiguousarray(a)
        self.ok(self.lib.cuMemcpyHtoD_v2(ctypes.c_uint64(p), a.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(a.nbytes)),
                "cuMemcpyHtoD")

    def dtoh(self, a, p):
        self.ok(self.lib.cuMemcpyDtoH_v2(a.ctypes.data_as(ctypes.c_void_p), ctypes.c_uint64(p), ctypes.c_size_t(a.nbytes)),
                "cuMemcpyDtoH")

    def zero(self, p, nbytes):
        self.ok(self.lib.cuMemsetD32_v2(ctypes.c_uint64(p), 0, ctypes.c_size_t(nbytes // 4)), "cuMemsetD32")

    def launch(self, name, threads, args):
        """args: ctypes values (c_uint64 for pointers, c_uint32, c_float), in the kernel's order"""
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
        grid = (threads + BLOCK - 1) // BLOCK
        self.ok(self.lib.cuLaunchKernel(self.fn[name], grid, 1, 1, BLOCK, 1, 1, 0, None, ptrs, None), "cuLaunchKernel")

    def sync(self):
        self.ok(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")


def _morton_order(P):
    lo, hi = P.min(0), P.max(0)
    q = ((P - lo) / np.maximum(hi - lo, 1e-6) * 1023).astype(np.uint64)

    def spread(x):
        x = x & np.uint64(0x3FF)
        x = (x | (x << np.uint64(16))) & np.uint64(0x030000FF)
        x = (x | (x << np.uint64(8))) & np.uint64(0x0300F00F)
        x = (x | (x << np.uint64(4))) & np.uint64(0x030C30C3)
        return (x | (x << np.uint64(2))) & np.uint64(0x09249249)
    return np.argsort(spread(q[:, 0]) | (spread(q[:, 1]) << np.uint64(1)) | (spread(q[:, 2]) << np.uint64(2)),
                      kind="stable")


class GpuShadow:
    """The BVH on the card and LightPoint for many points (the same result as suu_native.Shadow.light_points)."""

    def __init__(self, fast, driver):
        self.d = driver
        nodes, faces = fast.arrays()
        self.d.current()
        self.nodes = self.d.alloc(nodes.nbytes)
        self.d.htod(self.nodes, nodes)
        self.faces = self.d.alloc(faces.nbytes)
        self.d.htod(self.faces, faces)
        self.name = driver.name

    def __del__(self):
        try:
            self.d.current()
            self.d.free(self.nodes)
            self.d.free(self.faces)
        except Exception:  # noqa: BLE001
            pass

    def light_points(self, P, N, hemi, he, sun, se, lpos, lcol, lpar, what, lift, reach=1000.0):
        """P, N (n, 3) f32 -> (n, 5) f32: r g b sun hemi, not halved (as suu_native.Shadow.light_points)"""
        d = self.d
        n = len(P)
        out = np.zeros((n, 5), np.float32)
        if n == 0:
            return out
        P = np.asarray(P, np.float32)
        N = np.asarray(N, np.float32)
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        order = _morton_order(P)
        P, N = np.ascontiguousarray(P[order]), np.ascontiguousarray(N[order])
        PN = np.ascontiguousarray(P + N * np.float32(lift), np.float32)
        d.current()
        bufs = []

        def up(a):
            a = np.ascontiguousarray(a, np.float32)
            p = d.alloc(a.nbytes)
            bufs.append(p)
            d.htod(p, a)
            return p

        def zeros(count):
            p = d.alloc(count * 4)
            bufs.append(p)
            d.zero(p, count * 4)
            return p
        try:
            gp, gpn, gn = up(P), up(PN), up(N)
            U, F, I = ctypes.c_uint64, ctypes.c_float, ctypes.c_uint32
            res = {}
            for bit, dirs, energy, nudge, slot in ((2, sun, se, 0.0, 3), (4, hemi, he, 0.001, 4)):
                dirs = np.asarray(dirs, np.float32).reshape(-1, 3)
                if not (what & bit) or not len(dirs):
                    continue
                gd, go = up(dirs), zeros(n)
                step = max(1, RAYS_PER_LAUNCH // n)
                for k0 in range(0, len(dirs), step):
                    nk = min(step, len(dirs) - k0)
                    d.launch("light_dirs", n * nk, [U(self.nodes), U(self.faces), U(gpn), U(gn), I(n), U(gd), I(k0),
                                                    I(nk), F(nudge), F(reach), F(energy), U(go)])
                res[slot] = go
            lpar = np.asarray(lpar, np.float32).reshape(-1, 5)
            if (what & 1) and len(lpar):
                gl, gc, gr, go = up(lpos), up(lcol), up(lpar), zeros(n * 3)
                step = max(1, RAYS_PER_LAUNCH // n)
                for l0 in range(0, len(lpar), step):
                    nl = min(step, len(lpar) - l0)
                    d.launch("light_lamps", n * nl, [U(self.nodes), U(self.faces), U(gp), U(gpn), U(gn), I(n), U(gl),
                                                     U(gc), U(gr), I(l0), I(nl), U(go)])
                res["rgb"] = go
            d.sync()
            sorted_out = np.zeros((n, 5), np.float32)
            for slot, p in res.items():
                if slot == "rgb":
                    a = np.empty((n, 3), np.float32)
                    d.dtoh(a, p)
                    sorted_out[:, :3] = a
                else:
                    a = np.empty(n, np.float32)
                    d.dtoh(a, p)
                    sorted_out[:, slot] = a
            out[order] = sorted_out
            return out
        finally:
            for p in bufs:
                d.free(p)


_driver = None


def gpu_for(fast):
    """A GpuShadow for this tree, or None (see `reason`)."""
    global _driver, reason
    if fast is None or not hasattr(fast, "arrays"):
        reason = "no Rust module"
        return None
    if os.environ.get("SUU_GPU", "1") == "0":
        reason = "off (SUU_GPU=0)"
        return None
    if _broken:
        return None
    if not os.path.isfile(PTX):
        reason = "xrlc_light.ptx missing"
        return None
    try:
        if _driver is None:
            _driver = Driver()
        return GpuShadow(fast, _driver)
    except Exception as e:  # noqa: BLE001 - no card, an old driver, out of memory: the CPU does it
        reason = str(e) or e.__class__.__name__
        return None


def broke(e):
    """A CUDA error during a build: the GPU stays off from now on."""
    global _broken, reason
    _broken = True
    reason = f"error, off: {e}"
