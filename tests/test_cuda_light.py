"""The CUDA path of LightPoint (suu/core/cuda_light.py + native/xrlc_light.cu).

Without a card: the .cu is compiled as plain C++ (its kernels then run on the CPU, one thread after another) and a
stand-in driver hands cuda_light's launches to it - the uploads, Morton order, launch splitting and argument order
are the real ones. The result must equal the Rust CPU path. With a card (CUDA driver), the real GPU is compared too."""
import ctypes
import os
import shutil
import subprocess

import numpy as np
import pytest

from suu.core import cuda_light, xrlc_light as xl
from suu.core.fast import native
from suu.core.shadow_scene import ShadowScene

CU = os.path.join(os.path.dirname(cuda_light.__file__), "native", "xrlc_light.cu")
pytestmark = pytest.mark.skipif(not hasattr(getattr(native, "Shadow", None), "arrays"),
                                reason="Rust module with Shadow.arrays not built")


class HostDriver:
    """cuda_light.Driver's calls on host memory; launches run the C++ build of the kernels."""
    name = "host"

    def __init__(self, lib):
        self.lib = lib
        self.mem = {}
        self.launches = []

    def current(self):
        pass

    def alloc(self, nbytes):
        a = np.zeros(max(4, nbytes), np.uint8)
        self.mem[a.ctypes.data] = a
        return a.ctypes.data

    def free(self, p):
        self.mem.pop(p, None)

    def htod(self, p, a):
        a = np.ascontiguousarray(a)
        self.mem[p][:a.nbytes] = a.view(np.uint8).ravel()

    def dtoh(self, a, p):
        a.view(np.uint8).ravel()[:] = self.mem[p][:a.nbytes]

    def zero(self, p, nbytes):
        self.mem[p][:nbytes] = 0

    def launch(self, name, threads, args):
        self.launches.append((name, threads))
        conv = [ctypes.c_void_p(a.value) if isinstance(a, ctypes.c_uint64) else a for a in args]
        getattr(self.lib, name)(*conv)

    def sync(self):
        pass


@pytest.fixture(scope="module")
def host_lib(tmp_path_factory):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no C++ compiler")
    so = str(tmp_path_factory.mktemp("cu") / "xl_host.so")
    subprocess.run([cxx, "-O2", "-shared", "-fPIC", "-x", "c++", CU, "-o", so], check=True)
    lib = ctypes.CDLL(so)
    for k in ("light_dirs", "light_lamps"):
        getattr(lib, k).restype = None
    return lib


def _scene():
    rng = np.random.default_rng(5)
    v = np.array([[-40, 0, -40], [40, 0, -40], [40, 0, 40], [-40, 0, 40]], float)
    tris = [v[[[0, 2, 1], [0, 3, 2]]]]
    clear = [0.0, 0.0]
    for _ in range(80):                                   # plates over a floor, a third of them see-through
        c = rng.uniform([-20, 0.5, -20], [20, 6, 20])
        h = rng.uniform(0.3, 3.0)
        q = np.array([[-h, 0, -h], [h, 0, -h], [h, 0, h], [-h, 0, h]]) + c
        tris.append(q[[[0, 2, 1], [0, 3, 2]]])
        clear += [0.6, 0.6] if rng.random() < 0.33 else [0.0, 0.0]
    sc = ShadowScene(np.concatenate(tris), np.array(clear))
    P = np.c_[rng.uniform(-20, 20, 2500), np.zeros(2500), rng.uniform(-20, 20, 2500)]
    N = np.c_[rng.normal(0, 0.3, 2500), np.ones(2500), rng.normal(0, 0.3, 2500)]
    lamps = [{"pos": (1, 4, 2), "color": (1.0, 0.8, 0.6), "range": 15.0, "a": (1.0, 0.1, 0.05)},
             {"pos": (-8, 2, -5), "color": (0.2, 0.4, 1.0), "range": 9.0, "a": (0.5, 0.0, 0.2)}]
    return sc, P, N, xl.Lights(np.array([0.3, -1.0, 0.2]), lamps, 2, 2, falloff=True)


def _args(P, N, L):
    pos, col, par = xl._lamp_arrays(L)
    return (np.ascontiguousarray(P, np.float32), np.ascontiguousarray(N, np.float32),
            np.ascontiguousarray(L.hemi_dirs, np.float32), float(L.hemi_energy),
            np.ascontiguousarray(L.sun_dirs, np.float32), float(L.sun_energy), pos, col, par, 7, 0.01)


def test_kernels_equal_the_cpu(host_lib, monkeypatch):
    sc, P, N, L = _scene()
    cpu = sc.fast.light_points(*_args(P, N, L))
    drv = HostDriver(host_lib)
    monkeypatch.setattr(cuda_light, "RAYS_PER_LAUNCH", 20_000)   # several launches per kind
    g = cuda_light.GpuShadow(sc.fast, drv)
    out = g.light_points(*_args(P, N, L))
    assert sum(1 for k, _n in drv.launches if k == "light_dirs") > 2
    assert np.abs(out - cpu).max() < 1e-4
    assert out[:, 4].mean() > 0.1 and out[:, :3].sum() > 0           # it lit something


def test_light_point_uses_the_gpu_and_falls_back(host_lib, monkeypatch):
    sc, P, N, L = _scene()
    monkeypatch.setattr(xl, "GPU_MIN_POINTS", 100)
    ref = xl.light_point(sc, P, N, L)                     # no card here: the CPU (or a real card)
    sc._gpu, sc._gpu_tried = cuda_light.GpuShadow(sc.fast, HostDriver(host_lib)), True
    got = xl.light_point(sc, P, N, L)
    for a, b in zip(ref, got):
        assert np.abs(a - b).max() < 1e-4

    class Broken(HostDriver):
        def launch(self, *a):
            raise cuda_light.CudaError("cuLaunchKernel: 719 launch failed")
    sc._gpu = cuda_light.GpuShadow(sc.fast, Broken(host_lib))
    monkeypatch.setattr(cuda_light, "_broken", False)
    got = xl.light_point(sc, P, N, L)                     # the error: the CPU finishes the job
    assert sc._gpu is None and cuda_light._broken
    for a, b in zip(ref, got):
        assert np.abs(a - b).max() < 1e-4
    monkeypatch.setattr(cuda_light, "_broken", False)


def test_real_gpu_if_there_is_one():
    try:
        drv = cuda_light.Driver()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no CUDA: {e}")
    sc, P, N, L = _scene()
    out = cuda_light.GpuShadow(sc.fast, drv).light_points(*_args(P, N, L))
    assert np.abs(out - sc.fast.light_points(*_args(P, N, L))).max() < 1e-3
