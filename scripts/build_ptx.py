"""Builds suu/core/native/xrlc_light.ptx from xrlc_light.cu with NVRTC (no CUDA toolkit or GPU needed:
pip install nvidia-cuda-nvrtc-cu12, or a CUDA toolkit's nvrtc). The PTX is for compute_75 (RTX 20xx) and up; the
driver compiles it for the card. The program ships the .ptx, so this is only needed after changing the .cu.
Usage: python scripts/build_ptx.py [path to libnvrtc / nvrtc64_*.dll]"""
import ctypes
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "suu", "core", "native", "xrlc_light.cu")
OUT = os.path.join(ROOT, "suu", "core", "native", "xrlc_light.ptx")
ARCH = "compute_75"


def find_nvrtc():
    if len(sys.argv) > 1:
        return sys.argv[1]
    pats = []
    for p in sys.path:
        pats += [os.path.join(p, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*"),
                 os.path.join(p, "nvidia", "cuda_nvrtc", "bin", "nvrtc64_*.dll")]
    cp = os.environ.get("CUDA_PATH")
    if cp:
        pats += [os.path.join(cp, "bin", "nvrtc64_*.dll"), os.path.join(cp, "lib64", "libnvrtc.so*")]
    for pat in pats:
        hits = sorted(h for h in glob.glob(pat) if "builtins" not in h and ".alt." not in h)
        if hits:
            return hits[0]
    return None


def main():
    lib = find_nvrtc()
    if not lib:
        print("NVRTC not found: pip install nvidia-cuda-nvrtc-cu12 (or give its path)")
        return 1
    nv = ctypes.CDLL(lib)
    src = open(SRC, "rb").read()
    prog = ctypes.c_void_p()
    if nv.nvrtcCreateProgram(ctypes.byref(prog), src, b"xrlc_light.cu", 0, None, None):
        print("nvrtcCreateProgram failed")
        return 1
    opts = [f"--gpu-architecture={ARCH}".encode(), b"-default-device", b"--fmad=false"]
    arr = (ctypes.c_char_p * len(opts))(*opts)
    rc = nv.nvrtcCompileProgram(prog, len(opts), arr)
    n = ctypes.c_size_t()
    nv.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value)
    nv.nvrtcGetProgramLog(prog, log)
    if log.value.strip():
        print(log.value.decode(errors="replace"))
    if rc:
        print("compile failed", rc)
        return 1
    nv.nvrtcGetPTXSize(prog, ctypes.byref(n))
    ptx = ctypes.create_string_buffer(n.value)
    nv.nvrtcGetPTX(prog, ptx)
    with open(OUT, "wb") as f:
        f.write(ptx.value)
    print("built", os.path.relpath(OUT, ROOT), len(ptx.value), "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
