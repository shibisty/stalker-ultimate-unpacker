"""Builds the native helpers (suu/core/native/*.c) for this machine: plain C libraries loaded with ctypes, so any
compiler fits - gcc / clang (MinGW on Windows, Xcode tools on macOS) or MSVC cl. Without them the program uses the
pure Python versions (slow LZHUF of the early builds, slow BC7 textures of DX11 mods).
Usage: python scripts/build_native.py [--quiet]   (exit code 0 even when no compiler is found)"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NATIVE = os.path.join(ROOT, "suu", "core", "native")
EXT = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
QUIET = "--quiet" in sys.argv


def say(*a):
    if not QUIET:
        print(*a)


def compilers():
    bits = 64 if sys.maxsize > 2**32 else 32
    found = []
    for cc in (os.environ.get("CC"), "gcc", "clang", "cc"):
        if cc and shutil.which(cc):
            found.append(("gcc", shutil.which(cc)))
    if sys.platform == "win32":
        for d in (r"C:\Qt\Tools", r"C:\msys64\mingw64\bin", r"C:\mingw64\bin", r"C:\ProgramData\mingw64\mingw64\bin"):
            if os.path.isdir(d):
                for root, _dirs, files in os.walk(d):
                    if "gcc.exe" in files and ("64" in root or bits == 32):
                        found.append(("gcc", os.path.join(root, "gcc.exe")))
                    if root.count(os.sep) - d.count(os.sep) > 3:
                        _dirs[:] = []
        if shutil.which("cl"):
            found.append(("cl", shutil.which("cl")))
    return found


def build(src, out):
    for kind, cc in compilers():
        if kind == "cl":
            cmd = [cc, "/nologo", "/O2", "/LD", src, "/Fe:" + out, "/Fo:" + os.path.dirname(out) + os.sep]
        else:
            cmd = [cc, "-O2", "-shared", "-o", out, src] + ([] if sys.platform == "win32" else ["-fPIC"])
            if sys.platform == "win32":
                cmd += ["-static-libgcc"]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=os.path.dirname(out))
        if r.returncode == 0 and os.path.isfile(out):
            say(f"built {os.path.relpath(out, ROOT)} with {cc}")
            return True
        say(f"{cc} failed:\n{r.stdout.decode(errors='replace')[-800:]}")
    return False


def main():
    ok = True
    for f in sorted(os.listdir(NATIVE)):
        if f.endswith(".c"):
            if not build(os.path.join(NATIVE, f), os.path.join(NATIVE, f[:-2] + EXT)):
                ok = False
                say(f"{f}: no C compiler found - the pure Python version will be used")
    if ok:
        sys.path.insert(0, ROOT)
        from suu.core import bc7, lzhuf
        say("LZHUF backend:", lzhuf.BACKEND, "· BC7 backend:", bc7.BACKEND)
    return 0


if __name__ == "__main__":
    sys.exit(main())
