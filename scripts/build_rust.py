"""Builds the Rust module (native_rs/) with cargo and puts it next to the C helpers as suu/core/native/suu_native.pyd
(Windows) or .so (Linux, macOS). Without cargo nothing happens: the program then uses its Python versions.
Usage: python scripts/build_rust.py [--quiet] [--debug] [--if-stale]
--if-stale: only when the module is missing or older than a file of native_rs/ (run.bat calls it at every start).
First time with Rust: install it from https://rustup.rs (on Windows rustup asks for the MSVC build tools; the
"Desktop development with C++" workload of the Visual Studio Build Tools is enough)."""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRATE = os.path.join(ROOT, "native_rs")
OUT = os.path.join(ROOT, "suu", "core", "native")
QUIET = "--quiet" in sys.argv
DEBUG = "--debug" in sys.argv
IF_STALE = "--if-stale" in sys.argv


def stale():
    """the built module is missing or older than the crate's sources"""
    dst = os.path.join(OUT, "suu_native.pyd" if sys.platform == "win32" else "suu_native.so")
    if not os.path.isfile(dst):
        return True
    built = os.path.getmtime(dst)
    for d, _dirs, files in os.walk(CRATE):
        if os.path.basename(d) == "target" or os.sep + "target" + os.sep in d + os.sep:
            continue
        for f in files:
            if f.endswith((".rs", ".toml")) and os.path.getmtime(os.path.join(d, f)) > built:
                return True
    return False


def say(*a):
    if not QUIET:
        print(*a)


def cargo():
    c = shutil.which("cargo")
    if c:
        return c
    home = os.environ.get("CARGO_HOME") or os.path.join(os.path.expanduser("~"), ".cargo")
    c = os.path.join(home, "bin", "cargo.exe" if sys.platform == "win32" else "cargo")
    return c if os.path.isfile(c) else None


def main():
    if IF_STALE and not stale():
        return 0
    c = cargo()
    if c is None:
        say("cargo not found - install Rust from https://rustup.rs; the Python versions are used meanwhile")
        return 0
    target = os.environ.get("CARGO_TARGET_DIR") or os.path.join(CRATE, "target")
    env = dict(os.environ, CARGO_TARGET_DIR=target, PYO3_PYTHON=sys.executable)
    cmd = [c, "build"] + ([] if DEBUG else ["--release"])
    say(" ".join(cmd))
    r = subprocess.run(cmd, cwd=CRATE, env=env)
    if r.returncode != 0:
        say("the Rust build failed; the Python versions are used")
        return 0
    prof = "debug" if DEBUG else "release"
    names = {"win32": ("suu_native.dll", "suu_native.pyd"), "darwin": ("libsuu_native.dylib", "suu_native.so")}
    src, dst = names.get(sys.platform, ("libsuu_native.so", "suu_native.so"))
    src = os.path.join(target, prof, src)
    if not os.path.isfile(src):
        say("built, but", src, "is missing")
        return 0
    os.makedirs(OUT, exist_ok=True)
    dst = os.path.join(OUT, dst)
    try:
        shutil.copy2(src, dst)
    except PermissionError:
        say(dst, "is in use (the program is running?) - close it and build again")
        return 0
    say("built", os.path.relpath(dst, ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
