"""The Rust module suu_native (native_rs/, built by scripts/build_rust.py into suu/core/native/suu_native.pyd on
Windows, .so elsewhere). `native` is the module or None; every user keeps a pure Python way for None.
SUU_NO_NATIVE=1 in the environment turns it off (to compare the two)."""
import importlib.machinery
import importlib.util
import os

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native")
native = None
error = ""


def _load():
    global native, error
    if os.environ.get("SUU_NO_NATIVE"):
        error = "off (SUU_NO_NATIVE)"
        return
    for name in ("suu_native.pyd", "suu_native.so", "suu_native.dylib"):
        path = os.path.join(HERE, name)
        if not os.path.isfile(path):
            continue
        try:
            loader = importlib.machinery.ExtensionFileLoader("suu_native", path)
            spec = importlib.util.spec_from_file_location("suu_native", path, loader=loader)
            mod = importlib.util.module_from_spec(spec)
            loader.exec_module(mod)
            native = mod
            return
        except Exception as e:  # noqa: BLE001 - an old or foreign build: the Python ways are used
            error = f"{name}: {e}"
    if not error:
        error = "not built"


_load()
