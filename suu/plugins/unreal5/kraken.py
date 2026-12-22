"""Oodle (Kraken) decompression of Unreal Engine 5 IoStore blocks: the Rust module (native_rs/src/kraken.rs) when it
is built, else the Python port below (both after gmvjs @gmvjs/codecs/oodle.ts). The Python one is slow (about a
second per 256 KB block): enough to look at a few files, not to read a game."""
from ...core.fast import native


class OodleError(ValueError):
    pass


def have_native():
    return native is not None and hasattr(native, "oodle")


def decompress(src, size):
    if have_native():
        try:
            return native.oodle(bytes(src), int(size))
        except ValueError as e:
            raise OodleError(str(e)) from None
    from . import kraken_py
    try:
        return kraken_py.decompress(bytes(src), int(size))
    except kraken_py.Bad:
        raise OodleError("Oodle: повреждённые данные Kraken") from None
