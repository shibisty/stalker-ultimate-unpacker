"""Decompressors of Source 2 resources: LZ4 blocks (the lz4 package when installed, else a Python decoder) and
Zstandard (compression.zstd of Python 3.14, backports.zstd or the zstandard package)."""


def lz4_block(src, size, dst=None, dst_off=0):
    """an LZ4 block -> bytes of `size` (into dst at dst_off when given: chained blocks see earlier output as history;
    returns the end offset then)"""
    if dst is None:
        if size == 0:
            return b""
        try:
            import lz4.block
            return lz4.block.decompress(bytes(src), uncompressed_size=size)
        except ImportError:
            pass
        out = bytearray(size)
        n = _lz4_py(src, out, 0)
        return bytes(out[:n])
    return _lz4_py(src, dst, dst_off)


def _lz4_py(src, out, o):
    src = memoryview(bytes(src))
    p, n = 0, len(src)
    while p < n:
        tok = src[p]
        p += 1
        lit = tok >> 4
        if lit == 15:
            while True:
                b = src[p]
                p += 1
                lit += b
                if b != 255:
                    break
        out[o:o + lit] = src[p:p + lit]
        o += lit
        p += lit
        if p >= n:
            break
        off = src[p] | (src[p + 1] << 8)
        p += 2
        ml = tok & 15
        if ml == 15:
            while True:
                b = src[p]
                p += 1
                ml += b
                if b != 255:
                    break
        ml += 4
        s = o - off
        if off >= ml:
            out[o:o + ml] = out[s:s + ml]
        else:
            for k in range(ml):
                out[o + k] = out[s + k]
        o += ml
    return o


def zstd(src, size=None):
    data = bytes(src)
    try:
        from compression import zstd as z          # Python 3.14
        return z.decompress(data)
    except ImportError:
        pass
    try:
        from backports import zstd as z
        return z.decompress(data)
    except ImportError:
        pass
    import zstandard
    d = zstandard.ZstdDecompressor()
    if size:
        return d.decompress(data, max_output_size=size)
    return d.decompressobj().decompress(data)
