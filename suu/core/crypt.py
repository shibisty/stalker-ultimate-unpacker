"""File-table cipher of Shadow of Chernobyl archives (xrCore trivial_encryptor): byte substitution through a
256-entry alphabet + XOR with the engine's random32 stream. The two seeds are the constants of the open X-Ray
sources (trivial_encryptor.h): "russian" and "worldwide" keys."""

KEYS = (
    ("ru", 20091958, 20031955, 2048),
    ("ww", 6011979, 24031979, 1024),
    ("ru", 20091958, 20031955, 1024),
    ("ww", 6011979, 24031979, 2048),
)
_M = 0xFFFFFFFF
_back_cache = {}


def alphabet_back(table_seed, iterations):
    key = (table_seed, iterations)
    b = _back_cache.get(key)
    if b is None:
        a = list(range(256))
        s = table_seed & _M
        for _ in range(iterations):
            s = (0x08088405 * s + 1) & _M
            j = s >> 24
            while True:
                s = (0x08088405 * s + 1) & _M
                k = s >> 24
                if j != k:
                    break
            a[j], a[k] = a[k], a[j]
        b = bytearray(256)
        for i in range(256):
            b[a[i]] = i
        _back_cache[key] = b
    return b


def decode(src, table_seed, encrypt_seed, iterations) -> bytes:
    back = alphabet_back(table_seed, iterations)
    out = bytearray(len(src))
    s = encrypt_seed & _M
    for i, c in enumerate(src):
        s = (0x08088405 * s + 1) & _M
        out[i] = back[c ^ (s >> 24)]
    return bytes(out)
