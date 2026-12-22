"""BLAKE3 (one-shot), after the specification and reference implementation (CC0 / Apache-2.0); a port of gmvjs
unreal5 blake3.ts. IoStore's FIoHash of a chunk is the first 20 bytes of BLAKE3 of its data. Pure Python: for
checks of single chunks (tests, a "verify" read), not for bulk reading."""
import struct

IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
CHUNK_START, CHUNK_END, PARENT, ROOT = 1, 2, 4, 8
M32 = 0xFFFFFFFF


def _rot(x, n):
    return ((x >> n) | (x << (32 - n))) & M32


def _compress(cv, block, counter, length, flags):
    v = list(cv[:8]) + list(IV[:4]) + [counter & M32, (counter >> 32) & M32, length, flags]
    m = list(block)

    def g(a, b, c, d, x, y):
        v[a] = (v[a] + v[b] + x) & M32
        v[d] = _rot(v[d] ^ v[a], 16)
        v[c] = (v[c] + v[d]) & M32
        v[b] = _rot(v[b] ^ v[c], 12)
        v[a] = (v[a] + v[b] + y) & M32
        v[d] = _rot(v[d] ^ v[a], 8)
        v[c] = (v[c] + v[d]) & M32
        v[b] = _rot(v[b] ^ v[c], 7)
    for _r in range(7):
        g(0, 4, 8, 12, m[0], m[1]); g(1, 5, 9, 13, m[2], m[3]); g(2, 6, 10, 14, m[4], m[5]); g(3, 7, 11, 15, m[6], m[7])  # noqa: E702
        g(0, 5, 10, 15, m[8], m[9]); g(1, 6, 11, 12, m[10], m[11]); g(2, 7, 8, 13, m[12], m[13]); g(3, 4, 9, 14, m[14], m[15])  # noqa: E702
        m = [m[PERM[i]] for i in range(16)]
    return [v[i] ^ v[i + 8] for i in range(8)] + [v[i + 8] ^ cv[i] for i in range(8)]


def _words(u, p, n):
    b = bytes(u[p:p + n]) + b"\0" * (64 - n)
    return list(struct.unpack("<16I", b))


def _chunk(u, p, n, counter):
    cv = IV
    blocks = max(1, (n + 63) // 64)
    for b in range(blocks - 1):
        cv = _compress(cv, _words(u, p + b * 64, 64), counter, 64, CHUNK_START if b == 0 else 0)[:8]
    last = n - (blocks - 1) * 64
    return list(cv), _words(u, p + (blocks - 1) * 64, last), last, (CHUNK_START if blocks == 1 else 0) | CHUNK_END


def blake3(u, out_len=32):
    u = memoryview(bytes(u))
    n = max(1, (len(u) + 1023) // 1024)
    if n == 1:
        cv, blk, ln, fl = _chunk(u, 0, len(u), 0)
    else:
        stack = []
        for c in range(n - 1):
            o = _chunk(u, c * 1024, 1024, c)
            cvc = _compress(o[0], o[1], c, o[2], o[3])[:8]
            total = c + 1
            while total & 1 == 0:
                cvc = _compress(IV, stack.pop() + cvc, 0, 64, PARENT)[:8]
                total >>= 1
            stack.append(cvc)
        last = n - 1
        o = _chunk(u, last * 1024, len(u) - last * 1024, last)
        cvc = _compress(o[0], o[1], last, o[2], o[3])[:8]
        while len(stack) > 1:
            cvc = _compress(IV, stack.pop() + cvc, 0, 64, PARENT)[:8]
        cv, blk, ln, fl = list(IV), stack.pop() + cvc, 64, PARENT
    out = _compress(cv, blk, 0, ln, fl | ROOT)
    return struct.pack("<8I", *out[:8])[:out_len]
