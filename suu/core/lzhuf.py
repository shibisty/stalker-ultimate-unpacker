"""LZHUF (LZSS + adaptive Huffman, Okumura 1988) as used by xrCore: N=4096, F=60, the tree is rebuilt at root
frequency 0x4000. X-Ray packs chunks flagged 0x80000000 this way (archive file tables, files of .xrp archives).
Input: u32 unpacked size + bit stream.

The native decoder (native/lzhuf.c, built by scripts/build_native.py) is ~100 times faster; without it the pure
Python one below is used."""
import ctypes
import os
import sys
N, F, THRESHOLD = 4096, 60, 2
N_CHAR = 256 - THRESHOLD + F
T = N_CHAR * 2 - 1
R = T - 1
MAX_FREQ = 0x4000

D_CODE = bytearray(256)
D_LEN = bytearray(256)
_i = _code = 0
for _len, _n in ((3, 1), (4, 3), (5, 8), (6, 12), (7, 24), (8, 16)):
    for _k in range(_n):
        for _r in range(1 << (8 - _len)):
            D_CODE[_i] = _code
            D_LEN[_i] = _len
            _i += 1
        _code += 1


class LzhufError(ValueError):
    pass


def _load_native():
    names = {"win32": "lzhuf.dll", "darwin": "lzhuf.dylib"}.get(sys.platform, "lzhuf.so")
    for d in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "native"),
              os.path.join(getattr(sys, "_MEIPASS", ""), "suu", "core", "native")):
        p = os.path.join(d, names)
        if os.path.isfile(p):
            try:
                lib = ctypes.CDLL(p)
                fn = lib.lzhuf_decode
                fn.argtypes = (ctypes.c_char_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64)
                fn.restype = ctypes.c_int64
                return fn
            except (OSError, AttributeError):
                pass
    return None


_native = _load_native()
BACKEND = "native" if _native else "python"


def decompress(src, out_size=None) -> bytes:
    if _native is not None:
        src = bytes(src)
        if out_size is None:
            if len(src) < 4:
                raise LzhufError("LZHUF: stream too short")
            size, body = int.from_bytes(src[:4], "little"), src[4:]
        else:
            size, body = out_size, src
        if size > max(1 << 16, len(src) * 64):
            raise LzhufError(f"LZHUF: implausible size {size} (encrypted or damaged data)")
        out = ctypes.create_string_buffer(size)
        _native(body, len(body), out, size)   # ctypes releases the GIL: other threads keep working
        return out.raw
    return decompress_py(src, out_size)


def decompress_py(src, out_size=None) -> bytes:
    src = bytes(src)
    ip = 0
    if out_size is None:
        if len(src) < 4:
            raise LzhufError("LZHUF: stream too short")
        size = int.from_bytes(src[:4], "little")
        ip = 4
    else:
        size = out_size
    if size > max(1 << 16, len(src) * 64):
        raise LzhufError(f"LZHUF: implausible size {size} (encrypted or damaged data)")
    out = bytearray(size)
    freq = [0] * (T + 1)
    prnt = [0] * (T + N_CHAR)
    son = [0] * T
    for i in range(N_CHAR):
        freq[i] = 1
        son[i] = i + T
        prnt[i + T] = i
    i, j = 0, N_CHAR
    while j <= R:
        freq[j] = freq[i] + freq[i + 1]
        son[j] = i
        prnt[i] = prnt[i + 1] = j
        i += 2
        j += 1
    freq[T] = 0xFFFF
    prnt[R] = 0

    n_src = len(src)
    # bit reader: `acc` holds `cnt` unread bits (MSB first); past the end the stream reads as zeros
    acc = 0
    cnt = 0
    text = bytearray(b" " * N)
    r = N - F
    o = 0
    mask = N - 1
    d_code, d_len = D_CODE, D_LEN
    while o < size:
        # --- decode char
        c = son[R]
        while c < T:
            if cnt == 0:
                if ip < n_src:
                    acc = src[ip]
                    ip += 1
                else:
                    acc = 0
                cnt = 8
            cnt -= 1
            c = son[c + ((acc >> cnt) & 1)]
        c -= T
        # --- update tree
        if freq[R] == MAX_FREQ:
            j = 0
            for i in range(T):
                if son[i] >= T:
                    freq[j] = (freq[i] + 1) >> 1
                    son[j] = son[i]
                    j += 1
            i, j = 0, N_CHAR
            while j < T:
                f = freq[i] + freq[i + 1]
                freq[j] = f
                k = j - 1
                while f < freq[k]:
                    k -= 1
                k += 1
                freq[k + 1:j + 1] = freq[k:j]
                freq[k] = f
                son[k + 1:j + 1] = son[k:j]
                son[k] = i
                i += 2
                j += 1
            for i in range(T):
                k = son[i]
                if k >= T:
                    prnt[k] = i
                else:
                    prnt[k] = prnt[k + 1] = i
        n = prnt[c + T]
        while True:
            freq[n] += 1
            k = freq[n]
            l = n + 1
            if k > freq[l]:
                l += 1
                while k > freq[l]:
                    l += 1
                l -= 1
                freq[n] = freq[l]
                freq[l] = k
                i = son[n]
                prnt[i] = l
                if i < T:
                    prnt[i + 1] = l
                j = son[l]
                son[l] = i
                prnt[j] = n
                if j < T:
                    prnt[j + 1] = n
                son[n] = j
                n = l
            n = prnt[n]
            if n == 0:
                break
        # --- output
        if c < 256:
            out[o] = c
            o += 1
            text[r] = c
            r = (r + 1) & mask
        else:
            # position: 8 bits -> table, then d_len-2 more bits
            while cnt < 8:
                acc = (acc << 8) | (src[ip] if ip < n_src else 0)
                ip += 1
                cnt += 8
            cnt -= 8
            i = (acc >> cnt) & 0xFF
            acc &= (1 << cnt) - 1
            hi = d_code[i] << 6
            j = d_len[i] - 2
            while j:
                if cnt == 0:
                    acc = src[ip] if ip < n_src else 0
                    ip += 1
                    cnt = 8
                cnt -= 1
                i = (i << 1) + ((acc >> cnt) & 1)
                j -= 1
            p = (r - (hi | (i & 0x3F)) - 1) & mask
            ln = c - 255 + THRESHOLD
            for k in range(ln):
                if o >= size:
                    break
                b = text[(p + k) & mask]
                out[o] = b
                o += 1
                text[r] = b
                r = (r + 1) & mask
    return bytes(out)
