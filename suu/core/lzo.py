"""LZO1X decompression. Uses a native library when one is installed (lzallright or python-lzo),
otherwise a pure Python decoder (slow, but always available)."""

_native = None
try:
    import lzallright as _lza  # pip install lzallright
    _lz = _lza.LZOCompressor()

    def _native(src, out_len):
        return bytes(_lz.decompress(bytes(src), output_size_hint=out_len))
except Exception:  # noqa: BLE001
    try:
        import lzo as _pylzo  # pip install python-lzo

        def _native(src, out_len):
            return _pylzo.decompress(bytes(src), False, out_len)
    except Exception:  # noqa: BLE001
        _native = None

BACKEND = "native" if _native else "python"


class LzoError(ValueError):
    pass


def decompress_py(src, out_len=0) -> bytes:
    src = bytes(src)
    out = bytearray()
    ip = 0
    n = len(src)

    def copy(dist, ln):
        pos = len(out) - dist
        if pos < 0:
            raise LzoError("LZO: look-behind overrun")
        if dist >= ln:
            out.extend(out[pos:pos + ln])
        else:
            chunk = bytes(out[pos:])
            out.extend((chunk * (ln // dist + 1))[:ln])

    try:
        t = src[ip]
        state = 0  # 0: top of loop, 1: first literal run, 2: match, 3: match_next
        if t > 17:
            ip += 1
            t -= 17
            if t < 4:
                state = 3
            else:
                out += src[ip:ip + t]
                ip += t
                state = 1
        while True:
            if state == 0:
                t = src[ip]
                ip += 1
                if t >= 16:
                    state = 2
                else:
                    if t == 0:
                        while src[ip] == 0:
                            t += 255
                            ip += 1
                        t += 15 + src[ip]
                        ip += 1
                    out += src[ip:ip + t + 3]
                    ip += t + 3
                    state = 1
            if state == 1:
                t = src[ip]
                ip += 1
                if t >= 16:
                    state = 2
                else:
                    copy(0x801 + (t >> 2) + (src[ip] << 2), 3)
                    ip += 1
                    t = src[ip - 2] & 3
                    state = 3 if t else 0
                    if not t:
                        continue
            while state == 2 or state == 3:
                if state == 2:
                    if t >= 64:
                        copy(1 + ((t >> 2) & 7) + (src[ip] << 3), (t >> 5) + 1)
                        ip += 1
                    elif t >= 32:
                        t &= 31
                        if t == 0:
                            while src[ip] == 0:
                                t += 255
                                ip += 1
                            t += 31 + src[ip]
                            ip += 1
                        copy(1 + ((src[ip] | (src[ip + 1] << 8)) >> 2), t + 2)
                        ip += 2
                    elif t >= 16:
                        dist = (t & 8) << 11
                        t &= 7
                        if t == 0:
                            while src[ip] == 0:
                                t += 255
                                ip += 1
                            t += 7 + src[ip]
                            ip += 1
                        dist += (src[ip] | (src[ip + 1] << 8)) >> 2
                        ip += 2
                        if dist == 0:
                            return bytes(out)  # end of stream
                        copy(dist + 0x4000, t + 2)
                    else:
                        copy(1 + (t >> 2) + (src[ip] << 2), 2)
                        ip += 1
                    t = src[ip - 2] & 3
                    if t == 0:
                        state = 0
                        break
                # match_next
                out += src[ip:ip + t]
                ip += t
                t = src[ip]
                ip += 1
                state = 2
    except IndexError:
        if out_len and len(out) >= out_len:
            return bytes(out[:out_len])
        raise LzoError("LZO: input overrun") from None


def decompress(src, out_len) -> bytes:
    if _native:
        try:
            return _native(src, out_len)
        except Exception:  # noqa: BLE001 - fall through to the reference decoder for a clear error
            pass
    return decompress_py(src, out_len)
