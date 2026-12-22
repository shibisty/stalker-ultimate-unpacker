"""meshoptimizer vertex and index buffer decoding (codec versions 0 and 1) as Source 2 compressed meshes use it.
After gmvjs source2 meshopt.ts (ValveResourceFormat / meshoptimizer, MIT). The byte groups are walked in Python
(tables per header byte); the deltas are undone with numpy."""
import numpy as np

BITS_V0 = (0, 2, 4, 8)
BITS_V1 = (0, 1, 2, 4, 8)


def _tables():
    """bits -> [header byte -> (values, escapes)] (bits 1 read their byte reversed)"""
    out = {}
    for bits in (1, 2, 4):
        per = 8 // bits
        mask = (1 << bits) - 1
        tab = []
        for byte in range(256):
            b = byte
            if bits == 1:
                b = int(f"{byte:08b}"[::-1], 2)
            vals = []
            for _k in range(per):
                vals.append((b >> (8 - bits)) & mask)
                b = (b << bits) & 0xFF
            tab.append((vals, sum(1 for v in vals if v == mask)))
        out[bits] = (tab, mask, 16 // per)
    return out


TABLES = _tables()


def _group(src, p, out, bits):
    """decode one group of 16 bytes at bits -> appended to out; returns the new position"""
    if bits == 0:
        out.extend(b"\0" * 16)
        return p
    if bits == 8:
        out.extend(src[p:p + 16])
        return p + 16
    tab, mask, head = TABLES[bits]
    d = p + head
    for i in range(head):
        vals, esc = tab[src[p + i]]
        if esc:
            for v in vals:
                if v == mask:
                    out.append(src[d])
                    d += 1
                else:
                    out.append(v)
        else:
            out.extend(vals)
    return d


def _bytes(src, p, length, bits, bo):
    groups = length // 16
    head = (groups + 3) // 4
    h = p
    p += head
    out = bytearray()
    for g in range(groups):
        k = (src[h + (g >> 2)] >> ((g & 3) * 2)) & 3
        p = _group(src, p, out, bits[bo + k])
    return p, out


def decode_vertex_buffer(count, size, src):
    src = bytes(src)
    if src[0] & 0xF0 != 0xA0:
        raise ValueError("meshopt: vertex header")
    version = src[0] & 15
    if version > 1:
        raise ValueError(f"meshopt: vertex version {version}")
    tail = size + (0 if version == 0 else size // 4)
    last = bytearray(src[len(src) - tail:len(src) - tail + size])
    channels = src[len(src) - tail + size:len(src) - tail + size + size // 4] if version else None
    block = min((8192 // size) & ~15, 256)
    out = np.zeros((count, size), np.uint8)
    p = 1
    bits = BITS_V0 if version == 0 else BITS_V1
    for v0 in range(0, count, block):
        n = min(block, count - v0)
        na = (n + 15) & ~15
        ctrl_at = p
        p += 0 if version == 0 else size // 4
        for k in range(0, size, 4):
            cb = 0 if version == 0 else src[ctrl_at + k // 4]
            buf = np.zeros((4, n), np.uint8)
            for j in range(4):
                c = (cb >> (j * 2)) & 3
                if c == 3:
                    buf[j] = np.frombuffer(src, np.uint8, n, p)
                    p += n
                elif c == 2:
                    pass
                else:
                    p, dec = _bytes(src, p, na, bits, 0 if version == 0 else c)
                    buf[j] = np.frombuffer(bytes(dec[:n]), np.uint8)
            ch = 0 if version == 0 else channels[k // 4]
            mode = ch & 3
            if mode == 3:
                raise ValueError("meshopt: channel")
            if mode == 0:                                  # bytes: zigzag deltas
                for j in range(4):
                    v = buf[j].astype(np.int64)
                    d = (-(v & 1)) ^ (v >> 1)
                    out[v0:v0 + n, k + j] = ((np.cumsum(d) + last[k + j]) & 0xFF).astype(np.uint8)
            elif mode == 1:                                # u16 zigzag deltas
                for j in (0, 2):
                    v = buf[j].astype(np.int64) | (buf[j + 1].astype(np.int64) << 8)
                    d = (-(v & 1)) ^ (v >> 1)
                    pv = last[k + j] | (last[k + j + 1] << 8)
                    r = (np.cumsum(d) + pv) & 0xFFFF
                    out[v0:v0 + n, k + j] = (r & 0xFF).astype(np.uint8)
                    out[v0:v0 + n, k + j + 1] = (r >> 8).astype(np.uint8)
            else:                                          # u32: rotated XOR deltas
                rot = (32 - (ch >> 4)) & 31
                v = (buf[0].astype(np.uint64) | (buf[1].astype(np.uint64) << np.uint64(8)) |
                     (buf[2].astype(np.uint64) << np.uint64(16)) | (buf[3].astype(np.uint64) << np.uint64(24)))
                if rot:
                    v = ((v << np.uint64(rot)) | (v >> np.uint64(32 - rot))) & np.uint64(0xFFFFFFFF)
                pv = np.uint64(last[k] | (last[k + 1] << 8) | (last[k + 2] << 16) | (last[k + 3] << 24))
                v[0] ^= pv
                r = np.bitwise_xor.accumulate(v)
                for j in range(4):
                    out[v0:v0 + n, k + j] = ((r >> np.uint64(8 * j)) & np.uint64(255)).astype(np.uint8)
            last[k:k + 4] = out[v0 + n - 1, k:k + 4].tobytes()
    return out.reshape(-1).tobytes()


def decode_index_buffer(count, size, src):
    src = bytes(src)
    if src[0] & 0xF0 != 0xE0:
        raise ValueError("meshopt: index header")
    version = src[0] & 15
    fecmax = 13 if version >= 1 else 15
    out = [0] * count
    ea, eb, vf = [0] * 16, [0] * 16, [0] * 16
    eo = vo = nxt = last = w = 0
    dp = 1 + count // 3
    aux = len(src) - 16

    def vbyte():
        nonlocal dp
        lead = src[dp]
        dp += 1
        if lead < 128:
            return lead
        r, s = lead & 127, 7
        for _ in range(4):
            g = src[dp]
            dp += 1
            r |= (g & 127) << s
            s += 7
            if g < 128:
                break
        return r & 0xFFFFFFFF

    def idx(lv):
        v = vbyte()
        return (lv + ((v >> 1) ^ -(v & 1))) & 0xFFFFFFFF
    for t in range(count // 3):
        code = src[1 + t]
        if code < 0xF0:
            fe = code >> 4
            e = (eo - 1 - fe) & 15
            a, b = ea[e], eb[e]
            fec = code & 15
            if fec < fecmax:
                if fec == 0:
                    c = nxt
                    nxt += 1
                    vf[vo] = c
                    vo = (vo + 1) & 15
                else:
                    c = vf[(vo - 1 - fec) & 15]
                    vf[vo] = c
            else:
                c = last = ((last + (fec * 2 - 27)) & 0xFFFFFFFF) if fec != 15 else idx(last)
                vf[vo] = c
                vo = (vo + 1) & 15
            ea[eo], eb[eo] = c, b
            eo = (eo + 1) & 15
            ea[eo], eb[eo] = a, c
            eo = (eo + 1) & 15
        elif code < 0xFE:
            ca = src[aux + (code & 15)]
            feb, fec = ca >> 4, ca & 15
            a = nxt
            nxt += 1
            if feb == 0:
                b = nxt
                nxt += 1
            else:
                b = vf[(vo - feb) & 15]
            if fec == 0:
                c = nxt
                nxt += 1
            else:
                c = vf[(vo - fec) & 15]
            vf[vo] = a
            vo = (vo + 1) & 15
            vf[vo] = b
            vo = (vo + (1 if feb == 0 else 0)) & 15
            vf[vo] = c
            vo = (vo + (1 if fec == 0 else 0)) & 15
            ea[eo], eb[eo] = b, a
            eo = (eo + 1) & 15
            ea[eo], eb[eo] = c, b
            eo = (eo + 1) & 15
            ea[eo], eb[eo] = a, c
            eo = (eo + 1) & 15
        else:
            ca = src[dp]
            dp += 1
            fea = 0 if code == 0xFE else 15
            feb, fec = ca >> 4, ca & 15
            if ca == 0:
                nxt = 0
            if fea == 0:
                a = nxt
                nxt += 1
            else:
                a = 0
            if feb == 0:
                b = nxt
                nxt += 1
            else:
                b = vf[(vo - feb) & 15]
            if fec == 0:
                c = nxt
                nxt += 1
            else:
                c = vf[(vo - fec) & 15]
            if fea == 15:
                last = a = idx(last)
            if feb == 15:
                last = b = idx(last)
            if fec == 15:
                last = c = idx(last)
            vf[vo] = a
            vo = (vo + 1) & 15
            vf[vo] = b
            vo = (vo + (1 if feb in (0, 15) else 0)) & 15
            vf[vo] = c
            vo = (vo + (1 if fec in (0, 15) else 0)) & 15
            ea[eo], eb[eo] = b, a
            eo = (eo + 1) & 15
            ea[eo], eb[eo] = c, b
            eo = (eo + 1) & 15
            ea[eo], eb[eo] = a, c
            eo = (eo + 1) & 15
        out[w], out[w + 1], out[w + 2] = a, b, c
        w += 3
    if dp != aux:
        raise ValueError("meshopt: damaged indices")
    return np.array(out, np.uint32 if size == 4 else np.uint16)
