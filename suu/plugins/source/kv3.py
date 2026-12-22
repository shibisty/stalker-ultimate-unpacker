"""Binary KeyValues3 (Source 2): versions 1-5, LZ4 and Zstandard, binary blobs. After gmvjs source2 kv3.ts
(ValveResourceFormat BinaryKV3.cs). Objects are dicts, packed numeric arrays numpy arrays, blobs bytes."""
import struct

import numpy as np

from .s2codec import lz4_block, zstd

(NULL, BOOLEAN, INT64, UINT64, DOUBLE, STRING, BLOB, ARRAY, OBJECT, ARRAY_TYPED, INT32, UINT32, TRUE, FALSE,
 INT64_ZERO, INT64_ONE, DOUBLE_ZERO, DOUBLE_ONE, FLOAT, INT16, UINT16, INT8, UINT8, ARRAY_BYTE_LENGTH, ARRAY_AUX,
 UINT32_ZERO, UINT32_ONE) = range(1, 28)


class KV3Error(ValueError):
    pass


class _Lane:
    __slots__ = ("b", "start", "end", "p")

    def __init__(self, b=b"", start=0, end=0):
        self.b, self.start, self.end, self.p = b, start, end, 0

    def get(self, w):
        o = self.start + self.p
        self.p += w
        if o + w > self.end:
            raise KV3Error("KV3: out of data")
        return o


def _lanes():
    return {1: _Lane(), 2: _Lane(), 4: _Lane(), 8: _Lane()}


def _align(o, a):
    return (o + a - 1) & ~(a - 1)


def _decomp(method, src, size):
    if method == 0:
        return bytes(src[:size])
    if method == 1:
        out = lz4_block(src, size)
        if len(out) != size:
            raise KV3Error("KV3: LZ4 size")
        return out
    if method == 2:
        out = zstd(src, size)
        if len(out) < size:
            raise KV3Error("KV3: ZSTD size")
        return out
    raise KV3Error(f"KV3: compression {method}")


def is_kv3(u, o=0):
    if o + 4 > len(u):
        return False
    m = struct.unpack_from("<I", u, o)[0]
    return m == 0x03564B56 or ((m & 0xFFFFFF00) == 0x4B563300 and 1 <= (m & 0xFF) <= 5)


PACK = {INT16: ("<i2", 2), UINT16: ("<u2", 2), INT32: ("<i4", 4), UINT32: ("<u4", 4), FLOAT: ("<f4", 4),
        INT64: ("<i8", 8), UINT64: ("<u8", 8), DOUBLE: ("<f8", 8), INT8: ("i1", 1), UINT8: ("u1", 1)}


def read(u, o=0, end=None):
    u = memoryview(u) if not isinstance(u, (bytes, bytearray)) else u
    end = len(u) if end is None else end
    magic = struct.unpack_from("<I", u, o)[0]
    if magic == 0x03564B56:
        raise KV3Error("KV3: old VKV3")
    version = magic & 0xFF
    if (magic & 0xFFFFFF00) != 0x4B563300 or not 1 <= version <= 5:
        raise KV3Error("KV3: signature")
    p = o + 20

    def r32():
        nonlocal p
        v = struct.unpack_from("<i", u, p)[0]
        p += 4
        return v

    def r16():
        nonlocal p
        v = struct.unpack_from("<H", u, p)[0]
        p += 2
        return v
    method = r32()
    c1 = c2 = c4 = c8 = count_types = size_total = comp_total = blocks = blob_bytes = 0
    un1 = cm1 = un2 = cm2 = b2c1 = b2c2 = b2c4 = b2c8 = obj_count2 = 0
    if version == 1:
        c1, c4, c8, size_total = r32(), r32(), r32(), r32()
        comp_total = end - p
    else:
        r16()
        r16()
        c1, c4, c8, count_types = r32(), r32(), r32(), r32()
        r16()
        r16()
        size_total, comp_total, blocks, blob_bytes = r32(), r32(), r32(), r32()
    if version >= 4:
        c2 = r32()
        r32()
    if version >= 5:
        un1, cm1, un2, cm2 = r32(), r32(), r32(), r32()
        b2c1, b2c2, b2c4, b2c8 = r32(), r32(), r32(), r32()
        r32()
        obj_count2 = r32()
        r32()
        r32()
    else:
        un1, cm1 = size_total, comp_total
    together = version < 5 and method == 2
    len1 = un1 if method == 0 else cm1
    buf1 = _decomp(method, bytes(u[p:p + len1]), un1 + blob_bytes if together else un1)
    p += len1
    off = 0
    lanes1 = _lanes()
    if c1 > 0:
        lanes1[1] = _Lane(buf1, off, off + c1)
        off += c1
    if c2 > 0:
        off = _align(off, 2)
        lanes1[2] = _Lane(buf1, off, off + c2 * 2)
        off += c2 * 2
    if c4 > 0:
        off = _align(off, 4)
        lanes1[4] = _Lane(buf1, off, off + c4 * 4)
        off += c4 * 4
    if c8 > 0:
        off = _align(off, 8)
        lanes1[8] = _Lane(buf1, off, off + c8 * 8)
        off += c8 * 8
    elif version < 5:
        off = _align(off, 8)
    n_strings = struct.unpack_from("<i", buf1, lanes1[4].get(4))[0]
    strings = []

    def read_strings(q):
        for _ in range(n_strings):
            e = buf1.index(b"\0", q)
            strings.append(buf1[q:e].decode("utf-8", "replace"))
            q = e + 1
        return q
    obj_lens = None
    blob_sizes = None
    if version >= 5:
        l1 = lanes1[1]
        s_end = read_strings(l1.start + l1.p)
        l1.p = s_end - l1.start
        len2 = un2 if method == 0 else cm2
        buf2 = _decomp(method, bytes(u[p:p + len2]), un2)
        p += len2
        o2 = obj_count2 * 4
        obj_lens = [buf2, 0]
        main = _lanes()
        if b2c1 > 0:
            main[1] = _Lane(buf2, o2, o2 + b2c1)
            o2 += b2c1
        if b2c2 > 0:
            o2 = _align(o2, 2)
            main[2] = _Lane(buf2, o2, o2 + b2c2 * 2)
            o2 += b2c2 * 2
        if b2c4 > 0:
            o2 = _align(o2, 4)
            main[4] = _Lane(buf2, o2, o2 + b2c4 * 4)
            o2 += b2c4 * 4
        if b2c8 > 0:
            o2 = _align(o2, 8)
            main[8] = _Lane(buf2, o2, o2 + b2c8 * 8)
            o2 += b2c8 * 8
        types = buf2[o2:o2 + count_types]
        o2 += count_types
        if blocks:
            blob_sizes = [buf2, o2]
    else:
        main = lanes1
        s_start = off
        off = read_strings(off)
        tlen = size_total - off - 4 if version == 1 else count_types - off + s_start
        types = buf1[off:off + tlen]
        off += tlen
        if blocks:
            blob_sizes = [buf1, off]
    aux = lanes1
    blobs = []
    if blocks and blob_sizes:
        bb, bp = blob_sizes
        lens = list(struct.unpack_from(f"<{blocks}i", bb, bp))
        bp += blocks * 4 + 4
        allb = bytearray(blob_bytes)
        if method == 0:
            allb[:] = u[p:p + blob_bytes]
            p += blob_bytes
        elif method == 1:
            dp, bi, inb = 0, 0, 0
            while bi < len(lens):
                if inb >= lens[bi]:
                    bi += 1
                    inb = 0
                    continue
                cl = struct.unpack_from("<H", bb, bp)[0]
                bp += 2
                before = dp
                dp = lz4_block(bytes(u[p:p + cl]), 0, allb, dp)
                p += cl
                inb += dp - before
        elif method == 2:
            if version >= 5:
                n = comp_total - cm1 - cm2
                allb[:] = zstd(bytes(u[p:p + n]))[:blob_bytes]
                p += n
            else:
                allb[:] = buf1[un1:un1 + blob_bytes]
        q = 0
        for n in lens:
            blobs.append(bytes(allb[q:q + n]))
            q += n
    st = {"tp": 0, "blob": 0, "obj": 0}

    def read_type():
        b = types[st["tp"]]
        st["tp"] += 1
        flag = 0
        if version >= 3:
            if b & 0x80:
                flag = types[st["tp"]]
                st["tp"] += 1
            if b & 0x40:
                st["tp"] += 1
            b &= 0x3F
        else:
            if b & 0x80:
                flag = types[st["tp"]]
                st["tp"] += 1
            b &= 0x7F
        return b, flag

    def s_(i):
        return strings[i] if 0 <= i < len(strings) else ""

    def i32(L):
        return struct.unpack_from("<i", L[4].b, L[4].get(4))[0]

    def packed(t, L, n):
        if t == BOOLEAN:
            o_ = L[1].get(n)
            return [x != 0 for x in L[1].b[o_:o_ + n]]
        if t in PACK:
            dt, w = PACK[t]
            lane = L[w]
            o_ = lane.get(w * n)
            return np.frombuffer(lane.b, dt, n, o_).copy()
        return None

    def value(t, L):
        if t == NULL:
            return None
        if t == TRUE:
            return True
        if t == FALSE:
            return False
        if t in (INT64_ZERO, DOUBLE_ZERO, UINT32_ZERO):
            return 0
        if t in (INT64_ONE, DOUBLE_ONE, UINT32_ONE):
            return 1
        if t == BOOLEAN:
            return L[1].b[L[1].get(1)] != 0
        if t in PACK:
            dt, w = PACK[t]
            return np.frombuffer(L[w].b, dt, 1, L[w].get(w))[0].item()
        if t == STRING:
            return s_(i32(main))
        if t == BLOB:
            if version < 2:
                n = i32(main)
                o_ = main[1].get(n)
                return bytes(main[1].b[o_:o_ + n])
            b = blobs[st["blob"]] if st["blob"] < len(blobs) else b""
            st["blob"] += 1
            return b
        if t == ARRAY:
            n = i32(main)
            out = []
            for _ in range(n):
                sub, _f = read_type()
                out.append(value(sub, main))
            return out
        if t in (ARRAY_TYPED, ARRAY_BYTE_LENGTH, ARRAY_AUX):
            n = i32(main) if t == ARRAY_TYPED else main[1].b[main[1].get(1)]
            sub, _f = read_type()
            lane = aux if t == ARRAY_AUX else main
            pk = packed(sub, lane, n)
            if pk is not None:
                return pk
            return [value(sub, lane) for _ in range(n)]
        if t == OBJECT:
            if version >= 5:
                n = struct.unpack_from("<i", obj_lens[0], obj_lens[1])[0]
                obj_lens[1] += 4
            else:
                n = i32(main)
            obj = {}
            for _ in range(n):
                sub, _f = read_type()
                key = s_(i32(main))
                obj[key] = value(sub, main)
            return obj
        raise KV3Error(f"KV3: type {t}")
    rt, _f = read_type()
    return value(rt, main)
