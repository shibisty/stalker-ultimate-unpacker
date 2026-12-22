"""Oodle Kraken decompression in pure Python: the twin of native_rs/src/kraken.rs for machines without the Rust
module (both after gmvjs @gmvjs/codecs/oodle.ts). Slow - about a second per 256 KB block.
Layers: stream of 256 KB blocks -> quanta -> 128 KB chunks (one entropy-coded byte stream, or LZ data) -> byte
streams (raw, tANS, Huffman 3/6 streams, RLE, split). Mermaid, Selkie and Leviathan are not supported."""


class Bad(Exception):
    pass


class OodleError(ValueError):
    pass


def _bad():
    raise Bad()


def _be24(u, p):
    return (u[p] << 16) | (u[p + 1] << 8) | u[p + 2]


def _le16(u, p):
    return u[p] | (u[p + 1] << 8)


def _zz(v):
    return -((v + 1) >> 1) if v & 1 else v >> 1


def _clz32(x):
    return 32 - x.bit_length() if x else 32


def _log2(x):
    return x.bit_length() - 1


class _Bits:
    """MSB-first bits over buf[lo, hi): forwards from lo or backwards from hi; bytes outside read as zero"""
    __slots__ = ("buf", "lo", "hi", "back", "w", "n", "p")

    def __init__(self, buf, lo, hi, back=False):
        self.buf, self.lo, self.hi, self.back = buf, lo, hi, back
        self.w, self.n = 0, 0
        self.p = hi if back else lo

    def _fill(self):
        buf = self.buf
        while self.n <= 24:
            if self.back:
                self.p -= 1
                b = buf[self.p] if self.p >= self.lo else 0
            else:
                b = buf[self.p] if self.p < self.hi else 0
                self.p += 1
            self.w |= b << (24 - self.n)
            self.n += 8

    def peek(self):
        if self.n < 25:
            self._fill()
        return self.w

    def peek_bits(self, k):
        return self.peek() >> (32 - k) if k else 0

    def skip(self, k):
        if self.n < k:
            self._fill()
        self.w = 0 if k >= 32 else (self.w << k) & 0xFFFFFFFF
        self.n -= k

    def take(self, k):
        if not k:
            return 0
        v = self.peek() >> (32 - k)
        self.skip(k)
        return v

    def take_long(self, k):
        return self.take(k) if k <= 24 else (self.take(24) << (k - 24)) + self.take(k - 24)

    def bit(self):
        return self.take(1)

    def pos(self):
        return self.p + (self.n >> 3) if self.back else self.p - (self.n >> 3)

    def with_one(self, k):
        return (1 << k) + self.take(k)


MAX_CODE = 11
_REV11 = []
for _i in range(2048):
    _r = 0
    for _k in range(11):
        if _i & (1 << _k):
            _r |= 1 << (10 - _k)
    _REV11.append(_r)


def _range_entries(b, n):
    if n == 256:
        return 0
    x = 2 * min(257 - n, n)
    y = _log2(x - 1) + 1
    v = b.peek_bits(y)
    z = (1 << y) - x
    if v >> 1 >= z:
        b.skip(y)
        return v - z
    b.skip(y - 1)
    return v >> 1


def _unary(b, count, end):
    out = []
    for _ in range(count):
        z = 0
        while not b.bit():
            z += 1
            if z > 4096 or b.pos() > end:
                _bad()
        out.append(z)
    return out


def _symbol_runs(b, n, entries, vals, at):
    sym, i, used, runs = 0, at, 0, []
    if entries & 1:
        v = vals[i]
        i += 1
        if v >= 8:
            _bad()
        sym = b.with_one(v + 1) - 1
    for _ in range(entries >> 1):
        a, c = vals[i], vals[i + 1]
        if a >= 9 or c >= 8:
            _bad()
        num = b.with_one(a)
        gap = b.with_one(c + 1) - 1
        runs.append((sym, num))
        used += num
        sym += num + gap
        i += 2
    if sym >= 256 or used >= n or sym + n - used > 256:
        _bad()
    runs.append((sym, n - used))
    out = []
    for s, k in runs:
        out.extend(range(s, s + k))
    return out


def _lengths_rice(b, end, by):
    forced = b.take(2)
    n = b.take(8) + 1
    entries = _range_entries(b, n)
    vals = _unary(b, n + entries, end)
    for i in range(n):
        vals[i] = (vals[i] << forced) + b.take(forced)
    lens, avg = [], 0x1E
    for i in range(n):
        v = _zz(vals[i])
        ln = v + (avg >> 2) + 1
        if ln < 1 or ln > MAX_CODE:
            _bad()
        lens.append(ln)
        avg += v
    syms = _symbol_runs(b, n, entries, vals, n)
    for i, s in enumerate(syms):
        by[lens[i]].append(s)
    return n


def _lengths_gamma(b, by):
    if b.bit():
        forced = b.take(2)
        min_window = 1 << (31 - (20 >> forced))
        sym = count = 0
        avg4 = 32
        first = b.bit() == 1

        def gamma():
            w = b.peek()
            if not w & 0xFF000000:
                _bad()
            return b.take(2 * (_clz32(w) + 1)) - 1
        while True:
            if not first:
                sym += gamma()
                if sym >= 256:
                    break
            first = False
            run = gamma()
            if sym + run > 256:
                _bad()
            count += run
            for _ in range(run):
                w = b.peek()
                if w < min_window:
                    _bad()
                z = _clz32(w)
                v = b.take(z + forced + 1) + ((z - 1) << forced)
                ln = _zz(v) + ((avg4 + 2) >> 2)
                if ln < 1 or ln > MAX_CODE:
                    _bad()
                avg4 = ln + ((3 * avg4 + 2) >> 2)
                by[ln].append(sym)
                sym += 1
            if sym == 256:
                break
        if sym != 256 or count < 2:
            _bad()
        return count
    n = b.take(8)
    if not n:
        _bad()
    if n == 1:
        by[1].append(b.take(8))
        return 1
    lb = b.take(3)
    if lb > 4:
        _bad()
    for _ in range(n):
        s = b.take(8)
        ln = b.take(lb) + 1
        if ln > MAX_CODE:
            _bad()
        by[ln].append(s)
    return n


def _canonical(by):
    sym, ln = bytearray(2048), bytearray(2048)
    code = 0
    for l_ in range(1, MAX_CODE + 1):
        span = 1 << (MAX_CODE - l_)
        for s in by[l_]:
            if code + span > 2048:
                _bad()
            for k in range(span):
                i = _REV11[code + k]
                sym[i] = s
                ln[i] = l_
            code += span
    if code != 2048:
        _bad()
    return sym, ln


class _Lsb:
    __slots__ = ("start", "step", "bits")

    def __init__(self, start, step):
        self.start, self.step, self.bits = start, step, 0

    def ptr(self):
        return self.start + self.step * ((self.bits + 7) >> 3)

    def take(self, buf, lim, sym, ln):
        k = self.bits >> 3
        v = 0
        for j in range(3):
            i = self.start + k + j if self.step == 1 else self.start - 1 - k - j
            ok = (i < lim) if self.step == 1 else (i >= lim)
            if ok and 0 <= i < len(buf):
                v |= buf[i] << (8 * j)
        i = (v >> (self.bits & 7)) & 0x7FF
        self.bits += ln[i]
        return sym[i]


def _huffman3(buf, a, m, e, out, o, o_end, t):
    if a > m or m > e:
        _bad()
    sym, ln = t
    A, B, C = _Lsb(a, 1), _Lsb(m, 1), _Lsb(e, -1)
    while o < o_end:
        out[o] = A.take(buf, m, sym, ln)
        o += 1
        if o < o_end:
            out[o] = C.take(buf, B.ptr(), sym, ln)
            o += 1
        if o < o_end:
            out[o] = B.take(buf, C.ptr(), sym, ln)
            o += 1
        if A.ptr() > m or B.ptr() > C.ptr():
            _bad()
    if A.ptr() != m or B.ptr() != C.ptr():
        _bad()


def _huffman(buf, src, end, out, size, kind):
    b = _Bits(buf, src, end)
    by = [[] for _ in range(MAX_CODE + 1)]
    if not b.bit():
        n = _lengths_gamma(b, by)
    elif not b.bit():
        n = _lengths_rice(b, end, by)
    else:
        _bad()
    p = b.pos()
    if p > end:
        _bad()
    if n == 1:
        s = next(lst[0] for lst in by if lst)
        out[0:size] = bytes([s]) * size
        return
    t = _canonical(by)
    if kind == 1:
        if p + 3 > end:
            _bad()
        first = _le16(buf, p)
        p += 2
        _huffman3(buf, p, p + first, end, out, 0, size, t)
        return
    if p + 6 > end:
        _bad()
    half = (size + 1) >> 1
    second = buf[p] | (buf[p + 1] << 8) | (buf[p + 2] << 16)
    p += 3
    if second > end - p:
        _bad()
    m = p + second
    left = _le16(buf, p)
    p += 2
    if m - p < left + 2 or end - m < 3:
        _bad()
    right = _le16(buf, m)
    if end - (m + 2) < right + 2:
        _bad()
    _huffman3(buf, p, p + left, m, out, 0, half, t)
    _huffman3(buf, m + 2, m + 2 + right, end, out, half, size, t)


def _tans_weights(b, end, L):
    total = 1 << L
    out = []
    if b.bit():
        q = b.take(3)
        n = b.take(8) + 1
        if n < 2:
            _bad()
        entries = _range_entries(b, n)
        vals = _unary(b, n + entries, end)
        syms = _symbol_runs(b, n, entries, vals, n)
        avg = 6
        s_ = 0
        for i, s in enumerate(syms):
            extra = q + vals[i]
            if extra > 15:
                _bad()
            v = b.with_one(extra) - (1 << q)
            a4 = avg >> 2
            lim = 2 * a4
            if v <= lim:
                v = a4 + _zz(v)
            if lim > v:
                lim = v
            v += 1
            avg += lim - a4
            out.append((s, v))
            s_ += v
        if s_ != total:
            _bad()
        return out
    count = b.take(3) + 1
    db = b.take(_log2(L) + 1)
    if not db or db > L:
        _bad()
    seen = set()
    weight = s_ = 0
    while count:
        count -= 1
        s = b.take(8)
        if s in seen:
            _bad()
        weight += b.take(db)
        if not weight:
            _bad()
        seen.add(s)
        out.append((s, weight))
        s_ += weight
    last = b.take(8)
    if last in seen or total - s_ < weight or total - s_ <= 1:
        _bad()
    out.append((last, total - s_))
    out.sort()
    return out


def _tans_table(weights, L):
    size = 1 << L
    sym, bits, base = [0] * size, [0] * size, [0] * size
    ones = [s for s, w in weights if w == 1]
    left = size - len(ones)
    for i, s in enumerate(ones):
        sym[left + i], bits[left + i], base[left + i] = s, L, 0
    q = left >> 2
    ptr = [0, 0, 0, 0]
    for j in range(1, 4):
        ptr[j] = ptr[j - 1] + q + (1 if (left & 3) > j - 1 else 0)
    s_ = 0
    for s, w in weights:
        if w <= 1:
            continue
        k = w
        for j in range(4):
            c = (w + ((s_ - j - 1) & 3)) >> 2
            while c > 0:
                slot = ptr[j]
                ptr[j] += 1
                nb = L - _log2(k)
                sym[slot], bits[slot], base[slot] = s, nb, (k << nb) & (size - 1)
                c -= 1
                k += 1
        s_ += w
    return sym, bits, base


class _LsbBits:
    __slots__ = ("start", "step", "bits")

    def __init__(self, start, step):
        self.start, self.step, self.bits = start, step, 0

    def take(self, buf, k):
        v = got = 0
        while got < k:
            bi, off = self.bits >> 3, self.bits & 7
            n = min(8 - off, k - got)
            i = self.start + bi if self.step == 1 else self.start - 1 - bi
            byte = buf[i] if 0 <= i < len(buf) else 0
            v |= ((byte >> off) & ((1 << n) - 1)) << got
            got += n
            self.bits += n
        return v

    def ptr(self):
        return self.start + self.step * ((self.bits + 7) >> 3)


def _tans(buf, src, end, out, size):
    if end - src < 8 or size < 5:
        _bad()
    b = _Bits(buf, src, end)
    if b.bit():
        _bad()
    L = b.take(2) + 8
    sym, bits, base = _tans_table(_tans_weights(b, end, L), L)
    start = b.pos()
    if start >= end:
        _bad()
    F, Bk = _LsbBits(start, 1), _LsbBits(end, -1)
    st = [F.take(buf, L), Bk.take(buf, L), F.take(buf, L), Bk.take(buf, L), F.take(buf, L)]
    last = size - 5
    o = 0
    done = False
    while not done:
        for rd in (F, Bk):
            for i in range(5):
                if o >= last:
                    done = True
                    break
                s = st[i]
                out[o] = sym[s]
                o += 1
                st[i] = rd.take(buf, bits[s]) + base[s]
            if done:
                break
    if F.ptr() != Bk.ptr():
        _bad()
    for i in range(5):
        if st[i] > 255:
            _bad()
        out[last + i] = st[i]


def _rle(buf, src, end, out, size):
    if end - src <= 1:
        if end - src != 1:
            _bad()
        out[0:size] = bytes([buf[src]]) * size
        return
    if buf[src]:
        data, used = _byte_stream(buf, src, end, 0x7FFFFFFF)
        cmd = bytes(data) + bytes(buf[src + used:end])
        lp, cp = 0, len(cmd)
    else:
        cmd = bytes(buf[src:end])
        lp, cp = 1, len(cmd)
    o = 0
    fill = 0

    def emit(copy, run):
        nonlocal lp, o
        if size - o < copy + run or cp - lp < copy:
            _bad()
        out[o:o + copy] = cmd[lp:lp + copy]
        lp += copy
        o += copy
        out[o:o + run] = bytes([fill]) * run
        o += run
    while lp < cp:
        c = cmd[cp - 1]
        if c == 0 or c >= 0x30:
            cp -= 1
            emit((~c) & 15, c >> 4)
        elif c >= 0x10:
            v = _le16(cmd, cp - 2) - 4096
            cp -= 2
            emit(v & 0x3F, v >> 6)
        elif c == 1:
            fill = cmd[lp]
            lp += 1
            cp -= 1
        elif c >= 9:
            v = (_le16(cmd, cp - 2) - 0x8FF) * 128
            cp -= 2
            emit(0, v)
        else:
            v = (_le16(cmd, cp - 2) - 511) * 64
            cp -= 2
            emit(v, 0)
    if lp != cp or o != size:
        _bad()


def _multi_array(buf, src, end, capacity, outputs):
    org = src
    if end - src < 4:
        _bad()
    head = buf[src]
    src += 1
    if not head & 0x80:
        _bad()
    pools = head & 0x3F
    if not pools:
        arrays, total = [], 0
        for _ in range(outputs):
            d, u = _byte_stream(buf, src, end, capacity - total)
            arrays.append(d)
            total += len(d)
            src += u
        return arrays, src - org
    pool, taken, total = [], [], 0
    for _ in range(pools):
        d, u = _byte_stream(buf, src, end, 0x7FFFFFFF)
        pool.append(d)
        taken.append(0)
        total += len(d)
        src += u
    if end - src < 3:
        _bad()
    flags = _le16(buf, src)
    src += 2
    num_idx = _header(buf, src, end, total)[2]
    if num_idx - outputs < 1:
        _bad()
    packed = bool(flags & 0x8000)
    if packed:
        d, u = _byte_stream(buf, src, end, num_idx)
        if len(d) != num_idx:
            _bad()
        src += u
        idx = [x & 15 for x in d]
        bits_of = [x >> 4 for x in d]
        num_lens = num_idx
    else:
        num_lens = num_idx - outputs
        d1, u1 = _byte_stream(buf, src, end, num_idx)
        if len(d1) != num_idx:
            _bad()
        src += u1
        d2, u2 = _byte_stream(buf, src, end, num_lens)
        if len(d2) != num_lens:
            _bad()
        src += u2
        idx, bits_of = list(d1), list(d2)
        if any(x > 16 for x in bits_of):
            _bad()
    extra = flags & 0x3FFF
    if end - src < extra:
        _bad()
    stop = src + extra
    fw, bw = _Bits(buf, src, stop), _Bits(buf, src, stop, True)
    lens = [(bw if i & 1 else fw).with_one(bits_of[i]) for i in range(num_lens)]
    if idx[num_idx - 1]:
        _bad()
    ii = li = produced = 0
    arrays = []
    for _ in range(outputs):
        arr = bytearray()
        while True:
            if ii >= num_idx:
                _bad()
            frm = idx[ii]
            ii += 1
            if not frm:
                break
            if frm > pools or li >= num_lens:
                _bad()
            n = lens[li]
            li += 1
            p, at = pool[frm - 1], taken[frm - 1]
            if n > len(p) - at or n > capacity - produced:
                _bad()
            arr += p[at:at + n]
            taken[frm - 1] = at + n
            produced += n
        if packed:
            li += 1
        arrays.append(bytes(arr))
    if ii != num_idx or li != num_lens or any(t != len(p) for p, t in zip(pool, taken)):
        _bad()
    return arrays, stop - org


def _split(buf, src, end, out, size):
    if end - src < 6:
        _bad()
    n = buf[src] & 0x7F
    if n < 2:
        _bad()
    if buf[src] & 0x80:
        arrays, used = _multi_array(buf, src, end, size, 1)
        if len(arrays[0]) != size or used != end - src:
            _bad()
        out[0:size] = arrays[0]
        return
    p, o = src + 1, 0
    for _ in range(n):
        d, u = _byte_stream(buf, p, end, size - o)
        out[o:o + len(d)] = d
        o += len(d)
        p += u
    if o != size or p != end:
        _bad()


def _header(buf, src, end, capacity):
    """-> (kind, raw, size, packed, head)"""
    if end - src < 2:
        _bad()
    b0 = buf[src]
    kind = (b0 >> 4) & 7
    if kind == 0:
        if b0 >= 0x80:
            size, head = ((buf[src] << 8) | buf[src + 1]) & 0xFFF, 2
        else:
            if end - src < 3:
                _bad()
            size = _be24(buf, src)
            if size & ~0x3FFFF:
                _bad()
            head = 3
        if size > capacity or end - src - head < size:
            _bad()
        return kind, True, size, size, head
    if kind > 5:
        _bad()
    if b0 >= 0x80:
        if end - src < 3:
            _bad()
        v = _be24(buf, src)
        packed = v & 0x3FF
        size, head = packed + ((v >> 10) & 0x3FF) + 1, 3
    else:
        if end - src < 5:
            _bad()
        v = (buf[src + 1] << 24) | (buf[src + 2] << 16) | (buf[src + 3] << 8) | buf[src + 4]
        packed = v & 0x3FFFF
        size = (((v >> 18) | (b0 << 14)) & 0x3FFFF) + 1
        head = 5
        if packed >= size:
            _bad()
    if end - src - head < packed or size > capacity:
        _bad()
    return kind, False, size, packed, head


def _byte_stream(buf, src, end, capacity):
    kind, raw, size, packed, head = _header(buf, src, end, capacity)
    p, used = src + head, head + packed
    if raw:
        return bytes(buf[p:p + size]), used
    out = bytearray(size)
    e = p + packed
    if kind == 1:
        _tans(buf, p, e, out, size)
    elif kind == 2:
        _huffman(buf, p, e, out, size, 1)
    elif kind == 4:
        _huffman(buf, p, e, out, size, 2)
    elif kind == 3:
        _rle(buf, p, e, out, size)
    elif kind == 5:
        _split(buf, p, e, out, size)
    return bytes(out), used


def _distance(b, v):
    if v < 0xF0:
        return b.with_one((v >> 4) + 4) * 16 + (v & 15) - 248
    hi = b.with_one(v - 0xF0 + 4)
    return 8322816 + hi * 4096 + b.take(12)


def _long_length(b):
    w = b.peek()
    if not w:
        _bad()
    z = _clz32(w)
    if z > 12:
        _bad()
    b.skip(z)
    return b.take(z + 7) - 64


def _lz_parts(buf, src, end, dst, d, size, at_start):
    if end - src < 13:
        _bad()
    if at_start:
        dst[d:d + 8] = buf[src:src + 8]
        src += 8
    if buf[src] & 0x80:
        _bad()
    lit, u = _byte_stream(buf, src, end, size)
    src += u
    cmd, u = _byte_stream(buf, src, end, size)
    src += u
    if end - src < 3:
        _bad()
    scale, extra = 0, None
    if buf[src] & 0x80:
        scale = buf[src] - 127
        src += 1
    po, u = _byte_stream(buf, src, end, len(cmd))
    src += u
    if scale > 1:
        extra, u = _byte_stream(buf, src, end, len(po))
        if len(extra) != len(po):
            _bad()
        src += u
    pl, u = _byte_stream(buf, src, end, size >> 2)
    src += u
    fw, bw = _Bits(buf, src, end), _Bits(buf, src, end, True)
    w = bw.peek()
    if w < 0x2000:
        _bad()
    z = _clz32(w)
    bw.skip(z)
    n_long = bw.take(z + 1) - 1
    if n_long > 512:
        _bad()
    offs = []
    for i, v in enumerate(po):
        b = bw if i & 1 else fw
        if not scale:
            offs.append(-_distance(b, v))
        else:
            e = v >> 3
            if e > 26:
                _bad()
            o = 8 - (((8 + (v & 7)) << e) + b.take_long(e))
            offs.append(o if scale == 1 else scale * o - extra[i])
    longs = [_long_length(bw if i & 1 else fw) for i in range(n_long)]
    if fw.pos() != bw.pos():
        _bad()
    u_ = 0
    lens = []
    for v in pl:
        if v == 255:
            if u_ >= n_long:
                _bad()
            v = longs[u_] + 255
            u_ += 1
        lens.append(v + 3)
    if u_ != n_long:
        _bad()
    return lit, cmd, offs, lens


def _lz_runs(mode, dst, start, end, parts):
    lit, cmd, offs, lens = parts
    r0 = r1 = r2 = 8
    d, lp, li, oi, last = start, 0, 0, 0, 8

    def literals(n):
        nonlocal d, lp
        if lp + n > len(lit) or d + n > end:
            _bad()
        if mode == 0:
            for i in range(n):
                dst[d + i] = (lit[lp + i] + dst[d + i - last]) & 255
        else:
            dst[d:d + n] = lit[lp:lp + n]
        d += n
        lp += n
    for c in cmd:
        lt, ln, which = c & 3, (c >> 2) & 15, c >> 6
        if lt == 3:
            if li >= len(lens):
                _bad()
            lt = lens[li]
            li += 1
        literals(lt)
        if which == 3:
            if oi >= len(offs):
                _bad()
            dist = -offs[oi]
            oi += 1
            r0, r1, r2 = dist, r0, r1
        elif which == 0:
            dist = r0
        elif which == 1:
            dist = r1
            r0, r1 = r1, r0
        else:
            dist = r2
            r0, r1, r2 = r2, r0, r1
        last = dist
        if dist <= 0 or dist > d:
            _bad()
        if ln == 15:
            if li >= len(lens):
                _bad()
            ln = 14 + lens[li]
            li += 1
        else:
            ln += 2
        if ln > end - d:
            _bad()
        if dist >= ln:
            dst[d:d + ln] = dst[d - dist:d - dist + ln]
        elif dist >= 8:
            for i in range(ln):
                dst[d + i] = dst[d + i - dist]
        else:
            i = 0
            while i < ln:
                g = bytes(dst[d - dist + i:d - dist + i + 8])
                k = min(8, ln - i)
                dst[d + i:d + i + k] = g[:k]
                i += 8
        d += ln
    if oi != len(offs) or li != len(lens):
        _bad()
    if end - d != len(lit) - lp:
        _bad()
    literals(end - d)


def _quantum(dst, d, d_end, buf, src, end):
    org = src
    while d < d_end:
        count = min(d_end - d, 0x20000)
        if end - src < 4:
            _bad()
        h = _be24(buf, src)
        if not h & 0x800000:
            s, used = _byte_stream(buf, src, end, count)
            if len(s) != count:
                _bad()
            dst[d:d + count] = s
        else:
            src += 3
            used = h & 0x7FFFF
            mode = (h >> 19) & 15
            if end - src < used:
                _bad()
            if used < count:
                if mode > 1:
                    _bad()
                at_start = d == 0
                parts = _lz_parts(buf, src, src + used, dst, d, count, at_start)
                _lz_runs(mode, dst, d + (8 if at_start else 0), d + count, parts)
            elif used > count or mode != 0:
                _bad()
            else:
                dst[d:d + count] = buf[src:src + count]
        src += used
        d += count
    return src - org


CODECS = {6: "Kraken", 8: "Mermaid", 10: "Mermaid", 11: "Selkie", 12: "Leviathan", 5: "LZNA", 9: "Hydra"}


def decompress(src, size):
    """an Oodle (Kraken) stream of known output size -> bytes"""
    src = bytes(src)
    dst = bytearray(size)
    s = o = 0
    codec, stored, crc = 0, False, False
    while o < size:
        if o & 0x3FFFF == 0:
            if len(src) - s < 2:
                raise OodleError("Oodle: данные обрываются")
            b0, b1 = src[s], src[s + 1]
            if b0 & 0xF != 0xC or (b0 >> 4) & 3:
                raise OodleError("Oodle: неверный заголовок блока")
            stored = (b0 >> 6) & 1 == 1
            codec = b1 & 0x7F
            crc = b1 >> 7 == 1
            s += 2
        n = min(0x40000, size - o)
        if stored:
            dst[o:o + n] = src[s:s + n]
            s += n
            o += n
            continue
        if codec != 6:
            raise OodleError(f"Oodle: {CODECS.get(codec, f'кодек {codec}')} пока не поддерживается")
        h = _be24(src, s)
        q = h & 0x3FFFF
        if q == 0x3FFFF:
            if h >> 18 != 1:
                raise OodleError("Oodle: неверный заголовок кванта")
            dst[o:o + n] = bytes([src[s + 3]]) * n
            s += 4
            o += n
            continue
        packed = q + 1
        s += 6 if crc else 3
        if len(src) - s < packed:
            raise OodleError("Oodle: данные обрываются")
        if packed > n:
            raise OodleError("Oodle: неверный размер кванта")
        if packed == n:
            dst[o:o + n] = src[s:s + n]
        else:
            try:
                if _quantum(dst, o, o + n, src, s, s + packed) != packed:
                    _bad()
            except (Bad, IndexError):
                raise Bad() from None
        s += packed
        o += n
    return bytes(dst)
