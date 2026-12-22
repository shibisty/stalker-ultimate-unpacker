//! Oodle Kraken decompression (Unreal Engine 4.27 / 5 IoStore containers and .pak files: S.T.A.L.K.E.R. 2 and
//! others). A port of gmvjs `@gmvjs/codecs/oodle.ts` (its own code, checked there against the ooz test set and
//! against BLAKE3 hashes of S.T.A.L.K.E.R. 2 chunks); the Python twin is suu/plugins/unreal5/kraken.py.
//!
//! Layers, outside in: stream of 256 KB blocks (2-byte header) -> quanta (3-byte header) -> 128 KB chunks (one
//! entropy-coded byte stream, or LZ data: literals, commands, offsets, lengths and a two-ended bit stream) ->
//! entropy-coded byte streams (raw, tANS, Huffman with 3 or 6 interleaved streams, RLE, split).
//! Mermaid, Selkie and Leviathan are not supported.

type R<T> = Result<T, ()>;

#[inline]
fn bad<T>() -> R<T> {
    Err(())
}

#[inline]
fn be24(u: &[u8], p: usize) -> u32 {
    ((u[p] as u32) << 16) | ((u[p + 1] as u32) << 8) | u[p + 2] as u32
}
#[inline]
fn le16(u: &[u8], p: usize) -> u32 {
    u[p] as u32 | ((u[p + 1] as u32) << 8)
}
#[inline]
fn zigzag(v: i64) -> i64 {
    if v & 1 != 0 {
        -((v + 1) >> 1)
    } else {
        v >> 1
    }
}
#[inline]
fn log2(x: u32) -> u32 {
    31 - x.leading_zeros()
}

// ------------------------------------------------------------------------------------------- MSB-first bits

/// MSB-first bit reader over buf[lo, hi): forwards from lo or backwards from hi; bytes outside read as zero.
struct Bits<'a> {
    buf: &'a [u8],
    lo: i64,
    hi: i64,
    back: bool,
    w: u32,
    n: i32,
    p: i64,
}

impl<'a> Bits<'a> {
    fn new(buf: &'a [u8], lo: usize, hi: usize, back: bool) -> Self {
        Bits { buf, lo: lo as i64, hi: hi as i64, back, w: 0, n: 0, p: if back { hi as i64 } else { lo as i64 } }
    }
    fn fill(&mut self) {
        while self.n <= 24 {
            let mut byte = 0u32;
            if self.back {
                self.p -= 1;
                if self.p >= self.lo {
                    byte = self.buf[self.p as usize] as u32;
                }
            } else {
                if self.p < self.hi {
                    byte = self.buf[self.p as usize] as u32;
                }
                self.p += 1;
            }
            self.w |= byte << (24 - self.n);
            self.n += 8;
        }
    }
    #[inline]
    fn peek(&mut self) -> u32 {
        if self.n < 25 {
            self.fill();
        }
        self.w
    }
    #[inline]
    fn peek_bits(&mut self, k: u32) -> u32 {
        if k == 0 {
            0
        } else {
            self.peek() >> (32 - k)
        }
    }
    #[inline]
    fn skip(&mut self, k: u32) {
        if self.n < k as i32 {
            self.fill();
        }
        self.w = if k >= 32 { 0 } else { self.w << k };
        self.n -= k as i32;
    }
    /// k bits, 0 <= k <= 24
    #[inline]
    fn take(&mut self, k: u32) -> u32 {
        if k == 0 {
            return 0;
        }
        let v = self.peek() >> (32 - k);
        self.skip(k);
        v
    }
    fn take_long(&mut self, k: u32) -> u64 {
        if k <= 24 {
            self.take(k) as u64
        } else {
            ((self.take(24) as u64) << (k - 24)) + self.take(k - 24) as u64
        }
    }
    #[inline]
    fn bit(&mut self) -> u32 {
        self.take(1)
    }
    fn pos(&self) -> i64 {
        if self.back {
            self.p + (self.n >> 3) as i64
        } else {
            self.p - (self.n >> 3) as i64
        }
    }
    #[inline]
    fn with_one(&mut self, k: u32) -> u32 {
        (1u32 << k) + self.take(k)
    }
}

// ------------------------------------------------------------------------------------------- Huffman

const MAX_CODE: usize = 11;

fn reverse11() -> &'static [u16; 2048] {
    use std::sync::OnceLock;
    static T: OnceLock<[u16; 2048]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0u16; 2048];
        for (i, v) in t.iter_mut().enumerate() {
            let mut r = 0u16;
            for k in 0..11 {
                if i & (1 << k) != 0 {
                    r |= 1 << (10 - k);
                }
            }
            *v = r;
        }
        t
    })
}

type ByLength = Vec<Vec<u8>>;

fn range_entries(b: &mut Bits, num: u32) -> u32 {
    if num == 256 {
        return 0;
    }
    let x = 2 * (257 - num).min(num);
    let y = log2(x - 1) + 1;
    let v = b.peek_bits(y);
    let z = (1u32 << y) - x;
    if v >> 1 >= z {
        b.skip(y);
        return v - z;
    }
    b.skip(y - 1);
    v >> 1
}

fn unary(b: &mut Bits, count: usize, end: usize) -> R<Vec<u32>> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut z = 0u32;
        while b.bit() == 0 {
            z += 1;
            if z > 4096 || b.pos() > end as i64 {
                return bad();
            }
        }
        out.push(z);
    }
    Ok(out)
}

fn symbol_runs(b: &mut Bits, num: u32, entries: u32, vals: &[u32], at: usize) -> R<Vec<u32>> {
    let mut sym: u32 = 0;
    let mut i = at;
    let mut used: u32 = 0;
    let mut runs: Vec<(u32, u32)> = Vec::new();
    if entries & 1 != 0 {
        let v = vals[i];
        i += 1;
        if v >= 8 {
            return bad();
        }
        sym = b.with_one(v + 1) - 1;
    }
    for _ in 0..(entries >> 1) {
        let a = vals[i];
        let c = vals[i + 1];
        if a >= 9 || c >= 8 {
            return bad();
        }
        let num_ = b.with_one(a);
        let gap = b.with_one(c + 1) - 1;
        runs.push((sym, num_));
        used += num_;
        sym += num_ + gap;
        i += 2;
    }
    if sym >= 256 || used >= num || sym + num - used > 256 {
        return bad();
    }
    runs.push((sym, num - used));
    let mut out = Vec::with_capacity(num as usize);
    for (s, n) in runs {
        for k in 0..n {
            out.push(s + k);
        }
    }
    Ok(out)
}

fn lengths_rice(b: &mut Bits, end: usize, by: &mut ByLength) -> R<u32> {
    let forced = b.take(2);
    let num = b.take(8) + 1;
    let entries = range_entries(b, num);
    let mut vals = unary(b, (num + entries) as usize, end)?;
    for v in vals.iter_mut().take(num as usize) {
        *v = (*v << forced) + b.take(forced);
    }
    let mut lens = Vec::with_capacity(num as usize);
    let mut avg: i64 = 0x1e;
    for &v0 in vals.iter().take(num as usize) {
        let v = zigzag(v0 as i64);
        let len = v + (avg >> 2) + 1;
        if !(1..=MAX_CODE as i64).contains(&len) {
            return bad();
        }
        lens.push(len as usize);
        avg += v;
    }
    let syms = symbol_runs(b, num, entries, &vals, num as usize)?;
    for (i, s) in syms.iter().enumerate() {
        by[lens[i]].push(*s as u8);
    }
    Ok(num)
}

fn lengths_gamma(b: &mut Bits, by: &mut ByLength) -> R<u32> {
    if b.bit() != 0 {
        let forced = b.take(2);
        let min_window: u32 = 1u32 << (31 - (20 >> forced));
        let mut sym: u32 = 0;
        let mut count: u32 = 0;
        let mut avg4: i64 = 32;
        let mut first = b.bit() == 1;
        let gamma = |b: &mut Bits| -> R<u32> {
            let w = b.peek();
            if w & 0xff000000 == 0 {
                return bad();
            }
            Ok(b.take(2 * (w.leading_zeros() + 1)) - 1)
        };
        loop {
            if !first {
                sym += gamma(b)?;
                if sym >= 256 {
                    break;
                }
            }
            first = false;
            let run = gamma(b)?;
            if sym + run > 256 {
                return bad();
            }
            count += run;
            for _ in 0..run {
                let w = b.peek();
                if w < min_window {
                    return bad();
                }
                let z = w.leading_zeros();
                let v = b.take(z + forced + 1) as i64 + ((z as i64 - 1) << forced);
                let len = zigzag(v) + ((avg4 + 2) >> 2);
                if !(1..=MAX_CODE as i64).contains(&len) {
                    return bad();
                }
                avg4 = len + ((3 * avg4 + 2) >> 2);
                by[len as usize].push(sym as u8);
                sym += 1;
            }
            if sym == 256 {
                break;
            }
        }
        if sym != 256 || count < 2 {
            return bad();
        }
        return Ok(count);
    }
    let n = b.take(8);
    if n == 0 {
        return bad();
    }
    if n == 1 {
        let s = b.take(8) as u8;
        by[1].push(s);
        return Ok(1);
    }
    let len_bits = b.take(3);
    if len_bits > 4 {
        return bad();
    }
    for _ in 0..n {
        let s = b.take(8) as u8;
        let len = b.take(len_bits) as usize + 1;
        if len > MAX_CODE {
            return bad();
        }
        by[len].push(s);
    }
    Ok(n)
}

struct Table {
    sym: [u8; 2048],
    len: [u8; 2048],
}

fn canonical_table(by: &ByLength) -> R<Table> {
    let rev = reverse11();
    let mut t = Table { sym: [0; 2048], len: [0; 2048] };
    let mut code = 0usize;
    for l in 1..=MAX_CODE {
        let span = 1usize << (MAX_CODE - l);
        for &s in &by[l] {
            if code + span > 2048 {
                return bad();
            }
            for k in 0..span {
                let i = rev[code + k] as usize;
                t.sym[i] = s;
                t.len[i] = l as u8;
            }
            code += span;
        }
    }
    if code != 2048 {
        return bad();
    }
    Ok(t)
}

/// LSB-first cursor over bytes read forwards (step 1) or backwards (step -1) from `start`; bytes past the limit
/// (given at each read) read as zero.
struct Lsb {
    start: i64,
    step: i64,
    bits: i64,
}

impl Lsb {
    fn ptr(&self) -> i64 {
        self.start + self.step * ((self.bits + 7) >> 3)
    }
    #[inline]
    fn byte(&self, buf: &[u8], k: i64, lim: i64) -> u32 {
        let i = if self.step == 1 { self.start + k } else { self.start - 1 - k };
        let ok = if self.step == 1 { i < lim } else { i >= lim };
        if ok && i >= 0 && (i as usize) < buf.len() {
            buf[i as usize] as u32
        } else {
            0
        }
    }
    #[inline]
    fn take(&mut self, buf: &[u8], lim: i64, t: &Table) -> u8 {
        let k = self.bits >> 3;
        let v = (self.byte(buf, k, lim) | (self.byte(buf, k + 1, lim) << 8) | (self.byte(buf, k + 2, lim) << 16))
            >> (self.bits & 7);
        let i = (v & 0x7ff) as usize;
        self.bits += t.len[i] as i64;
        t.sym[i]
    }
}

fn huffman3(buf: &[u8], a: usize, m: usize, e: usize, out: &mut [u8], mut o: usize, o_end: usize, t: &Table) -> R<()> {
    if a > m || m > e {
        return bad();
    }
    let mut ca = Lsb { start: a as i64, step: 1, bits: 0 };
    let mut cb = Lsb { start: m as i64, step: 1, bits: 0 };
    let mut cc = Lsb { start: e as i64, step: -1, bits: 0 };
    let m_ = m as i64;
    while o < o_end {
        out[o] = ca.take(buf, m_, t);
        o += 1;
        if o < o_end {
            let lim = cb.ptr();
            out[o] = cc.take(buf, lim, t);
            o += 1;
        }
        if o < o_end {
            let lim = cc.ptr();
            out[o] = cb.take(buf, lim, t);
            o += 1;
        }
        if ca.ptr() > m_ || cb.ptr() > cc.ptr() {
            return bad();
        }
    }
    if ca.ptr() != m_ || cb.ptr() != cc.ptr() {
        return bad();
    }
    Ok(())
}

fn huffman(buf: &[u8], src: usize, end: usize, out: &mut [u8], size: usize, kind: u32) -> R<()> {
    let mut b = Bits::new(buf, src, end, false);
    let mut by: ByLength = vec![Vec::new(); MAX_CODE + 1];
    let n = if b.bit() == 0 {
        lengths_gamma(&mut b, &mut by)?
    } else if b.bit() == 0 {
        lengths_rice(&mut b, end, &mut by)?
    } else {
        return bad();
    };
    let mut p = b.pos();
    if p > end as i64 {
        return bad();
    }
    if n == 1 {
        let s = by.iter().find(|l| !l.is_empty()).map(|l| l[0]).unwrap_or(0);
        out[..size].fill(s);
        return Ok(());
    }
    let t = canonical_table(&by)?;
    let mut pu = p as usize;
    if kind == 1 {
        if pu + 3 > end {
            return bad();
        }
        let first = le16(buf, pu) as usize;
        pu += 2;
        return huffman3(buf, pu, pu + first, end, out, 0, size, &t);
    }
    if pu + 6 > end {
        return bad();
    }
    let half = (size + 1) >> 1;
    let second = (buf[pu] as usize) | ((buf[pu + 1] as usize) << 8) | ((buf[pu + 2] as usize) << 16);
    pu += 3;
    if second > end - pu {
        return bad();
    }
    let m = pu + second;
    let left = le16(buf, pu) as usize;
    pu += 2;
    if m < pu || m - pu < left + 2 || end - m < 3 {
        return bad();
    }
    let right = le16(buf, m) as usize;
    if end - (m + 2) < right + 2 {
        return bad();
    }
    p = pu as i64;
    let _ = p;
    huffman3(buf, pu, pu + left, m, out, 0, half, &t)?;
    huffman3(buf, m + 2, m + 2 + right, end, out, half, size, &t)
}

// ------------------------------------------------------------------------------------------- tANS

struct TansTable {
    sym: Vec<u8>,
    bits: Vec<u8>,
    base: Vec<u32>,
}

fn tans_weights(b: &mut Bits, end: usize, l: u32) -> R<Vec<(u32, u32)>> {
    let total = 1u32 << l;
    let mut out = Vec::new();
    if b.bit() != 0 {
        let q = b.take(3);
        let num = b.take(8) + 1;
        if num < 2 {
            return bad();
        }
        let entries = range_entries(b, num);
        let vals = unary(b, (num + entries) as usize, end)?;
        let syms = symbol_runs(b, num, entries, &vals, num as usize)?;
        let mut avg: i64 = 6;
        let mut sum: u32 = 0;
        for (i, &s) in syms.iter().enumerate() {
            let extra = q + vals[i];
            if extra > 15 {
                return bad();
            }
            let mut v = b.with_one(extra) as i64 - (1i64 << q);
            let a4 = avg >> 2;
            let mut lim = 2 * a4;
            if v <= lim {
                v = a4 + zigzag(v);
            }
            if lim > v {
                lim = v;
            }
            v += 1;
            avg += lim - a4;
            if v <= 0 {
                return bad();
            }
            out.push((s, v as u32));
            sum += v as u32;
        }
        if sum != total {
            return bad();
        }
        return Ok(out);
    }
    let mut count = b.take(3) + 1;
    let delta_bits = b.take(log2(l) + 1);
    if delta_bits == 0 || delta_bits > l {
        return bad();
    }
    let mut seen = [false; 256];
    let mut weight: u32 = 0;
    let mut sum: u32 = 0;
    while count > 0 {
        count -= 1;
        let s = b.take(8);
        if seen[s as usize] {
            return bad();
        }
        weight += b.take(delta_bits);
        if weight == 0 {
            return bad();
        }
        seen[s as usize] = true;
        out.push((s, weight));
        sum += weight;
    }
    let last = b.take(8);
    if seen[last as usize] || total < sum || total - sum < weight || total - sum <= 1 {
        return bad();
    }
    out.push((last, total - sum));
    out.sort_by_key(|x| x.0);
    Ok(out)
}

fn tans_table(weights: &[(u32, u32)], l: u32) -> TansTable {
    let size = 1usize << l;
    let mut t = TansTable { sym: vec![0; size], bits: vec![0; size], base: vec![0; size] };
    let ones: Vec<u32> = weights.iter().filter(|x| x.1 == 1).map(|x| x.0).collect();
    let left = size - ones.len();
    for (i, s) in ones.iter().enumerate() {
        t.sym[left + i] = *s as u8;
        t.bits[left + i] = l as u8;
        t.base[left + i] = 0;
    }
    let q = left >> 2;
    let mut ptr = [0usize; 4];
    for j in 1..4 {
        ptr[j] = ptr[j - 1] + q + if (left & 3) > j - 1 { 1 } else { 0 };
    }
    let mut sum: i64 = 0;
    for &(s, w) in weights.iter().filter(|x| x.1 > 1) {
        let mut k = w;
        for (j, pj) in ptr.iter_mut().enumerate() {
            let mut c = (w as i64 + ((sum - j as i64 - 1) & 3)) >> 2;
            while c > 0 {
                let slot = *pj;
                *pj += 1;
                let nb = l - log2(k);
                if slot < size {
                    t.sym[slot] = s as u8;
                    t.bits[slot] = nb as u8;
                    t.base[slot] = ((k as u64) << nb) as u32 & (size as u32 - 1);
                }
                c -= 1;
                k += 1;
            }
        }
        sum += w as i64;
    }
    t
}

struct LsbBits {
    start: i64,
    step: i64,
    bits: i64,
}

impl LsbBits {
    fn take(&mut self, buf: &[u8], k: u32) -> u32 {
        let mut v: u32 = 0;
        let mut got = 0u32;
        while got < k {
            let byte_idx = self.bits >> 3;
            let off = (self.bits & 7) as u32;
            let n = (8 - off).min(k - got);
            let i = if self.step == 1 { self.start + byte_idx } else { self.start - 1 - byte_idx };
            let byte = if i >= 0 && (i as usize) < buf.len() { buf[i as usize] as u32 } else { 0 };
            v += ((byte >> off) & ((1 << n) - 1)) << got;
            got += n;
            self.bits += n as i64;
        }
        v
    }
    fn ptr(&self) -> i64 {
        self.start + self.step * ((self.bits + 7) >> 3)
    }
}

fn tans(buf: &[u8], src: usize, end: usize, out: &mut [u8], size: usize) -> R<()> {
    if end - src < 8 || size < 5 {
        return bad();
    }
    let mut b = Bits::new(buf, src, end, false);
    if b.bit() != 0 {
        return bad();
    }
    let l = b.take(2) + 8;
    let w = tans_weights(&mut b, end, l)?;
    let t = tans_table(&w, l);
    let start = b.pos();
    if start >= end as i64 {
        return bad();
    }
    let mut f = LsbBits { start, step: 1, bits: 0 };
    let mut bk = LsbBits { start: end as i64, step: -1, bits: 0 };
    let mut st = [f.take(buf, l), bk.take(buf, l), f.take(buf, l), bk.take(buf, l), f.take(buf, l)];
    let last = size - 5;
    let mut o = 0usize;
    'outer: loop {
        for r in 0..2 {
            for s in st.iter_mut() {
                if o >= last {
                    break 'outer;
                }
                let cur = (*s as usize) & ((1 << l) - 1);
                if *s as usize >= t.sym.len() {
                    return bad();
                }
                out[o] = t.sym[cur];
                o += 1;
                let rd = if r == 0 { &mut f } else { &mut bk };
                *s = rd.take(buf, t.bits[cur] as u32) + t.base[cur];
            }
        }
    }
    if f.ptr() != bk.ptr() {
        return bad();
    }
    for (i, &s) in st.iter().enumerate() {
        if s > 255 {
            return bad();
        }
        out[last + i] = s as u8;
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------- RLE and splits

fn rle(buf: &[u8], src: usize, end: usize, out: &mut [u8], size: usize) -> R<()> {
    if end - src <= 1 {
        if end - src != 1 {
            return bad();
        }
        out[..size].fill(buf[src]);
        return Ok(());
    }
    let (cmd, mut lp, mut cp): (Vec<u8>, usize, usize) = if buf[src] != 0 {
        let (data, used) = byte_stream(buf, src, end, 0x7fffffff)?;
        let mut c = data;
        if src + used > end {
            return bad();
        }
        c.extend_from_slice(&buf[src + used..end]);
        let n = c.len();
        (c, 0, n)
    } else {
        let c = buf[src..end].to_vec();
        let n = c.len();
        (c, 1, n)
    };
    let mut o = 0usize;
    let mut fill_byte = 0u8;
    macro_rules! emit {
        ($copy:expr, $run:expr) => {{
            let copy: usize = $copy;
            let run: usize = $run;
            if size - o < copy + run || cp - lp < copy {
                return bad();
            }
            out[o..o + copy].copy_from_slice(&cmd[lp..lp + copy]);
            lp += copy;
            o += copy;
            out[o..o + run].fill(fill_byte);
            o += run;
        }};
    }
    while lp < cp {
        let c = cmd[cp - 1];
        if c == 0 || c >= 0x30 {
            cp -= 1;
            emit!(((!c) & 15) as usize, (c >> 4) as usize);
        } else if c >= 0x10 {
            if cp < 2 {
                return bad();
            }
            let v = le16(&cmd, cp - 2) as i64 - 4096;
            if v < 0 {
                return bad();
            }
            cp -= 2;
            emit!((v & 0x3f) as usize, (v >> 6) as usize);
        } else if c == 1 {
            fill_byte = cmd[lp];
            lp += 1;
            cp -= 1;
        } else if c >= 9 {
            if cp < 2 {
                return bad();
            }
            let v = (le16(&cmd, cp - 2) as i64 - 0x8ff) * 128;
            if v < 0 {
                return bad();
            }
            cp -= 2;
            emit!(0, v as usize);
        } else {
            if cp < 2 {
                return bad();
            }
            let v = (le16(&cmd, cp - 2) as i64 - 511) * 64;
            if v < 0 {
                return bad();
            }
            cp -= 2;
            emit!(v as usize, 0);
        }
    }
    if lp != cp || o != size {
        return bad();
    }
    Ok(())
}

fn multi_array(buf: &[u8], mut src: usize, end: usize, capacity: usize, outputs: usize) -> R<(Vec<Vec<u8>>, usize)> {
    let org = src;
    if end - src < 4 {
        return bad();
    }
    let head = buf[src];
    src += 1;
    if head & 0x80 == 0 {
        return bad();
    }
    let pools = (head & 0x3f) as usize;
    if pools == 0 {
        let mut arrays = Vec::new();
        let mut total = 0usize;
        for _ in 0..outputs {
            let (d, used) = byte_stream(buf, src, end, capacity - total)?;
            total += d.len();
            arrays.push(d);
            src += used;
        }
        return Ok((arrays, src - org));
    }
    let mut pool: Vec<Vec<u8>> = Vec::new();
    let mut taken: Vec<usize> = Vec::new();
    let mut total = 0usize;
    for _ in 0..pools {
        let (d, used) = byte_stream(buf, src, end, 0x7fffffff)?;
        total += d.len();
        pool.push(d);
        taken.push(0);
        src += used;
    }
    if end - src < 3 {
        return bad();
    }
    let flags = le16(buf, src);
    src += 2;
    let num_idx = header(buf, src, end, total)?.size;
    if num_idx < outputs + 1 {
        return bad();
    }
    let packed = flags & 0x8000 != 0;
    let (idx, bits_of, num_lens): (Vec<u8>, Vec<u8>, usize) = if packed {
        let (d, used) = byte_stream(buf, src, end, num_idx)?;
        if d.len() != num_idx {
            return bad();
        }
        src += used;
        (d.iter().map(|x| x & 15).collect(), d.iter().map(|x| x >> 4).collect(), num_idx)
    } else {
        let num_lens = num_idx - outputs;
        if num_lens < 1 {
            return bad();
        }
        let (d1, u1) = byte_stream(buf, src, end, num_idx)?;
        if d1.len() != num_idx {
            return bad();
        }
        src += u1;
        let (d2, u2) = byte_stream(buf, src, end, num_lens)?;
        if d2.len() != num_lens {
            return bad();
        }
        src += u2;
        if d2.iter().any(|&x| x > 16) {
            return bad();
        }
        (d1, d2, num_lens)
    };
    let extra = (flags & 0x3fff) as usize;
    if end - src < extra {
        return bad();
    }
    let stop = src + extra;
    let mut fw = Bits::new(buf, src, stop, false);
    let mut bw = Bits::new(buf, src, stop, true);
    let mut lens = vec![0usize; num_lens];
    for (i, l) in lens.iter_mut().enumerate() {
        let k = bits_of[i] as u32;
        *l = if i & 1 != 0 { bw.with_one(k) } else { fw.with_one(k) } as usize;
    }
    if idx[num_idx - 1] != 0 {
        return bad();
    }
    let (mut ii, mut li, mut produced) = (0usize, 0usize, 0usize);
    let mut arrays = Vec::new();
    for _ in 0..outputs {
        let mut arr: Vec<u8> = Vec::new();
        loop {
            if ii >= num_idx {
                return bad();
            }
            let from = idx[ii] as usize;
            ii += 1;
            if from == 0 {
                break;
            }
            if from > pools || li >= num_lens {
                return bad();
            }
            let n = lens[li];
            li += 1;
            let p = &pool[from - 1];
            let at = taken[from - 1];
            if n > p.len() - at || n > capacity - produced {
                return bad();
            }
            arr.extend_from_slice(&p[at..at + n]);
            taken[from - 1] = at + n;
            produced += n;
        }
        if packed {
            li += 1;
        }
        arrays.push(arr);
    }
    if ii != num_idx || li != num_lens || pool.iter().zip(taken.iter()).any(|(p, &t)| t != p.len()) {
        return bad();
    }
    Ok((arrays, stop - org))
}

fn split(buf: &[u8], src: usize, end: usize, out: &mut [u8], size: usize) -> R<()> {
    if end - src < 6 {
        return bad();
    }
    let n = (buf[src] & 0x7f) as usize;
    if n < 2 {
        return bad();
    }
    if buf[src] & 0x80 != 0 {
        let (arrays, used) = multi_array(buf, src, end, size, 1)?;
        if arrays[0].len() != size || used != end - src {
            return bad();
        }
        out[..size].copy_from_slice(&arrays[0]);
        return Ok(());
    }
    let mut p = src + 1;
    let mut o = 0usize;
    for _ in 0..n {
        let (d, used) = byte_stream(buf, p, end, size - o)?;
        out[o..o + d.len()].copy_from_slice(&d);
        o += d.len();
        p += used;
    }
    if o != size || p != end {
        return bad();
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------- byte streams

struct Header {
    kind: u32,
    raw: bool,
    size: usize,
    packed: usize,
    head: usize,
}

fn header(buf: &[u8], src: usize, end: usize, capacity: usize) -> R<Header> {
    if end < src + 2 {
        return bad();
    }
    let b0 = buf[src] as u32;
    let kind = (b0 >> 4) & 7;
    if kind == 0 {
        let (size, head) = if b0 >= 0x80 {
            ((((buf[src] as usize) << 8) | buf[src + 1] as usize) & 0xfff, 2)
        } else {
            if end - src < 3 {
                return bad();
            }
            let s = be24(buf, src) as usize;
            if s & !0x3ffff != 0 {
                return bad();
            }
            (s, 3)
        };
        if size > capacity || end - src - head < size {
            return bad();
        }
        return Ok(Header { kind, raw: true, size, packed: size, head });
    }
    if kind > 5 {
        return bad();
    }
    let (packed, size, head) = if b0 >= 0x80 {
        if end - src < 3 {
            return bad();
        }
        let v = be24(buf, src) as usize;
        let packed = v & 0x3ff;
        (packed, packed + ((v >> 10) & 0x3ff) + 1, 3)
    } else {
        if end - src < 5 {
            return bad();
        }
        let v = ((buf[src + 1] as u32) << 24)
            | ((buf[src + 2] as u32) << 16)
            | ((buf[src + 3] as u32) << 8)
            | buf[src + 4] as u32;
        let packed = (v & 0x3ffff) as usize;
        let size = ((((v >> 18) | (b0 << 14)) & 0x3ffff) + 1) as usize;
        if packed >= size {
            return bad();
        }
        (packed, size, 5)
    };
    if end - src - head < packed || size > capacity {
        return bad();
    }
    Ok(Header { kind, raw: false, size, packed, head })
}

/// one entropy-coded byte stream -> (its bytes, source bytes used)
fn byte_stream(buf: &[u8], src: usize, end: usize, capacity: usize) -> R<(Vec<u8>, usize)> {
    let h = header(buf, src, end, capacity)?;
    let p = src + h.head;
    let used = h.head + h.packed;
    if h.raw {
        return Ok((buf[p..p + h.size].to_vec(), used));
    }
    let mut out = vec![0u8; h.size];
    let e = p + h.packed;
    match h.kind {
        1 => tans(buf, p, e, &mut out, h.size)?,
        2 => huffman(buf, p, e, &mut out, h.size, 1)?,
        4 => huffman(buf, p, e, &mut out, h.size, 2)?,
        3 => rle(buf, p, e, &mut out, h.size)?,
        5 => split(buf, p, e, &mut out, h.size)?,
        _ => return bad(),
    }
    Ok((out, used))
}

// ------------------------------------------------------------------------------------------- LZ

fn distance(b: &mut Bits, v: u32) -> i64 {
    if v < 0xf0 {
        return b.with_one((v >> 4) + 4) as i64 * 16 + (v & 15) as i64 - 248;
    }
    let hi = b.with_one(v - 0xf0 + 4) as i64;
    8322816 + hi * 4096 + b.take(12) as i64
}

fn long_length(b: &mut Bits) -> R<i64> {
    let w = b.peek();
    if w == 0 {
        return bad();
    }
    let z = w.leading_zeros();
    if z > 12 {
        return bad();
    }
    b.skip(z);
    Ok(b.take(z + 7) as i64 - 64)
}

struct LzParts {
    lit: Vec<u8>,
    cmd: Vec<u8>,
    offs: Vec<i64>,
    lens: Vec<usize>,
}

fn lz_parts(buf: &[u8], mut src: usize, end: usize, dst: &mut [u8], d: usize, size: usize, at_start: bool) -> R<LzParts> {
    if end - src < 13 {
        return bad();
    }
    if at_start {
        dst[d..d + 8].copy_from_slice(&buf[src..src + 8]);
        src += 8;
    }
    if buf[src] & 0x80 != 0 {
        return bad();
    }
    let (lit, u) = byte_stream(buf, src, end, size)?;
    src += u;
    let (cmd, u) = byte_stream(buf, src, end, size)?;
    src += u;
    if end < src + 3 {
        return bad();
    }
    let mut scale: i64 = 0;
    if buf[src] & 0x80 != 0 {
        scale = buf[src] as i64 - 127;
        src += 1;
    }
    let (po, u) = byte_stream(buf, src, end, cmd.len())?;
    src += u;
    let mut extra: Option<Vec<u8>> = None;
    if scale > 1 {
        let (x, u) = byte_stream(buf, src, end, po.len())?;
        if x.len() != po.len() {
            return bad();
        }
        extra = Some(x);
        src += u;
    }
    let (pl, u) = byte_stream(buf, src, end, size >> 2)?;
    src += u;
    let mut fw = Bits::new(buf, src, end, false);
    let mut bw = Bits::new(buf, src, end, true);
    let w = bw.peek();
    if w < 0x2000 {
        return bad();
    }
    let z = w.leading_zeros();
    bw.skip(z);
    let n_long = bw.take(z + 1) as i64 - 1;
    if !(0..=512).contains(&n_long) {
        return bad();
    }
    let mut offs = Vec::with_capacity(po.len());
    for (i, &v) in po.iter().enumerate() {
        let b = if i & 1 != 0 { &mut bw } else { &mut fw };
        if scale == 0 {
            offs.push(-distance(b, v as u32));
        } else {
            let e = (v >> 3) as u32;
            if e > 26 {
                return bad();
            }
            let o = 8 - (((8 + (v & 7) as i64) << e) + b.take_long(e) as i64);
            offs.push(if scale == 1 { o } else { scale * o - extra.as_ref().unwrap()[i] as i64 });
        }
    }
    let mut longs = Vec::with_capacity(n_long as usize);
    for i in 0..n_long {
        longs.push(long_length(if i & 1 != 0 { &mut bw } else { &mut fw })?);
    }
    if fw.pos() != bw.pos() {
        return bad();
    }
    let mut u_ = 0usize;
    let mut lens = Vec::with_capacity(pl.len());
    for &v in &pl {
        let mut v = v as i64;
        if v == 255 {
            if u_ >= longs.len() {
                return bad();
            }
            v = longs[u_] + 255;
            u_ += 1;
        }
        if v + 3 < 0 {
            return bad();
        }
        lens.push((v + 3) as usize);
    }
    if u_ != longs.len() {
        return bad();
    }
    Ok(LzParts { lit, cmd, offs, lens })
}

#[inline]
fn copy_match(dst: &mut [u8], d: usize, dist: usize, n: usize) {
    if dist >= n {
        dst.copy_within(d - dist..d - dist + n, d);
        return;
    }
    if dist >= 8 {
        for i in 0..n {
            dst[d + i] = dst[d + i - dist];
        }
        return;
    }
    let mut i = 0;
    while i < n {
        let from = d - dist + i;
        let mut g = [0u8; 8];
        let avail = (dst.len() - from).min(8);
        g[..avail].copy_from_slice(&dst[from..from + avail]);
        let k = 8.min(n - i);
        dst[d + i..d + i + k].copy_from_slice(&g[..k]);
        i += 8;
    }
}

#[allow(unused_assignments)]
fn lz_runs(mode: u32, dst: &mut [u8], start: usize, end: usize, z: &LzParts) -> R<()> {
    let mut recent: [usize; 3] = [8, 8, 8];
    let (mut d, mut lp, mut li, mut oi) = (start, 0usize, 0usize, 0usize);
    let mut last = 8usize;
    macro_rules! literals {
        ($n:expr) => {{
            let n: usize = $n;
            if lp + n > z.lit.len() || d + n > end {
                return bad();
            }
            if mode == 0 {
                if d < last {
                    return bad();
                }
                for i in 0..n {
                    dst[d + i] = z.lit[lp + i].wrapping_add(dst[d + i - last]);
                }
            } else {
                dst[d..d + n].copy_from_slice(&z.lit[lp..lp + n]);
            }
            d += n;
            lp += n;
        }};
    }
    for &c in &z.cmd {
        let mut lit = (c & 3) as usize;
        let mut len = ((c >> 2) & 15) as usize;
        let which = (c >> 6) as usize;
        if lit == 3 {
            if li >= z.lens.len() {
                return bad();
            }
            lit = z.lens[li];
            li += 1;
        }
        literals!(lit);
        let dist: usize;
        if which == 3 {
            if oi >= z.offs.len() {
                return bad();
            }
            let v = -z.offs[oi];
            oi += 1;
            if v <= 0 {
                return bad();
            }
            dist = v as usize;
            recent = [dist, recent[0], recent[1]];
        } else {
            dist = recent[which];
            match which {
                0 => {}
                1 => recent = [recent[1], recent[0], recent[2]],
                _ => recent = [recent[2], recent[0], recent[1]],
            }
        }
        last = dist;
        if dist == 0 || dist > d {
            return bad();
        }
        if len == 15 {
            if li >= z.lens.len() {
                return bad();
            }
            len = 14 + z.lens[li];
            li += 1;
        } else {
            len += 2;
        }
        if len > end - d {
            return bad();
        }
        copy_match(dst, d, dist, len);
        d += len;
    }
    if oi != z.offs.len() || li != z.lens.len() {
        return bad();
    }
    if end - d != z.lit.len() - lp {
        return bad();
    }
    literals!(end - d);
    Ok(())
}

fn quantum(dst: &mut [u8], mut d: usize, d_end: usize, buf: &[u8], mut src: usize, end: usize) -> R<usize> {
    let org = src;
    while d < d_end {
        let count = (d_end - d).min(0x20000);
        if end < src + 4 {
            return bad();
        }
        let h = be24(buf, src);
        let used: usize;
        if h & 0x800000 == 0 {
            let (s, u) = byte_stream(buf, src, end, count)?;
            if s.len() != count {
                return bad();
            }
            dst[d..d + count].copy_from_slice(&s);
            used = u;
        } else {
            src += 3;
            used = (h & 0x7ffff) as usize;
            let mode = (h >> 19) & 15;
            if end - src < used {
                return bad();
            }
            if used < count {
                if mode > 1 {
                    return bad();
                }
                let at_start = d == 0;
                let z = lz_parts(buf, src, src + used, dst, d, count, at_start)?;
                lz_runs(mode, dst, d + if at_start { 8 } else { 0 }, d + count, &z)?;
            } else if used > count || mode != 0 {
                return bad();
            } else {
                dst[d..d + count].copy_from_slice(&buf[src..src + count]);
            }
        }
        src += used;
        d += count;
    }
    Ok(src - org)
}

/// Decompress an Oodle (Kraken) stream of known output size.
pub fn decompress(src: &[u8], size: usize) -> Result<Vec<u8>, String> {
    let mut dst = vec![0u8; size];
    let (mut s, mut o) = (0usize, 0usize);
    let (mut codec, mut stored, mut crc) = (0u32, false, false);
    let broken = || "Oodle: повреждённые данные Kraken".to_string();
    while o < size {
        if o & 0x3ffff == 0 {
            if src.len() < s + 2 {
                return Err("Oodle: данные обрываются".into());
            }
            let b0 = src[s];
            let b1 = src[s + 1];
            if b0 & 0xf != 0xc || (b0 >> 4) & 3 != 0 {
                return Err("Oodle: неверный заголовок блока".into());
            }
            stored = (b0 >> 6) & 1 == 1;
            codec = (b1 & 0x7f) as u32;
            crc = b1 >> 7 == 1;
            s += 2;
        }
        let n = 0x40000.min(size - o);
        if stored {
            if src.len() < s + n {
                return Err("Oodle: данные обрываются".into());
            }
            dst[o..o + n].copy_from_slice(&src[s..s + n]);
            s += n;
            o += n;
            continue;
        }
        if codec != 6 {
            let name = match codec {
                8 | 10 => "Mermaid",
                11 => "Selkie",
                12 => "Leviathan",
                5 => "LZNA",
                9 => "Hydra",
                _ => "?",
            };
            return Err(format!("Oodle: кодек {} ({}) пока не поддерживается", codec, name));
        }
        if src.len() < s + 3 {
            return Err("Oodle: данные обрываются".into());
        }
        let h = be24(src, s);
        let q = (h & 0x3ffff) as usize;
        if q == 0x3ffff {
            if h >> 18 != 1 {
                return Err("Oodle: неверный заголовок кванта".into());
            }
            let b = src[s + 3];
            dst[o..o + n].fill(b);
            s += 4;
            o += n;
            continue;
        }
        let packed = q + 1;
        s += if crc { 6 } else { 3 };
        if src.len() < s + packed {
            return Err("Oodle: данные обрываются".into());
        }
        if packed > n {
            return Err("Oodle: неверный размер кванта".into());
        }
        if packed == n {
            dst[o..o + n].copy_from_slice(&src[s..s + n]);
        } else {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| quantum(&mut dst, o, o + n, src, s, s + packed)));
            match r {
                Ok(Ok(u)) if u == packed => {}
                _ => return Err(broken()),
            }
        }
        s += packed;
        o += n;
    }
    Ok(dst)
}
