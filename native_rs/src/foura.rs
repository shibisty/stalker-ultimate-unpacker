//! 4A Engine (Metro) archive decompression: QuickLZ 1.5 level 3 block chains (Metro 2033, Last Light) and the LZ4
//! block chains of the Redux games, whose matches reach back into earlier blocks (one output buffer).
//! Ported from gmvjs `@gmvjs/4a` (quicklz.ts, vfs.ts).

const BITLUT: [usize; 16] = [4, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0];

fn rd32(s: &[u8], o: usize) -> u32 {
    let b = |k: usize| *s.get(o + k).unwrap_or(&0) as u32;
    b(0) | b(1) << 8 | b(2) << 16 | b(3) << 24
}

/// (header length, block size with the header, data size)
fn qlz_header(s: &[u8], p: usize) -> Result<(usize, usize, usize), String> {
    let f = *s.get(p).ok_or("QuickLZ: cut")?;
    if f & 2 != 0 {
        Ok((9, rd32(s, p + 1) as usize, rd32(s, p + 5) as usize))
    } else {
        Ok((
            3,
            *s.get(p + 1).ok_or("QuickLZ: cut")? as usize,
            *s.get(p + 2).ok_or("QuickLZ: cut")? as usize,
        ))
    }
}

fn qlz_block(s: &[u8], p: usize, out: &mut [u8], op: usize) -> Result<usize, String> {
    let f = s[p];
    let (hl, csize, dsize) = qlz_header(s, p)?;
    if op + dsize > out.len() {
        return Err("QuickLZ: output overflow".into());
    }
    if f & 1 == 0 {
        let a = p + hl;
        out[op..op + dsize].copy_from_slice(s.get(a..a + dsize).ok_or("QuickLZ: cut")?);
        return Ok(dsize);
    }
    if (f >> 2) & 3 != 3 {
        return Err(format!("QuickLZ: level {} (3 expected)", (f >> 2) & 3));
    }
    if dsize == 0 {
        return Ok(0);
    }
    let end = p + csize;
    let start = op;
    let last = op + dsize - 1;
    let last_match_start = last as isize - 10;
    let (mut si, mut d, mut cword) = (p + hl, op, 1u32);
    loop {
        if cword == 1 {
            cword = rd32(s, si);
            si += 4;
        }
        if cword & 1 != 0 {
            let fetch = rd32(s, si);
            cword >>= 1;
            let (offset, len) = if fetch & 3 == 0 {
                si += 1;
                (((fetch & 0xff) >> 2) as usize, 3usize)
            } else if fetch & 2 == 0 {
                si += 2;
                (((fetch & 0xffff) >> 2) as usize, 3)
            } else if fetch & 1 == 0 {
                si += 2;
                (((fetch & 0xffff) >> 6) as usize, (((fetch >> 2) & 15) + 3) as usize)
            } else if fetch & 127 != 3 {
                si += 3;
                (((fetch >> 7) & 0x1ffff) as usize, (((fetch >> 2) & 0x1f) + 2) as usize)
            } else {
                si += 4;
                ((fetch >> 15) as usize, (((fetch >> 7) & 255) + 3) as usize)
            };
            if offset == 0 || d < start + offset || d + len > out.len() {
                return Err("QuickLZ: bad reference".into());
            }
            let from = d - offset;
            for k in 0..len {
                out[d + k] = out[from + k];
            }
            d += len;
        } else if (d as isize) < last_match_start {
            let n = BITLUT[(cword & 0xf) as usize];
            out[d..d + n].copy_from_slice(s.get(si..si + n).ok_or("QuickLZ: cut")?);
            cword >>= n;
            d += n;
            si += n;
        } else {
            while d <= last {
                if cword == 1 {
                    si += 4;
                    cword = 0x8000_0000;
                }
                out[d] = *s.get(si).ok_or("QuickLZ: cut")?;
                d += 1;
                si += 1;
                cword >>= 1;
            }
            return Ok(dsize);
        }
        if si > end + 4 {
            return Err("QuickLZ: broken stream".into());
        }
    }
}

pub fn quicklz(s: &[u8], size: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; size];
    let (mut p, mut op) = (0usize, 0usize);
    while op < size && p < s.len() {
        let (_, csize, _) = qlz_header(s, p)?;
        op += qlz_block(s, p, &mut out, op)?;
        if csize == 0 {
            break;
        }
        p += csize;
    }
    if op != size {
        return Err(format!("QuickLZ: {} of {} bytes", op, size));
    }
    Ok(out)
}

/// One LZ4 block (src[a..b]) into out at o, matches may reach anywhere back into out. -> new end of output
fn lz4_block(s: &[u8], a: usize, b: usize, out: &mut [u8], o: usize) -> Result<usize, String> {
    let (mut p, mut d) = (a, o);
    while p < b {
        let tok = s[p];
        p += 1;
        let mut lit = (tok >> 4) as usize;
        if lit == 15 {
            loop {
                let x = *s.get(p).ok_or("LZ4: cut")?;
                p += 1;
                lit += x as usize;
                if x != 255 {
                    break;
                }
            }
        }
        if p + lit > b || d + lit > out.len() {
            return Err("LZ4: literal overflow".into());
        }
        out[d..d + lit].copy_from_slice(&s[p..p + lit]);
        p += lit;
        d += lit;
        if p >= b {
            break;
        }
        let off = (*s.get(p).ok_or("LZ4: cut")? as usize) | (*s.get(p + 1).ok_or("LZ4: cut")? as usize) << 8;
        p += 2;
        let mut ml = (tok & 15) as usize + 4;
        if tok & 15 == 15 {
            loop {
                let x = *s.get(p).ok_or("LZ4: cut")?;
                p += 1;
                ml += x as usize;
                if x != 255 {
                    break;
                }
            }
        }
        if off == 0 || off > d || d + ml > out.len() {
            return Err("LZ4: bad match".into());
        }
        let from = d - off;
        for k in 0..ml {
            out[d + k] = out[from + k];
        }
        d += ml;
    }
    Ok(d)
}

/// Redux: [u32 block size with this 8-byte header, u32 unpacked size] + an LZ4 block, chained over one output.
pub fn lz4_chain(s: &[u8], size: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; size];
    let (mut p, mut o) = (0usize, 0usize);
    while p + 8 <= s.len() && o < size {
        let bs = rd32(s, p) as usize;
        let us = rd32(s, p + 4) as usize;
        if bs < 8 || p + bs > s.len() || o + us > size {
            return Err("LZ4 (Redux): broken block".into());
        }
        let e = lz4_block(s, p + 8, p + bs, &mut out, o)?;
        if e != o + us {
            return Err("LZ4 (Redux): block size differs".into());
        }
        o = e;
        p += bs;
    }
    if o != size {
        return Err("LZ4 (Redux): data cut".into());
    }
    Ok(out)
}
