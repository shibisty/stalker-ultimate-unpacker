//! DXT5 (BC3) blocks, the same encoder as suu/core/dxt.py (the numpy one): colour endpoints from the block's box
//! in RGB inset by 1/16, alpha endpoints max / min, every texel to its nearest palette entry. Blocks in parallel.

use rayon::prelude::*;

fn to565(c: [f32; 3]) -> u32 {
    let q = |v: f32| v.round_ties_even().clamp(0.0, 255.0) as i32;
    let (r, g, b) = (q(c[0]), q(c[1]), q(c[2]));
    ((((r * 31 + 127) / 255) << 11) | (((g * 63 + 127) / 255) << 5) | ((b * 31 + 127) / 255)) as u32
}

fn from565(v: u32) -> [f32; 3] {
    let (r, g, b) = ((v >> 11) & 31, (v >> 5) & 63, v & 31);
    [((r << 3) | (r >> 2)) as f32, ((g << 2) | (g >> 4)) as f32, ((b << 3) | (b >> 2)) as f32]
}

fn block(px: &[u8], out: &mut [u8]) {
    // px: 16 texels × RGBA
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for t in 0..16 {
        for c in 0..3 {
            let v = px[t * 4 + c] as f32;
            lo[c] = lo[c].min(v);
            hi[c] = hi[c].max(v);
        }
    }
    let mut a_hi = [0f32; 3];
    let mut a_lo = [0f32; 3];
    for c in 0..3 {
        let inset = (hi[c] - lo[c]) / 16.0;
        a_hi[c] = hi[c] - inset;
        a_lo[c] = lo[c] + inset;
    }
    let (mut c0, mut c1) = (to565(a_hi), to565(a_lo));
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    }
    let (p0, p1) = (from565(c0), from565(c1));
    let mut pal = [[0f32; 3]; 4];
    for c in 0..3 {
        pal[0][c] = p0[c];
        pal[1][c] = p1[c];
        pal[2][c] = (2.0 * p0[c] + p1[c]) / 3.0;
        pal[3][c] = (p0[c] + 2.0 * p1[c]) / 3.0;
    }
    let mut cbits = 0u32;
    if c0 != c1 {
        for t in 0..16 {
            let mut best = 0usize;
            let mut bd = f32::MAX;
            for (k, p) in pal.iter().enumerate() {
                let d0 = px[t * 4] as f32 - p[0];
                let d1 = px[t * 4 + 1] as f32 - p[1];
                let d2 = px[t * 4 + 2] as f32 - p[2];
                let d = d0 * d0 + d1 * d1 + d2 * d2;
                if d < bd {
                    bd = d;
                    best = k;
                }
            }
            cbits |= (best as u32) << (2 * t);
        }
    }
    let mut a0 = 0f32;
    let mut a1 = 255f32;
    for t in 0..16 {
        let a = px[t * 4 + 3] as f32;
        a0 = a0.max(a);
        a1 = a1.min(a);
    }
    let mut apal = [0f32; 8];
    apal[0] = a0;
    apal[1] = a1;
    for j in 1..7 {
        apal[j + 1] = ((7 - j) as f32 * a0 + j as f32 * a1) / 7.0;
    }
    let mut abits = 0u64;
    if a0 != a1 {
        for t in 0..16 {
            let a = px[t * 4 + 3] as f32;
            let mut best = 0usize;
            let mut bd = f32::MAX;
            for (k, p) in apal.iter().enumerate() {
                let d = (a - p).abs();
                if d < bd {
                    bd = d;
                    best = k;
                }
            }
            abits |= (best as u64) << (3 * t);
        }
    }
    out[0] = a0 as u8;
    out[1] = a1 as u8;
    for j in 0..6 {
        out[2 + j] = ((abits >> (8 * j)) & 255) as u8;
    }
    out[8] = (c0 & 255) as u8;
    out[9] = (c0 >> 8) as u8;
    out[10] = (c1 & 255) as u8;
    out[11] = (c1 >> 8) as u8;
    for j in 0..4 {
        out[12 + j] = ((cbits >> (8 * j)) & 255) as u8;
    }
}

/// blocks: n × 64 bytes (16 RGBA texels each, row by row) -> n × 16 bytes of DXT5
pub fn encode(blocks: &[u8]) -> Result<Vec<u8>, String> {
    if blocks.len() % 64 != 0 {
        return Err(format!("dxt5: {} bytes are not whole blocks", blocks.len()));
    }
    let n = blocks.len() / 64;
    let mut out = vec![0u8; n * 16];
    out.par_chunks_mut(16 * 256)
        .zip(blocks.par_chunks(64 * 256))
        .for_each(|(o, b)| {
            for k in 0..b.len() / 64 {
                block(&b[k * 64..k * 64 + 64], &mut o[k * 16..k * 16 + 16]);
            }
        });
    Ok(out)
}
