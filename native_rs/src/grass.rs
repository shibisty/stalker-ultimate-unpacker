//! Grass and small details placed on the level collision the way the engine does it (CDetailManager): a jittered
//! point grid per 2 x 2 m cell, the model chosen by the interpolated density with ordered dithering, the height from
//! the highest collision triangle under the point within the cell's height range. The same rules as
//! suu/core/details.py (which stays as the fallback); the random numbers differ.

use crate::rng::Rng;
use rayon::prelude::*;

const SLOT: f32 = 2.0;
const DENSITY: f32 = 0.3;

fn dither() -> [i32; 256] {
    // 16 x 16 Bayer matrix, built like details._dither()
    let mut m: Vec<i32> = vec![0];
    let mut n = 1usize;
    while n < 16 {
        let mut next = vec![0; n * 2 * n * 2];
        for y in 0..n {
            for x in 0..n {
                let v = 4 * m[y * n + x];
                next[y * 2 * n + x] = v;
                next[y * 2 * n + x + n] = v + 2;
                next[(y + n) * 2 * n + x] = v + 3;
                next[(y + n) * 2 * n + x + n] = v + 1;
            }
        }
        m = next;
        n *= 2;
    }
    let mut out = [0; 256];
    out.copy_from_slice(&m);
    out
}

pub struct Placed {
    pub obj: Vec<i32>,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
    pub candidates: usize,
    pub keep: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn place(
    slots: &[u32], offs_x: i32, offs_z: i32, size_x: usize, size_z: usize, tri_of: &[u32], verts: &[f32], tris: &[u32],
    budget: f64, seed: u64,
) -> Placed {
    let nobj = tri_of.len() as u32;
    let ncell = size_x * size_z;
    let cell = |c: usize| &slots[c * 4..c * 4 + 4];
    // per cell: 4 model ids, 4 palettes (one per model, 4 bits per corner), height range
    let ids = |c: usize| {
        let s = cell(c);
        [(s[0] >> 20) & 63, (s[0] >> 26) & 63, s[1] & 63, (s[1] >> 6) & 63]
    };
    let pal = |c: usize| {
        let s = cell(c);
        [s[2] & 0xFFFF, s[2] >> 16, s[3] & 0xFFFF, s[3] >> 16]
    };
    let y_lo = |c: usize| (cell(c)[0] & 0xFFF) as f32 * 0.2 - 200.0;
    let y_hi = |c: usize| y_lo(c) + ((cell(c)[0] >> 12) & 0xFF) as f32 * 0.1;
    let ok: Vec<bool> = (0..ncell)
        .map(|c| {
            let (i, p) = (ids(c), pal(c));
            (0..4).any(|j| i[j] < nobj && p[j] > 0)
        })
        .collect();
    let cells: Vec<usize> = (0..ncell).filter(|&c| ok[c]).collect();
    let timing = std::env::var_os("SUU_TIMING").is_some();
    let t0 = std::time::Instant::now();
    let lap = |what: &str| {
        if timing {
            eprintln!("grass {what}: {:?}", t0.elapsed())
        }
    };
    let dith = dither();
    let dsize = (SLOT / DENSITY).ceil() as i32;
    let jit = DENSITY / 1.7;

    // ---- candidates: which model stands at every grid point of every cell. The first pass only counts triangles
    // on a sample of the cells (to fit the budget), the second keeps that share of the points, so the millions of
    // candidates of a dense level are never stored
    let walk = |c: usize, keep: f64, out: &mut Vec<(i32, f32, f32, u32)>| -> (f64, usize) {
        let mut rng = Rng::new(seed ^ (c as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut thin = Rng::new(seed.wrapping_add(1) ^ (c as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
        let (id, pl) = (ids(c), pal(c));
        let ox = ((c % size_x) as i32 - offs_x) as f32 * SLOT;
        let oz = ((c / size_x) as i32 - offs_z) as f32 * SLOT;
        let mut tris_here = 0.0f64;
        let mut count = 0usize;
        for gz in 0..=dsize {
            for gx in 0..=dsize {
                // the share kept is drawn first: a dropped point costs nothing more (the choice does not depend on it)
                if (0.0..1.0).contains(&keep) && thin.f() as f64 >= keep {
                    continue;
                }
                let (cx, cz) = (gx.min(dsize - 1), gz.min(dsize - 1));
                let (fx, fz) = (cx as f32 / dsize as f32, cz as f32 / dsize as f32);
                let (shx, shz) = (rng.below(16) as i32, rng.below(16) as i32);
                let thr = dith[(((cx + shx) % 16) * 16 + (cz + shz) % 16) as usize] as f32;
                let mut sel = [0u32; 4];
                let mut ns = 0;
                for j in 0..4 {
                    if id[j] >= nobj {
                        continue;
                    }
                    let a = |k: usize| ((pl[j] >> (4 * k)) & 15) as f32 * (255.0 / 15.0); // palette j: model j, 4 bits per corner
                    let c01 = a(0) * (1.0 - fx) + a(1) * fx;
                    let c02 = a(2) * (1.0 - fx) + a(3) * fx;
                    let dens = (c01 * (1.0 - fz) + c02 * fz + 0.5).floor();
                    if dens > thr {
                        sel[ns] = id[j];
                        ns += 1;
                    }
                }
                if ns == 0 {
                    continue;
                }
                let o = sel[rng.below(ns as u32) as usize];
                let jx = rng.range(-jit, jit);
                let jz = rng.range(-jit, jit);
                tris_here += tri_of[o as usize] as f64;
                count += 1;
                if keep >= 0.0 {
                    out.push((
                        o as i32,
                        ox + gx as f32 / dsize as f32 * SLOT + jx,
                        oz + gz as f32 / dsize as f32 * SLOT + jz,
                        c as u32,
                    ));
                }
            }
        }
        (tris_here, count)
    };
    // the share to keep is the same everywhere, so a sample of the cells is enough to find it
    let every = if cells.len() > 20_000 { 8 } else { 1 };
    let (total, candidates): (f64, usize) = cells
        .par_iter()
        .step_by(every)
        .map(|&c| {
            let mut none = Vec::new();
            walk(c, -1.0, &mut none)
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let (total, candidates) = (total * every as f64, candidates * every);
    let keep = if total > 0.0 { (budget / total).min(1.0) } else { 1.0 };
    lap("count");
    let per_cell: Vec<Vec<(i32, f32, f32, u32)>> = cells
        .par_iter()
        .map(|&c| {
            let mut out = Vec::new();
            walk(c, keep, &mut out);
            out
        })
        .collect();
    let cand: Vec<(i32, f32, f32, u32)> = per_cell.into_iter().flatten().collect();

    lap("points");
    // ---- collision triangles per grass cell (CSR): flat ones (with area seen from above) over cells that have grass
    let nt = tris.len() / 3;
    let v = |i: u32| {
        let i = i as usize * 3;
        [verts[i], verts[i + 1], verts[i + 2]]
    };
    let spans: Vec<Option<(i32, i32, i32, i32)>> = (0..nt)
        .into_par_iter()
        .map(|t| {
            let (a, b, c) = (v(tris[t * 3]), v(tris[t * 3 + 1]), v(tris[t * 3 + 2]));
            let (e1, e2) = ([b[0] - a[0], b[2] - a[2]], [c[0] - a[0], c[2] - a[2]]);
            if (e1[0] * e2[1] - e2[0] * e1[1]).abs() <= 1e-6 {
                return None;
            }
            let fl = |x: f32| (x / SLOT).floor() as i32;
            let x0 = (fl(a[0].min(b[0]).min(c[0])) + offs_x).max(0);
            let x1 = (fl(a[0].max(b[0]).max(c[0])) + offs_x).min(size_x as i32 - 1);
            let z0 = (fl(a[2].min(b[2]).min(c[2])) + offs_z).max(0);
            let z1 = (fl(a[2].max(b[2]).max(c[2])) + offs_z).min(size_z as i32 - 1);
            if x1 < x0 || z1 < z0 || (x1 - x0 + 1) * (z1 - z0 + 1) > 4096 {
                return None;
            }
            Some((x0, x1, z0, z1))
        })
        .collect();
    let mut count = vec![0u32; ncell + 1];
    for s in spans.iter().flatten() {
        for z in s.2..=s.3 {
            for x in s.0..=s.1 {
                let c = z as usize * size_x + x as usize;
                if ok[c] {
                    count[c + 1] += 1;
                }
            }
        }
    }
    for c in 0..ncell {
        count[c + 1] += count[c];
    }
    let mut fill = count.clone();
    let mut list = vec![0u32; count[ncell] as usize];
    for (t, s) in spans.iter().enumerate() {
        if let Some(s) = s {
            for z in s.2..=s.3 {
                for x in s.0..=s.1 {
                    let c = z as usize * size_x + x as usize;
                    if ok[c] {
                        list[fill[c] as usize] = t as u32;
                        fill[c] += 1;
                    }
                }
            }
        }
    }

    lap("cells");
    // ---- height of every point: the highest triangle under it within the cell's height range
    let heights: Vec<f32> = cand
        .par_iter()
        .map(|&(_, px, pz, c)| {
            let c = c as usize;
            let hi = y_hi(c) + 1e-3;
            let mut best = -1e9f32;
            for &t in &list[count[c] as usize..count[c + 1] as usize] {
                let t = t as usize;
                let (a, b, cc) = (v(tris[t * 3]), v(tris[t * 3 + 1]), v(tris[t * 3 + 2]));
                let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let e2 = [cc[0] - a[0], cc[1] - a[1], cc[2] - a[2]];
                let det = e1[0] * e2[2] - e2[0] * e1[2];
                let (qx, qz) = (px - a[0], pz - a[2]);
                let u = (qx * e2[2] - e2[0] * qz) / det;
                let w = (e1[0] * qz - qx * e1[2]) / det;
                if u < 0.0 || w < 0.0 || u + w > 1.0 {
                    continue;
                }
                let y = a[1] + u * e1[1] + w * e2[1];
                if y <= hi && y > best {
                    best = y;
                }
            }
            best
        })
        .collect();
    lap("heights");
    let mut out = Placed {
        obj: vec![],
        x: vec![],
        y: vec![],
        z: vec![],
        candidates,
        keep: keep as f32,
    };
    for (p, &y) in cand.iter().zip(&heights) {
        if y >= y_lo(p.3 as usize) - 0.01 {
            out.obj.push(p.0);
            out.x.push(p.1);
            out.y.push(y);
            out.z.push(p.2);
        }
    }
    out
}
