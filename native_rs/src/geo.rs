//! Rays against a triangle mesh (a level's collision): the triangles binned into columns of a 2D grid over X-Z, a ray
//! walks the columns it crosses (2D DDA) and tests their triangles nearest first. The Rust twin of
//! suu/core/native/geo.c; rays run in parallel (rayon).

use rayon::prelude::*;

pub struct Grid {
    v: Vec<f32>,
    t: Vec<u32>,
    x0: f32,
    z0: f32,
    cell: f32,
    nx: i32,
    nz: i32,
    start: Vec<u32>,
    items: Vec<u32>,
    ylo: Vec<f32>, // per column: the lowest and highest point of its triangles (a ray passing above or below skips them)
    yhi: Vec<f32>,
    ytop: f32,
}

pub const ANY: i32 = 1;
pub const CULL: i32 = 2;

impl Grid {
    pub fn new(v: Vec<f32>, t: Vec<u32>, x0: f32, z0: f32, cell: f32, nx: i32, nz: i32) -> Grid {
        let nt = t.len() / 3;
        let ncol = (nx as usize) * (nz as usize);
        let span = |i: usize| {
            let p = |k: usize| {
                let j = t[i * 3 + k] as usize * 3;
                (v[j], v[j + 2])
            };
            let (a, b, c) = (p(0), p(1), p(2));
            let ix0 = (((a.0.min(b.0).min(c.0)) - x0) / cell).floor() as i32;
            let ix1 = (((a.0.max(b.0).max(c.0)) - x0) / cell).floor() as i32;
            let iz0 = (((a.1.min(b.1).min(c.1)) - z0) / cell).floor() as i32;
            let iz1 = (((a.1.max(b.1).max(c.1)) - z0) / cell).floor() as i32;
            (ix0.max(0), ix1.min(nx - 1), iz0.max(0), iz1.min(nz - 1))
        };
        let spans: Vec<(i32, i32, i32, i32)> = (0..nt).into_par_iter().map(span).collect();
        let mut start = vec![0u32; ncol + 1];
        for s in &spans {
            for z in s.2..=s.3 {
                for x in s.0..=s.1 {
                    start[z as usize * nx as usize + x as usize + 1] += 1;
                }
            }
        }
        for k in 0..ncol {
            start[k + 1] += start[k];
        }
        let mut fill = start.clone();
        let mut items = vec![0u32; start[ncol] as usize];
        for (i, s) in spans.iter().enumerate() {
            for z in s.2..=s.3 {
                for x in s.0..=s.1 {
                    let k = z as usize * nx as usize + x as usize;
                    items[fill[k] as usize] = i as u32;
                    fill[k] += 1;
                }
            }
        }
        let mut ylo = vec![f32::INFINITY; ncol];
        let mut yhi = vec![f32::NEG_INFINITY; ncol];
        let mut ytop = f32::NEG_INFINITY;
        for (i, s) in spans.iter().enumerate() {
            let y = |k: usize| v[t[i * 3 + k] as usize * 3 + 1];
            let (lo, hi) = (y(0).min(y(1)).min(y(2)), y(0).max(y(1)).max(y(2)));
            ytop = ytop.max(hi);
            for z in s.2..=s.3 {
                for x in s.0..=s.1 {
                    let k = z as usize * nx as usize + x as usize;
                    ylo[k] = ylo[k].min(lo);
                    yhi[k] = yhi[k].max(hi);
                }
            }
        }
        Grid {
            v,
            t,
            x0,
            z0,
            cell,
            nx,
            nz,
            start,
            items,
            ylo,
            yhi,
            ytop,
        }
    }

    #[inline]
    fn hit(&self, id: u32, o: [f32; 3], d: [f32; 3], tmax: f32, cull: bool) -> Option<f32> {
        let i = id as usize * 3;
        let p = |k: usize| {
            let j = self.t[i + k] as usize * 3;
            [self.v[j], self.v[j + 1], self.v[j + 2]]
        };
        let (a, b, c) = (p(0), p(1), p(2));
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let pv = [
            d[1] * e2[2] - d[2] * e2[1],
            d[2] * e2[0] - d[0] * e2[2],
            d[0] * e2[1] - d[1] * e2[0],
        ];
        let det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
        if if cull { det < 1e-12 } else { det.abs() < 1e-12 } {
            return None;
        }
        let inv = 1.0 / det;
        let s = [o[0] - a[0], o[1] - a[1], o[2] - a[2]];
        let u = (s[0] * pv[0] + s[1] * pv[1] + s[2] * pv[2]) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = [
            s[1] * e1[2] - s[2] * e1[1],
            s[2] * e1[0] - s[0] * e1[2],
            s[0] * e1[1] - s[1] * e1[0],
        ];
        let v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
        if t <= 0.0 || t >= tmax {
            return None;
        }
        Some(t)
    }

    /// One ray -> (t, triangle) or (-1, -1); t in units of |d|.
    pub fn cast1(&self, o: [f32; 3], d: [f32; 3], tmax: f32, mode: i32) -> (f32, i32) {
        let (any, cull) = (mode & ANY != 0, mode & CULL != 0);
        let mut best = tmax;
        let mut best_id = -1i32;
        let (fx, fz) = ((o[0] - self.x0) / self.cell, (o[2] - self.z0) / self.cell);
        let (dx, dz) = (d[0] / self.cell, d[2] / self.cell);
        let (mut t0, mut t1) = (0.0f32, best);
        for (f, dd, n) in [(fx, dx, self.nx), (fz, dz, self.nz)] {
            if dd.abs() < 1e-12 {
                if f < 0.0 || f >= n as f32 {
                    return (-1.0, -1);
                }
            } else {
                let (mut a, mut b) = ((0.0 - f) / dd, (n as f32 - f) / dd);
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                t0 = t0.max(a);
                t1 = t1.min(b);
            }
        }
        if t0 > t1 {
            return (-1.0, -1);
        }
        let mut ix = ((fx + dx * t0).floor() as i32).clamp(0, self.nx - 1);
        let mut iz = ((fz + dz * t0).floor() as i32).clamp(0, self.nz - 1);
        let (stx, stz) = (if dx > 0.0 { 1 } else { -1 }, if dz > 0.0 { 1 } else { -1 });
        let inf = f32::INFINITY;
        let tdx = if dx.abs() > 1e-12 { (1.0 / dx).abs() } else { inf };
        let tdz = if dz.abs() > 1e-12 { (1.0 / dz).abs() } else { inf };
        let mut tnx = if dx.abs() > 1e-12 {
            (if dx > 0.0 { ix as f32 + 1.0 - fx } else { ix as f32 - fx }) / dx
        } else {
            inf
        };
        let mut tnz = if dz.abs() > 1e-12 {
            (if dz > 0.0 { iz as f32 + 1.0 - fz } else { iz as f32 - fz }) / dz
        } else {
            inf
        };
        let mut tcur = t0;
        loop {
            let k = iz as usize * self.nx as usize + ix as usize;
            let tnext = tnx.min(tnz);
            // the ray's heights inside this column; its triangles only if they overlap
            let (ya, yb) = (o[1] + d[1] * tcur, o[1] + d[1] * tnext.min(best));
            let (ylo, yhi) = (ya.min(yb) - 1e-3, ya.max(yb) + 1e-3);
            if ylo <= self.yhi[k] && yhi >= self.ylo[k] {
                for &id in &self.items[self.start[k] as usize..self.start[k + 1] as usize] {
                    if let Some(t) = self.hit(id, o, d, best, cull) {
                        best = t;
                        best_id = id as i32;
                        if any {
                            return (best, best_id);
                        }
                    }
                }
            }
            if best_id < 0 && d[1] > 0.0 && ylo > self.ytop {
                break; // going up above everything
            }
            tcur = tnext;
            if (best_id >= 0 && best <= tnext) || tnext > t1 {
                break;
            }
            if tnx < tnz {
                ix += stx;
                tnx += tdx;
                if ix < 0 || ix >= self.nx {
                    break;
                }
            } else {
                iz += stz;
                tnz += tdz;
                if iz < 0 || iz >= self.nz {
                    break;
                }
            }
        }
        if best_id >= 0 {
            (best, best_id)
        } else {
            (-1.0, -1)
        }
    }

    pub fn cast(&self, o: &[f32], d: &[f32], tmax: &[f32], mode: i32) -> (Vec<f32>, Vec<i32>) {
        let r: Vec<(f32, i32)> = (0..tmax.len())
            .into_par_iter()
            .with_min_len(256)
            .map(|i| {
                self.cast1(
                    [o[i * 3], o[i * 3 + 1], o[i * 3 + 2]],
                    [d[i * 3], d[i * 3 + 1], d[i * 3 + 2]],
                    tmax[i],
                    mode,
                )
            })
            .collect();
        r.into_iter().unzip()
    }

    /// Triangles of the columns touching the x-z box, without repeats.
    pub fn boxq(&self, lx: f32, lz: f32, hx: f32, hz: f32) -> Vec<u32> {
        let c = |v: f32, o: f32, n: i32| (((v - o) / self.cell).floor() as i32).clamp(0, n - 1);
        let (ix0, ix1, iz0, iz1) = (
            c(lx, self.x0, self.nx),
            c(hx, self.x0, self.nx),
            c(lz, self.z0, self.nz),
            c(hz, self.z0, self.nz),
        );
        let mut out = Vec::new();
        for z in iz0..=iz1 {
            for x in ix0..=ix1 {
                let k = z as usize * self.nx as usize + x as usize;
                out.extend_from_slice(&self.items[self.start[k] as usize..self.start[k + 1] as usize]);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}
