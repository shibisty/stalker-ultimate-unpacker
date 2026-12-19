//! Shadow rays for the lighting compiler (xrLC's rayTrace / getLastRP_Scale): a bounding volume hierarchy over the
//! level's shadow-casting faces, built by binned SAH, and LightPoint (xrDeflectorLight.cpp) for many points at once.
//!
//! Each face carries how much light passes it: 0 for an opaque one, the texture's mean of 1 - (a/255)^2 for a
//! see-through one. A ray multiplies them over every face it crosses (as getLastRP_Scale does) and stops at the
//! first opaque one - one traversal, any order, no second pass for the see-through layers.
//!
//! The 2D column grid (geo.rs) walks every column a ray crosses; long sun and sky rays over an open level crossed
//! thousands. Here a ray only visits boxes it enters.

use rayon::prelude::*;

const BINS: usize = 16;
const LEAF: usize = 4;

#[derive(Clone, Copy)]
struct Node {
    lo: [f32; 3],
    hi: [f32; 3],
    // inner: left child = this + 1, right child = `idx`; leaf: faces [idx, idx + n)
    idx: u32,
    n: u32, // leaf: number of faces; inner: 0
}

pub struct Bvh {
    nodes: Vec<Node>,
    // per face, in tree order: corner a, edge b - a, edge c - a, then how much passes (0 = opaque)
    tri: Vec<[f32; 10]>, // a, b - a, c - a, how much passes - one cache line fetch per face
}

#[derive(Clone, Copy)]
struct Bx {
    lo: [f32; 3],
    hi: [f32; 3],
}

impl Bx {
    fn empty() -> Bx {
        Bx {
            lo: [f32::INFINITY; 3],
            hi: [f32::NEG_INFINITY; 3],
        }
    }
    fn grow(&mut self, b: &Bx) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(b.lo[k]);
            self.hi[k] = self.hi[k].max(b.hi[k]);
        }
    }
    fn grow_p(&mut self, p: &[f32; 3]) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(p[k]);
            self.hi[k] = self.hi[k].max(p[k]);
        }
    }
    fn area(&self) -> f32 {
        let e = [
            self.hi[0] - self.lo[0],
            self.hi[1] - self.lo[1],
            self.hi[2] - self.lo[2],
        ];
        if e[0] < 0.0 {
            return 0.0;
        }
        2.0 * (e[0] * e[1] + e[1] * e[2] + e[2] * e[0])
    }
}

impl Bvh {
    /// v: corners (n_faces * 9: a b c), pass: per face.
    pub fn new(v: &[f32], pass: &[f32]) -> Bvh {
        let nt = pass.len();
        let boxes: Vec<Bx> = (0..nt)
            .map(|i| {
                let mut b = Bx::empty();
                for k in 0..3 {
                    b.grow_p(&[v[i * 9 + k * 3], v[i * 9 + k * 3 + 1], v[i * 9 + k * 3 + 2]]);
                }
                b
            })
            .collect();
        let cent: Vec<[f32; 3]> = boxes
            .iter()
            .map(|b| {
                [
                    (b.lo[0] + b.hi[0]) * 0.5,
                    (b.lo[1] + b.hi[1]) * 0.5,
                    (b.lo[2] + b.hi[2]) * 0.5,
                ]
            })
            .collect();
        let mut ids: Vec<u32> = (0..nt as u32).collect();
        let mut nodes = Vec::with_capacity(2 * nt / LEAF + 1);
        if nt > 0 {
            build(&mut nodes, &mut ids, 0, &boxes, &cent);
        }
        let tri = ids
            .iter()
            .map(|&i| {
                let i = i as usize * 9;
                let a = [v[i], v[i + 1], v[i + 2]];
                let k = i / 9;
                [
                    a[0],
                    a[1],
                    a[2],
                    v[i + 3] - a[0],
                    v[i + 4] - a[1],
                    v[i + 5] - a[2],
                    v[i + 6] - a[0],
                    v[i + 7] - a[1],
                    v[i + 8] - a[2],
                    pass[k],
                ]
            })
            .collect();
        Bvh { nodes, tri }
    }

    /// How much of the light passes from o along d for t in (0, tmax) (t in units of |d|): 1 - nothing in the way,
    /// 0 - an opaque face.
    pub fn transmit(&self, o: [f32; 3], d: [f32; 3], tmax: f32) -> f32 {
        self.walk(o, d, tmax, &mut [0u64; 2])
    }

    /// transmit, counting boxes entered and faces tested (st[0], st[1])
    pub fn walk(&self, o: [f32; 3], d: [f32; 3], tmax: f32, st: &mut [u64; 2]) -> f32 {
        if self.nodes.is_empty() {
            return 1.0;
        }
        let inv = [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
        if slab(&self.nodes[0], o, inv, tmax).is_none() {
            return 1.0;
        }
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        let mut scale = 1.0f32;
        let mut seen = [0.0f32; 16];
        let mut ns = 0usize;
        while sp > 0 {
            sp -= 1;
            let ni = stack[sp] as usize;
            let nd = &self.nodes[ni];
            st[0] += 1;
            if nd.n > 0 {
                st[1] += nd.n as u64;
                for f in nd.idx as usize..(nd.idx + nd.n) as usize {
                    if let Some(t) = hit_t(&self.tri[f], o, d, tmax) {
                        let p = self.tri[f][9];
                        if p <= 0.0 {
                            return 0.0;
                        }
                        // the same crossing twice - an edge two faces share, a face lying twice - passes once
                        if seen[..ns].iter().any(|&u| (u - t).abs() <= 1e-6 * (1.0 + t)) {
                            continue;
                        }
                        if ns < seen.len() {
                            seen[ns] = t;
                            ns += 1;
                        }
                        scale *= p;
                        if scale < 1e-3 {
                            return 0.0;
                        }
                    }
                }
                continue;
            }
            let (l, r) = (ni + 1, nd.idx as usize);
            let tl = slab(&self.nodes[l], o, inv, tmax);
            let tr = slab(&self.nodes[r], o, inv, tmax);
            match (tl, tr) {
                (Some(a), Some(b)) => {
                    if sp + 2 > stack.len() {
                        continue;
                    }
                    let (near, far) = if a <= b { (l, r) } else { (r, l) };
                    stack[sp] = far as u32;
                    stack[sp + 1] = near as u32;
                    sp += 2;
                }
                (Some(_), None) => {
                    stack[sp] = l as u32;
                    sp += 1;
                }
                (None, Some(_)) => {
                    stack[sp] = r as u32;
                    sp += 1;
                }
                _ => {}
            }
        }
        scale
    }

    /// The tree as flat arrays for the GPU (suu/core/cuda_light.py): per node lo xyz, hi xyz (f32 bits), idx, n;
    /// per face its 10 floats.
    pub fn raw(&self) -> (Vec<u32>, Vec<f32>) {
        let mut nodes = Vec::with_capacity(self.nodes.len() * 8);
        for nd in &self.nodes {
            nodes.extend(nd.lo.iter().chain(nd.hi.iter()).map(|x| x.to_bits()));
            nodes.push(nd.idx);
            nodes.push(nd.n);
        }
        (nodes, self.tri.iter().flatten().copied().collect())
    }

    pub fn stats(&self, o: &[f32], d: &[f32], tmax: &[f32]) -> [u64; 2] {
        let mut st = [0u64; 2];
        for i in 0..tmax.len() {
            self.walk(
                [o[i * 3], o[i * 3 + 1], o[i * 3 + 2]],
                [d[i * 3], d[i * 3 + 1], d[i * 3 + 2]],
                tmax[i],
                &mut st,
            );
        }
        st
    }
}

/// Where the ray enters the box (t, clipped to 0), or None if it misses it within tmax.
#[inline]
fn slab(nd: &Node, o: [f32; 3], inv: [f32; 3], tmax: f32) -> Option<f32> {
    let mut t0 = 0.0f32;
    let mut t1 = tmax;
    for k in 0..3 {
        let a = (nd.lo[k] - o[k]) * inv[k];
        let b = (nd.hi[k] - o[k]) * inv[k];
        let (a, b) = if a < b { (a, b) } else { (b, a) };
        // NaN (0 * inf on a face of the box) keeps the old bounds
        if a > t0 {
            t0 = a;
        }
        if b < t1 {
            t1 = b;
        }
    }
    if t0 <= t1 {
        Some(t0)
    } else {
        None
    }
}

#[inline]
fn hit_t(t: &[f32; 10], o: [f32; 3], d: [f32; 3], tmax: f32) -> Option<f32> {
    let (e1, e2) = ([t[3], t[4], t[5]], [t[6], t[7], t[8]]);
    let pv = [
        d[1] * e2[2] - d[2] * e2[1],
        d[2] * e2[0] - d[0] * e2[2],
        d[0] * e2[1] - d[1] * e2[0],
    ];
    let det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let s = [o[0] - t[0], o[1] - t[1], o[2] - t[2]];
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
    let tt = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
    if tt > 0.0 && tt < tmax {
        Some(tt)
    } else {
        None
    }
}

fn build(nodes: &mut Vec<Node>, ids: &mut [u32], first: u32, boxes: &[Bx], cent: &[[f32; 3]]) -> usize {
    let me = nodes.len();
    let mut bb = Bx::empty();
    let mut cb = Bx::empty();
    for &i in ids.iter() {
        bb.grow(&boxes[i as usize]);
        cb.grow_p(&cent[i as usize]);
    }
    nodes.push(Node {
        lo: bb.lo,
        hi: bb.hi,
        idx: first,
        n: ids.len() as u32,
    });
    if ids.len() <= LEAF {
        return me;
    }
    // binned SAH over the widest axis of the centres
    let ext = [cb.hi[0] - cb.lo[0], cb.hi[1] - cb.lo[1], cb.hi[2] - cb.lo[2]];
    let ax = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    let mut split = ids.len() / 2;
    if ext[ax] > 1e-9 {
        let k = BINS as f32 / ext[ax] * 0.9999;
        let bin = |i: u32| (((cent[i as usize][ax] - cb.lo[ax]) * k) as usize).min(BINS - 1);
        let mut bx = [Bx::empty(); BINS];
        let mut cnt = [0usize; BINS];
        for &i in ids.iter() {
            let b = bin(i);
            bx[b].grow(&boxes[i as usize]);
            cnt[b] += 1;
        }
        let mut best = (f32::INFINITY, 0usize);
        let mut lb = Bx::empty();
        let mut lc = 0usize;
        let mut lefts = [(0.0f32, 0usize); BINS];
        for s in 0..BINS - 1 {
            lb.grow(&bx[s]);
            lc += cnt[s];
            lefts[s] = (lb.area(), lc);
        }
        let mut rb = Bx::empty();
        let mut rc = 0usize;
        for s in (1..BINS).rev() {
            rb.grow(&bx[s]);
            rc += cnt[s];
            let (la, lcn) = lefts[s - 1];
            if lcn == 0 || rc == 0 {
                continue;
            }
            let cost = la * lcn as f32 + rb.area() * rc as f32;
            if cost < best.0 {
                best = (cost, s);
            }
        }
        let leaf_cost = bb.area() * ids.len() as f32;
        if best.0 < f32::INFINITY && !(ids.len() <= 16 && best.0 >= leaf_cost) {
            let s = best.1;
            let mut i = 0;
            let mut j = ids.len();
            while i < j {
                if bin(ids[i]) < s {
                    i += 1;
                } else {
                    j -= 1;
                    ids.swap(i, j);
                }
            }
            split = i;
        } else if ids.len() <= 16 {
            return me; // splitting costs more than testing them all
        } else {
            ids.sort_unstable_by(|a, b| cent[*a as usize][ax].partial_cmp(&cent[*b as usize][ax]).unwrap());
        }
    }
    if split == 0 || split == ids.len() {
        split = ids.len() / 2;
    }
    nodes[me].n = 0;
    let (l, r) = ids.split_at_mut(split);
    build(nodes, l, first, boxes, cent);
    let ri = build(nodes, r, first + split as u32, boxes, cent);
    nodes[me].idx = ri as u32;
    me
}

/// The lights of LightPoint, flattened.
pub struct Lights<'a> {
    pub hemi: &'a [f32], // directions towards the light, 3 each
    pub hemi_energy: f32,
    pub sun: &'a [f32],
    pub sun_energy: f32,
    pub lamp_pos: &'a [f32],   // 3 each
    pub lamp_color: &'a [f32], // 3 each
    pub lamp_par: &'a [f32],   // range, a0, a1, a2, falloff (0 = SoC)
}

pub const REACH: f32 = 1000.0;
const BLOCK: usize = 64;

fn spread(mut x: u64) -> u64 {
    x &= 0x1f_ffff;
    x = (x | x << 32) & 0x1f00000000ffff;
    x = (x | x << 16) & 0x1f0000ff0000ff;
    x = (x | x << 8) & 0x100f00f00f00f00f;
    x = (x | x << 4) & 0x10c30c30c30c30c3;
    (x | x << 2) & 0x1249249249249249
}

fn morton(q: [u64; 3]) -> u64 {
    spread(q[0]) | spread(q[1]) << 1 | spread(q[2]) << 2
}

impl Bvh {
    /// LightPoint for many points: sorted along a Morton curve and taken in blocks of neighbours; inside a block
    /// one direction at a time for all of its points - rays that start close and run the same way meet the same
    /// boxes and faces, and those stay in the cache (several times faster than all directions of one point).
    pub fn light_points(&self, p: &[f32], n: &[f32], l: &Lights, what: u32, lift: f32) -> Vec<[f32; 5]> {
        let np = p.len() / 3;
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for i in 0..np {
            for k in 0..3 {
                lo[k] = lo[k].min(p[i * 3 + k]);
                hi[k] = hi[k].max(p[i * 3 + k]);
            }
        }
        let mut key: Vec<(u64, u32)> = (0..np)
            .map(|i| {
                let mut q = [0u64; 3];
                for k in 0..3 {
                    let e = (hi[k] - lo[k]).max(1e-6);
                    q[k] = (((p[i * 3 + k] - lo[k]) / e) * 2097151.0) as u64;
                }
                (morton(q), i as u32)
            })
            .collect();
        key.par_sort_unstable();
        let order: Vec<u32> = key.into_iter().map(|k| k.1).collect();
        let parts: Vec<Vec<(u32, [f32; 5])>> = order
            .par_chunks(BLOCK)
            .map(|ids| {
                let m = ids.len();
                let mut pp = Vec::with_capacity(m);
                let mut nn = Vec::with_capacity(m);
                let mut pn = Vec::with_capacity(m);
                for &i in ids {
                    let i = i as usize;
                    let v = [n[i * 3], n[i * 3 + 1], n[i * 3 + 2]];
                    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
                    let v = [v[0] / len, v[1] / len, v[2] / len];
                    let q = [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]];
                    pp.push(q);
                    nn.push(v);
                    pn.push([q[0] + v[0] * lift, q[1] + v[1] * lift, q[2] + v[2] * lift]);
                }
                let mut out = vec![[0.0f32; 5]; m];
                if what & 1 != 0 {
                    for k in 0..l.lamp_par.len() / 5 {
                        let par = &l.lamp_par[k * 5..k * 5 + 5];
                        let lp = [l.lamp_pos[k * 3], l.lamp_pos[k * 3 + 1], l.lamp_pos[k * 3 + 2]];
                        for j in 0..m {
                            let d = [lp[0] - pp[j][0], lp[1] - pp[j][1], lp[2] - pp[j][2]];
                            let sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            if sq > par[0] * par[0] {
                                continue;
                            }
                            let r = sq.sqrt().max(1e-9);
                            let dd = (d[0] * nn[j][0] + d[1] * nn[j][1] + d[2] * nn[j][2]) / r;
                            if dd <= 0.0 {
                                continue;
                            }
                            let vis = self.transmit(pn[j], d, 1.0);
                            if vis <= 0.0 {
                                continue;
                            }
                            let mut inv = 1.0 / (par[1] + par[2] * r + par[3] * r * r).max(1e-9);
                            inv -= r * par[4];
                            let a = dd * vis * inv;
                            for c in 0..3 {
                                out[j][c] += a * l.lamp_color[k * 3 + c];
                            }
                        }
                    }
                }
                for (bit, dirs, slot, energy, nudge) in [
                    (2u32, l.sun, 3usize, l.sun_energy, 0.0f32),
                    (4, l.hemi, 4, l.hemi_energy, 0.001),
                ] {
                    if what & bit == 0 {
                        continue;
                    }
                    for k in 0..dirs.len() / 3 {
                        let ld = [dirs[k * 3], dirs[k * 3 + 1], dirs[k * 3 + 2]];
                        let dv = [ld[0] * REACH, ld[1] * REACH, ld[2] * REACH];
                        for j in 0..m {
                            if ld[0] * nn[j][0] + ld[1] * nn[j][1] + ld[2] * nn[j][2] <= 0.0 {
                                continue;
                            }
                            let o = [
                                pn[j][0] + ld[0] * nudge,
                                pn[j][1] + ld[1] * nudge,
                                pn[j][2] + ld[2] * nudge,
                            ];
                            out[j][slot] += self.transmit(o, dv, 1.0);
                        }
                    }
                    for o in out.iter_mut() {
                        o[slot] *= energy;
                    }
                }
                ids.iter().copied().zip(out).collect()
            })
            .collect();
        let mut res = vec![[0.0f32; 5]; np];
        for part in parts {
            for (i, v) in part {
                res[i as usize] = v;
            }
        }
        res
    }

    pub fn transmit_many(&self, o: &[f32], d: &[f32], tmax: &[f32]) -> Vec<f32> {
        (0..tmax.len())
            .into_par_iter()
            .with_min_len(256)
            .map(|i| {
                self.transmit(
                    [o[i * 3], o[i * 3 + 1], o[i * 3 + 2]],
                    [d[i * 3], d[i * 3 + 1], d[i * 3 + 2]],
                    tmax[i],
                )
            })
            .collect()
    }
}
