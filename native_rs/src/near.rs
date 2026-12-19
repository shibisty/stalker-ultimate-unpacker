//! The nearest original point (suu/core/static_carry.py Carry.at): points binned in a hash grid of `cell`, a query
//! looks at the 27 cells around it and takes the nearest point within `cell` whose normal is within `min_dot`.

use rayon::prelude::*;
use std::collections::HashMap;

pub struct Near {
    pos: Vec<[f32; 3]>,
    nor: Vec<[f32; 3]>,
    cell: f32,
    grid: HashMap<(i32, i32, i32), Vec<u32>>,
}

impl Near {
    pub fn new(pos: &[f32], nor: &[f32], cell: f32) -> Near {
        let n = pos.len() / 3;
        let mut grid: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::new();
        let mut p = Vec::with_capacity(n);
        let mut q = Vec::with_capacity(n);
        for i in 0..n {
            let v = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
            let k = (
                (v[0] / cell).floor() as i32,
                (v[1] / cell).floor() as i32,
                (v[2] / cell).floor() as i32,
            );
            grid.entry(k).or_default().push(i as u32);
            p.push(v);
            q.push([nor[i * 3], nor[i * 3 + 1], nor[i * 3 + 2]]);
        }
        Near {
            pos: p,
            nor: q,
            cell,
            grid,
        }
    }

    /// For each query point: the index of the nearest point within `cell` facing the same way, or -1.
    pub fn find(&self, p: &[f32], n: &[f32], min_dot: f32) -> Vec<i32> {
        let c = self.cell;
        (0..p.len() / 3)
            .into_par_iter()
            .with_min_len(1024)
            .map(|i| {
                let v = [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]];
                let nv = [n[i * 3], n[i * 3 + 1], n[i * 3 + 2]];
                let k = (
                    (v[0] / c).floor() as i32,
                    (v[1] / c).floor() as i32,
                    (v[2] / c).floor() as i32,
                );
                let mut best = c * c;
                let mut bi = -1i32;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(list) = self.grid.get(&(k.0 + dx, k.1 + dy, k.2 + dz)) {
                                for &j in list {
                                    let q = &self.pos[j as usize];
                                    let d2 = (q[0] - v[0]).powi(2) + (q[1] - v[1]).powi(2) + (q[2] - v[2]).powi(2);
                                    if d2 >= best {
                                        continue;
                                    }
                                    let m = &self.nor[j as usize];
                                    if m[0] * nv[0] + m[1] * nv[1] + m[2] * nv[2] > min_dot {
                                        best = d2;
                                        bi = j as i32;
                                    }
                                }
                            }
                        }
                    }
                }
                bi
            })
            .collect()
    }
}
