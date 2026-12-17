//! A particle effect run as the engine runs it (PAPI of xrRender/particle_core): the compiled actions in their order
//! on every 33 ms step, the same domain generators, then sprites built as CParticleEffect::UpdateCache builds them.
//! The same rules as suu/core/particles_sim.py (the fallback); the actions arrive packed by particles_sim.pack().

use crate::rng::Rng;
use std::f32::consts::TAU;

pub const STEP: f32 = 0.033;
const SINGLE_SIZE: u32 = 1 << 29;
const SILENT: u32 = 1 << 30;
const D_FRAMED: u32 = 1 << 10;
const D_ANIMATED: u32 = 1 << 11;
const D_RANDOM_FRAME: u32 = 1 << 12;
const D_RANDOM_PLAYBACK: u32 = 1 << 13;
const D_TIME_LIMIT: u32 = 1 << 14;
const D_ALIGN_PATH: u32 = 1 << 15;
const D_VEL_SCALE: u32 = 1 << 18;
const D_FACE_ALIGN: u32 = 1 << 21;

type V3 = [f32; 3];

#[inline]
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn mul(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn len(a: V3) -> f32 {
    dot(a, a).sqrt()
}
#[inline]
fn norm(a: V3) -> V3 {
    let l = len(a);
    if l > 1e-9 {
        mul(a, 1.0 / l)
    } else {
        a
    }
}

/// pDomain
#[derive(Clone, Copy, Default)]
pub struct Domain {
    t: u32,
    p1: V3,
    p2: V3,
    u: V3,
    v: V3,
    r1: f32,
    r2: f32,
}

impl Domain {
    fn read(p: &[f32]) -> Domain {
        Domain {
            t: p[0] as u32,
            p1: [p[1], p[2], p[3]],
            p2: [p[4], p[5], p[6]],
            u: [p[7], p[8], p[9]],
            v: [p[10], p[11], p[12]],
            r1: p[13],
            r2: p[14],
        }
    }

    fn generate(&self, r: &mut Rng) -> V3 {
        match self.t {
            0 | 3 => self.p1,
            1 => add(self.p1, mul(self.p2, r.f())),
            4 => [
                r.range(self.p1[0], self.p2[0]),
                r.range(self.p1[1], self.p2[1]),
                r.range(self.p1[2], self.p2[2]),
            ],
            2 => {
                let (mut a, mut b) = (r.f(), r.f());
                if a + b >= 1.0 {
                    a = 1.0 - a;
                    b = 1.0 - b;
                }
                add(self.p1, add(mul(self.u, a), mul(self.v, b)))
            }
            10 => add(self.p1, add(mul(self.u, r.f()), mul(self.v, r.f()))),
            5 => {
                let q = norm([r.f() - 0.5, r.f() - 0.5, r.f() - 0.5]);
                let rad = if self.r1 == self.r2 {
                    self.r1
                } else {
                    self.r2 + r.f() * (self.r1 - self.r2)
                };
                add(self.p1, mul(q, rad))
            }
            6 | 7 => {
                let dist = r.f();
                let th = r.f() * TAU;
                let rad = self.r2 + r.f() * (self.r1 - self.r2);
                let (mut x, mut y) = (rad * th.cos(), rad * th.sin());
                if self.t == 7 {
                    x *= dist;
                    y *= dist;
                }
                add(add(self.p1, mul(self.p2, dist)), add(mul(self.u, x), mul(self.v, y)))
            }
            8 => {
                let s = self.r1.abs();
                [
                    self.p1[0] + r.normal(s),
                    self.p1[1] + r.normal(s),
                    self.p1[2] + r.normal(s),
                ]
            }
            9 => {
                let th = r.f() * TAU;
                let rad = self.r2 + r.f() * (self.r1 - self.r2);
                add(self.p1, add(mul(self.u, rad * th.cos()), mul(self.v, rad * th.sin())))
            }
            _ => [0.0; 3],
        }
    }

    fn within(&self, p: V3) -> bool {
        match self.t {
            4 => (0..3).all(|i| p[i] >= self.p1[i].min(self.p2[i]) && p[i] <= self.p1[i].max(self.p2[i])),
            5 => {
                let r = len(sub(p, self.p1));
                r <= self.r1 && r >= self.r2
            }
            3 => dot(sub(p, self.p1), self.p2) < 0.0,
            8 => len(sub(p, self.p1)) <= self.r1.abs() * 3.0,
            _ => false,
        }
    }
}

pub enum Action {
    Source {
        flags: u32,
        position: Domain,
        velocity: Domain,
        rot: Domain,
        _rot_vel: Domain,
        size: Domain,
        color: Domain,
        _align: bool,
        random_alpha: bool,
        alpha: f32,
        alpha2: f32,
        rate: f32,
        age: f32,
        age_sigma: f32,
        parent_vel: V3,
    },
    Move,
    Gravity(V3),
    KillOld {
        age_limit: f32,
        kill_less_than: bool,
    },
    TargetColor {
        color: [f32; 4],
        scale: f32,
        from: f32,
        to: f32,
    },
    TargetSize {
        size: V3,
        scale: V3,
    },
    TargetRotate {
        rot: f32,
        scale: f32,
    },
    TargetVelocity {
        vel: V3,
        scale: f32,
    },
    RandomVelocity(Domain),
    RandomAccel(Domain),
    RandomDisplace(Domain),
    Damping {
        damping: V3,
        vlow: f32,
        vhigh: f32,
    },
    SpeedLimit {
        min: f32,
        max: f32,
    },
    OrbitPoint {
        center: V3,
        mag: f32,
        eps: f32,
        maxr: f32,
    },
    Scatter {
        center: V3,
        mag: f32,
        eps: f32,
        maxr: f32,
    },
    Jet {
        center: V3,
        acc: Domain,
        mag: f32,
        eps: f32,
        maxr: f32,
    },
    Vortex {
        center: V3,
        axis: V3,
        mag: f32,
        eps: f32,
        maxr: f32,
    },
    Explosion {
        center: V3,
        velocity: f32,
        mag: f32,
        stdev: f32,
        age: f32,
        eps: f32,
    },
    Turbulence {
        freq: f32,
        mag: f32,
        offset: V3,
        age: f32,
    },
    Sink {
        inside: bool,
        d: Domain,
    },
    SinkVelocity {
        inside: bool,
        d: Domain,
    },
    BouncePlane {
        p1: V3,
        n: V3,
        omf: f32,
        res: f32,
    },
    Skip,
}

impl Action {
    /// (action id, flags, packed parameters) -> Action; see particles_sim.pack()
    pub fn read(id: u32, flags: u32, p: &[f32]) -> Action {
        let v3 = |i: usize| [p[i], p[i + 1], p[i + 2]];
        let d = |i: usize| Domain::read(&p[i..i + 15]);
        match id {
            21 => Action::Source {
                flags,
                position: d(0),
                velocity: d(15),
                rot: d(30),
                _rot_vel: d(45),
                size: d(60),
                color: d(75),
                _align: p[90] != 0.0,
                random_alpha: p[91] != 0.0,
                alpha: p[92],
                alpha2: p[93],
                rate: p[94],
                age: p[95],
                age_sigma: p[96],
                parent_vel: v3(97),
            },
            12 => Action::Move,
            8 => Action::Gravity(v3(0)),
            10 => Action::KillOld {
                age_limit: p[0],
                kill_less_than: p[1] != 0.0,
            },
            23 => Action::TargetColor {
                color: [p[0], p[1], p[2], p[3]],
                scale: p[4],
                from: p[5],
                to: p[6],
            },
            24 => Action::TargetSize {
                size: v3(0),
                scale: v3(3),
            },
            25 | 26 => Action::TargetRotate {
                rot: p[0].abs(),
                scale: p[3],
            },
            27 | 28 => Action::TargetVelocity {
                vel: v3(0),
                scale: p[3],
            },
            17 => Action::RandomVelocity(d(0)),
            15 => Action::RandomAccel(d(0)),
            16 => Action::RandomDisplace(d(0)),
            4 => Action::Damping {
                damping: v3(0),
                vlow: p[3],
                vhigh: p[4],
            },
            22 => Action::SpeedLimit { min: p[0], max: p[1] },
            14 => Action::OrbitPoint {
                center: v3(0),
                mag: p[3],
                eps: p[4],
                maxr: p[5],
            },
            31 => Action::Scatter {
                center: v3(0),
                mag: p[3],
                eps: p[4],
                maxr: p[5],
            },
            9 => Action::Jet {
                center: v3(0),
                acc: d(3),
                mag: p[18],
                eps: p[19],
                maxr: p[20],
            },
            29 => Action::Vortex {
                center: v3(0),
                axis: v3(3),
                mag: p[6],
                eps: p[7],
                maxr: p[8],
            },
            5 => Action::Explosion {
                center: v3(0),
                velocity: p[3],
                mag: p[4],
                stdev: p[5],
                age: p[6],
                eps: p[7],
            },
            30 => Action::Turbulence {
                freq: p[0],
                mag: p[2],
                offset: v3(4),
                age: 0.0,
            },
            19 => Action::Sink {
                inside: p[0] != 0.0,
                d: d(1),
            },
            20 => Action::SinkVelocity {
                inside: p[0] != 0.0,
                d: d(1),
            },
            1 if p[0] as u32 == 3 => Action::BouncePlane {
                p1: v3(1),
                n: v3(4),
                omf: p[15],
                res: p[16],
            },
            _ => Action::Skip,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct P {
    pos: V3,
    vel: V3,
    size: V3,
    rot: f32,
    col: [f32; 4],
    age: f32,
    frame: f32,
    ccw: bool,
}

pub struct Frame {
    pub count: i32,
    pub dim_x: i32,
    pub speed: f32,
    pub tex: [f32; 2],
}

pub struct Effect {
    pub flags: u32,
    cap: usize,
    pub time_limit: f32,
    frame: Option<Frame>,
    vel_scale: Option<[f32; 2]>,
    actions: Vec<Action>,
    p: Vec<P>,
    rng: Rng,
    pub emitting: bool,
    elapsed: f32,
    acc: f32,
}

impl Effect {
    pub fn new(
        flags: u32, max_particles: u32, time_limit: f32, frame: Option<Frame>, vel_scale: Option<[f32; 2]>,
        actions: Vec<Action>, seed: u64,
    ) -> Effect {
        let cap = if max_particles == 0 {
            1000
        } else {
            (max_particles as usize).min(20000)
        };
        Effect {
            flags,
            cap,
            time_limit,
            frame,
            vel_scale,
            actions,
            p: Vec::with_capacity(cap),
            rng: Rng::new(seed),
            emitting: true,
            elapsed: time_limit,
            acc: 0.0,
        }
    }

    pub fn n(&self) -> usize {
        self.p.len()
    }

    pub fn positions(&self) -> Vec<f32> {
        self.p.iter().flat_map(|q| q.pos).collect()
    }

    pub fn advance(&mut self, seconds: f32) {
        self.acc += seconds;
        let steps = (self.acc / STEP).floor();
        self.acc -= steps * STEP;
        for _ in 0..(steps as usize).min(3) {
            self.step(STEP);
        }
    }

    pub fn step(&mut self, dt: f32) {
        if self.flags & D_TIME_LIMIT != 0 && self.emitting && self.time_limit > 0.0 {
            self.elapsed -= dt;
            if self.elapsed < 0.0 {
                self.emitting = false;
            }
        }
        let mut tm_max = if self.time_limit > 0.0 { self.time_limit } else { 1.0 };
        let (fr_count, rand_frame, rand_play) = match &self.frame {
            Some(f) => (
                f.count.max(1),
                self.flags & D_RANDOM_FRAME != 0,
                self.flags & D_ANIMATED != 0 && self.flags & D_RANDOM_PLAYBACK != 0,
            ),
            None => (1, false, false),
        };
        let rng = &mut self.rng;
        let ps = &mut self.p;
        for a in self.actions.iter_mut() {
            match a {
                Action::Source {
                    flags,
                    position,
                    velocity,
                    rot,
                    _rot_vel: _,
                    size,
                    color,
                    _align: _,
                    random_alpha,
                    alpha,
                    alpha2,
                    rate,
                    age,
                    age_sigma,
                    parent_vel,
                } => {
                    if !self.emitting || *flags & SILENT != 0 {
                        continue;
                    }
                    let r = *rate * dt;
                    let mut k = r.floor() as usize + usize::from(rng.f() < r - r.floor());
                    k = k.min(self.cap.saturating_sub(ps.len()));
                    for _ in 0..k {
                        let pos = position.generate(rng);
                        let mut sz = size.generate(rng);
                        if *flags & SINGLE_SIZE != 0 {
                            sz = [sz[0]; 3];
                        }
                        let rt = rot.generate(rng)[0];
                        let vel = add(velocity.generate(rng), *parent_vel);
                        let c = color.generate(rng);
                        let al = if *random_alpha {
                            *alpha + (*alpha2 - *alpha) * rng.f()
                        } else {
                            *alpha
                        };
                        let ag = (*age + rng.normal(*age_sigma)).max(0.0);
                        let frame = if rand_frame {
                            rng.below(fr_count as u32 * 255) as f32
                        } else {
                            0.0
                        };
                        let ccw = rand_play && rng.below(2) == 1;
                        ps.push(P {
                            pos,
                            vel,
                            size: sz,
                            rot: rt,
                            col: [c[0], c[1], c[2], al],
                            age: ag,
                            frame,
                            ccw,
                        });
                    }
                }
                _ if ps.is_empty() => {}
                Action::Move => {
                    for q in ps.iter_mut() {
                        q.age += dt;
                        q.pos = add(q.pos, mul(q.vel, dt));
                    }
                }
                Action::Gravity(d) => {
                    let g = mul(*d, dt);
                    ps.iter_mut().for_each(|q| q.vel = add(q.vel, g));
                }
                Action::KillOld {
                    age_limit,
                    kill_less_than,
                } => {
                    tm_max = *age_limit;
                    let (lim, less) = (*age_limit, *kill_less_than);
                    ps.retain(|q| (q.age < lim) != less);
                }
                Action::TargetColor { color, scale, from, to } => {
                    let s = *scale * dt;
                    let (lo, hi) = (*from * tm_max, *to * tm_max);
                    for q in ps.iter_mut() {
                        if q.age >= lo && q.age <= hi {
                            for (c, t) in q.col.iter_mut().zip(color.iter()) {
                                *c += (t - *c) * s;
                            }
                        }
                    }
                }
                Action::TargetSize { size, scale } => {
                    for q in ps.iter_mut() {
                        for i in 0..3 {
                            q.size[i] += (size[i] - q.size[i]) * scale[i] * dt;
                        }
                    }
                }
                Action::TargetRotate { rot, scale } => {
                    let s = *scale * dt;
                    for q in ps.iter_mut() {
                        let sign = if q.rot >= 0.0 { s } else { -s };
                        q.rot += (*rot - q.rot.abs()) * sign;
                    }
                }
                Action::TargetVelocity { vel, scale } => {
                    let s = *scale * dt;
                    ps.iter_mut().for_each(|q| q.vel = add(q.vel, mul(sub(*vel, q.vel), s)));
                }
                Action::RandomVelocity(d) => ps.iter_mut().for_each(|q| q.vel = d.generate(rng)),
                Action::RandomAccel(d) => ps.iter_mut().for_each(|q| q.vel = add(q.vel, mul(d.generate(rng), dt))),
                Action::RandomDisplace(d) => ps.iter_mut().for_each(|q| q.pos = add(q.pos, mul(d.generate(rng), dt))),
                Action::Damping { damping, vlow, vhigh } => {
                    let sc = [
                        1.0 - (1.0 - damping[0]) * dt,
                        1.0 - (1.0 - damping[1]) * dt,
                        1.0 - (1.0 - damping[2]) * dt,
                    ];
                    for q in ps.iter_mut() {
                        let v2 = dot(q.vel, q.vel);
                        if v2 >= *vlow && v2 <= *vhigh {
                            q.vel = [q.vel[0] * sc[0], q.vel[1] * sc[1], q.vel[2] * sc[2]];
                        }
                    }
                }
                Action::SpeedLimit { min, max } => {
                    for q in ps.iter_mut() {
                        let s = len(q.vel);
                        if s > 1e-9 {
                            q.vel = mul(q.vel, s.clamp(*min, *max) / s);
                        }
                    }
                }
                Action::OrbitPoint { center, mag, eps, maxr } => {
                    let md = *mag * dt;
                    let mr2 = *maxr * *maxr;
                    for q in ps.iter_mut() {
                        let d = sub(*center, q.pos);
                        let r2 = dot(d, d);
                        if *maxr >= 1e30 || r2 < mr2 {
                            q.vel = add(q.vel, mul(d, md / (r2.sqrt() + (r2 + *eps))));
                        }
                    }
                }
                Action::Scatter { center, mag, eps, maxr } => {
                    let md = *mag * dt;
                    let mr2 = *maxr * *maxr;
                    for q in ps.iter_mut() {
                        let d = sub(q.pos, *center);
                        let r2 = dot(d, d);
                        if (*maxr >= 1e30 || r2 < mr2) && r2 > 0.0 {
                            q.vel = add(q.vel, mul(d, md / (r2.sqrt() * (r2 + *eps))));
                        }
                    }
                }
                Action::Jet {
                    center,
                    acc,
                    mag,
                    eps,
                    maxr,
                } => {
                    let md = *mag * dt;
                    let mr2 = *maxr * *maxr;
                    for q in ps.iter_mut() {
                        let d = sub(q.pos, *center);
                        let r2 = dot(d, d);
                        if *maxr >= 1e30 || r2 < mr2 {
                            q.vel = add(q.vel, mul(acc.generate(rng), md / (r2 + *eps)));
                        }
                    }
                }
                Action::Vortex {
                    center,
                    axis,
                    mag,
                    eps,
                    maxr,
                } => {
                    let mr2 = *maxr * *maxr;
                    for q in ps.iter_mut() {
                        let off = sub(q.pos, *center);
                        let r2 = dot(off, off);
                        if r2 > mr2 || r2 < 1e-12 {
                            continue;
                        }
                        let r = r2.sqrt();
                        let on = mul(off, 1.0 / r);
                        let w = mul(*axis, dot(on, *axis));
                        let u = sub(on, w);
                        let v = cross(*axis, u);
                        let th = *mag * dt / (r2 + *eps);
                        let (s, c) = th.sin_cos();
                        q.pos = add(*center, mul(add(w, add(mul(u, c), mul(v, s))), r));
                    }
                }
                Action::Explosion {
                    center,
                    velocity,
                    mag,
                    stdev,
                    age,
                    eps,
                } => {
                    let radius = *velocity * *age;
                    let inv = 1.0 / stdev.max(1e-6);
                    for q in ps.iter_mut() {
                        let d = sub(q.pos, *center);
                        let d2 = dot(d, d);
                        let dist = d2.sqrt();
                        let gd = ((radius - dist).powi(2) * (-0.5 * inv * inv)).exp() * (0.398_942_3 * inv);
                        q.vel = add(q.vel, mul(d, gd * *mag * dt / ((dist + 1e-4) * (d2 + *eps))));
                    }
                    *age += dt;
                }
                Action::Turbulence { freq, mag, offset, age } => {
                    *age += dt;
                    let f = *freq;
                    for q in ps.iter_mut() {
                        let pv = add(q.pos, mul(*offset, *age));
                        let g = mul(
                            [
                                (pv[1] * f * 2.1 + pv[2] * f * 1.3).sin(),
                                (pv[2] * f * 1.7 + pv[0] * f * 2.3).sin(),
                                (pv[0] * f * 1.9 + pv[1] * f * 1.1).sin(),
                            ],
                            *mag * 0.1,
                        );
                        let sp = len(q.vel);
                        let v = add(q.vel, g);
                        let l = len(v).max(1e-9);
                        q.vel = mul(v, sp / l);
                    }
                }
                Action::Sink { inside, d } => {
                    let k = *inside;
                    ps.retain(|q| d.within(q.pos) != k);
                }
                Action::SinkVelocity { inside, d } => {
                    let k = *inside;
                    ps.retain(|q| d.within(q.vel) != k);
                }
                Action::BouncePlane { p1, n, omf, res } => {
                    for q in ps.iter_mut() {
                        let nxt = add(q.pos, mul(q.vel, dt));
                        if dot(sub(q.pos, *p1), *n) >= 0.0 && dot(sub(nxt, *p1), *n) < 0.0 {
                            let vn = mul(*n, dot(q.vel, *n));
                            q.vel = sub(mul(sub(q.vel, vn), *omf), mul(vn, *res));
                        }
                    }
                }
                Action::Skip => {}
            }
        }
        if let Some(fr) = &self.frame {
            if self.flags & D_FRAMED != 0 && self.flags & D_ANIMATED != 0 {
                let cnt = fr.count.max(1) as f32;
                for q in ps.iter_mut() {
                    let mut f = q.frame / 255.0 + if q.ccw { -1.0 } else { 1.0 } * fr.speed * dt;
                    if f > cnt {
                        f -= cnt;
                    }
                    if f < 0.0 {
                        f += cnt;
                    }
                    q.frame = (f * 255.0).floor();
                }
            }
        }
    }

    pub fn alive(&self) -> bool {
        self.emitting || !self.p.is_empty()
    }

    /// Triangles of the sprites, 6 vertices x (pos 3, uv 2, colour 4). Camera axes in world space; `m` places the
    /// effect (row vectors: world = local * R + t), `eye` set sorts back to front; `whole` maps every sprite to the
    /// whole texture (no texture: a soft spot in its place).
    pub fn triangles(
        &self, right: V3, up: V3, fwd: V3, m: Option<[f32; 16]>, eye: Option<V3>, whole: bool,
    ) -> Vec<f32> {
        let n = self.p.len();
        let mut out = Vec::with_capacity(n * 54);
        if n == 0 {
            return out;
        }
        // camera axes in the effect's own space
        let (rn, t, rows) = match m {
            Some(m) => {
                let rows = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]];
                let rn = [norm(rows[0]), norm(rows[1]), norm(rows[2])];
                (rn, [m[12], m[13], m[14]], Some(rows))
            }
            None => ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3], None),
        };
        let loc = |v: V3| [dot(v, rn[0]), dot(v, rn[1]), dot(v, rn[2])];
        let (cr, cu, cf) = (loc(right), loc(up), loc(fwd));
        let world = |p: V3| match rows {
            Some(r) => add(add(add(mul(r[0], p[0]), mul(r[1], p[1])), mul(r[2], p[2])), t),
            None => p,
        };
        let mut order: Vec<usize> = (0..n).collect();
        if let Some(e) = eye {
            let depth: Vec<f32> = self.p.iter().map(|q| dot(sub(world(q.pos), e), fwd)).collect();
            order.sort_by(|&a, &b| depth[b].partial_cmp(&depth[a]).unwrap_or(std::cmp::Ordering::Equal));
        }
        let fl = self.flags;
        for &i in &order {
            let q = &self.p[i];
            let mut vs = [q.size[0].clamp(0.0, 1000.0) * 0.5, q.size[1].clamp(0.0, 1000.0) * 0.5];
            let sp = len(q.vel);
            if fl & D_VEL_SCALE != 0 {
                if let Some(s) = self.vel_scale {
                    vs[0] += sp * s[0];
                    vs[1] += sp * s[1];
                }
            }
            let (tv, rv) = if fl & D_ALIGN_PATH != 0 {
                let d = if sp >= 1e-4 {
                    mul(q.vel, 1.0 / sp)
                } else {
                    [0.0, 1.0, 0.0]
                };
                if fl & D_FACE_ALIGN != 0 {
                    let mut j = [0.0, 1.0, 0.0];
                    if dot(j, d).abs() > 0.99 {
                        j = [0.0, 0.0, 1.0];
                    }
                    let ii = norm(cross(j, d));
                    (cross(d, ii), ii)
                } else {
                    (d, norm(cross(d, cf)))
                }
            } else {
                (cu, cr)
            };
            let (sa, ca) = q.rot.sin_cos();
            let vr = add(mul(tv, vs[0] * sa), mul(rv, vs[0] * ca));
            let vt = sub(mul(tv, vs[1] * ca), mul(rv, vs[1] * sa));
            let (a, b) = (sub(vt, vr), add(vt, vr));
            let corners = [sub(q.pos, b), add(q.pos, a), sub(q.pos, a), add(q.pos, b)];
            let (mut lt, mut rb) = ([0.0f32, 0.0], [1.0f32, 1.0]);
            if !whole && fl & D_FRAMED != 0 {
                if let Some(f) = &self.frame {
                    let fi = (q.frame / 255.0).floor() as i32;
                    let dim = f.dim_x.max(1);
                    lt = [(fi % dim) as f32 * f.tex[0], (fi / dim) as f32 * f.tex[1]];
                    rb = [lt[0] + f.tex[0], lt[1] + f.tex[1]];
                }
            }
            let uv = [[lt[0], rb[1]], lt, rb, [rb[0], lt[1]]];
            let c = [
                q.col[0].clamp(0.0, 1.0),
                q.col[1].clamp(0.0, 1.0),
                q.col[2].clamp(0.0, 1.0),
                q.col[3].clamp(0.0, 1.0),
            ];
            for k in [0usize, 1, 2, 2, 1, 3] {
                let p = world(corners[k]);
                out.extend_from_slice(&[p[0], p[1], p[2], uv[k][0], uv[k][1], c[0], c[1], c[2], c[3]]);
            }
        }
        out
    }
}
