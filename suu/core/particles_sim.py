"""A particle effect run as the engine runs it (PAPI of xrRender/particle_core): fixed 33 ms steps, the compiled
actions in their order, the same domain generators; then camera-facing (or path-aligned) sprites as CParticleEffect
builds them. Vectorized with numpy: a few thousand particles per effect stay cheap.

Not simulated: collision with the level, Avoid, Follow, Gravitate, MatchVelocity, OrbitLine, Restore (they need a
scene or other particles); their actions are skipped."""
import math

import numpy as np

STEP = 0.033
SINGLE_SIZE, SILENT, VERTEXB = 1 << 29, 1 << 30, 1 << 31
D_SPRITE, D_FRAMED, D_ANIMATED, D_RANDOM_FRAME, D_RANDOM_PLAYBACK, D_TIME_LIMIT = 1, 1 << 10, 1 << 11, 1 << 12, 1 << 13, 1 << 14
D_ALIGN_PATH, D_VEL_SCALE, D_WORLD_ALIGN, D_FACE_ALIGN = 1 << 15, 1 << 18, 1 << 20, 1 << 21


def _nrand(rng, sigma, n):
    if sigma == 0:
        return np.zeros(n)
    return rng.normal(0.0, abs(sigma), n)


def generate(d, n, rng):
    """pDomain::Generate for n points -> (n, 3)"""
    t = d["type"]
    p1, p2, u, v = (np.asarray(d[k], np.float64) for k in ("p1", "p2", "u", "v"))
    r1, r2 = d["r1"], d["r2"]
    if t == 0 or t == 3:                                     # point, plane
        return np.tile(p1, (n, 1))
    if t == 1:                                               # line: p2 is the vector to the other end
        return p1 + p2 * rng.random((n, 1))
    if t == 4:                                               # box
        return p1 + (p2 - p1) * rng.random((n, 3))
    if t == 2:                                               # triangle
        a, b = rng.random((n, 1)), rng.random((n, 1))
        flip = (a + b) >= 1
        a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
        return p1 + u * a + v * b
    if t == 10:                                              # rectangle
        return p1 + u * rng.random((n, 1)) + v * rng.random((n, 1))
    if t == 5:                                               # sphere shell between r2 and r1
        q = rng.random((n, 3)) - 0.5
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
        r = r1 if r1 == r2 else r2 + rng.random((n, 1)) * (r1 - r2)
        return p1 + q * r
    if t in (6, 7):                                          # cylinder, cone (p2 = axis vector to the apex)
        dist = rng.random((n, 1))
        th = rng.random((n, 1)) * 2 * math.pi
        r = r2 + rng.random((n, 1)) * (r1 - r2)
        x, y = r * np.cos(th), r * np.sin(th)
        if t == 7:
            x, y = x * dist, y * dist
        return p1 + p2 * dist + u * x + v * y
    if t == 8:                                               # gaussian blob
        return p1 + rng.normal(0.0, 1.0, (n, 3)) * abs(r1)
    if t == 9:                                               # disc
        th = rng.random((n, 1)) * 2 * math.pi
        r = r2 + rng.random((n, 1)) * (r1 - r2)
        return p1 + u * (r * np.cos(th)) + v * (r * np.sin(th))
    return np.zeros((n, 3))


def within(d, pos):
    t = d["type"]
    p1, p2 = np.asarray(d["p1"]), np.asarray(d["p2"])
    if t == 4:
        return np.all((pos >= np.minimum(p1, p2)) & (pos <= np.maximum(p1, p2)), axis=1)
    if t == 5:
        r = np.linalg.norm(pos - p1, axis=1)
        return (r <= d["r1"]) & (r >= d["r2"])
    if t == 3:                                               # plane: p2 normal, below = inside
        return (pos - p1) @ p2 < 0
    if t == 8:
        return np.linalg.norm(pos - p1, axis=1) <= abs(d["r1"]) * 3
    return np.zeros(len(pos), bool)


class Effect:
    def __init__(self, pe, seed=1):
        self.pe = pe
        self.rng = np.random.default_rng(seed)
        self.cap = max(1, min(int(pe.get("max_particles") or 0) or 1000, 20000))
        self.n = 0
        z3 = lambda: np.zeros((self.cap, 3))  # noqa: E731
        self.pos, self.posb, self.vel, self.size, self.rot, self.rotv = z3(), z3(), z3(), z3(), z3(), z3()
        self.col = np.zeros((self.cap, 4))
        self.age = np.zeros(self.cap)
        self.frame = np.zeros(self.cap)
        self.ccw = np.zeros(self.cap, bool)
        self.state = {}
        self.time = 0.0
        self.emitting = True
        self.elapsed = pe.get("time_limit", 0.0)
        self.acc = 0.0

    # ---- particle storage
    def _add(self, pos, vel, size, rot, rotv, col, age):
        k = min(len(pos), self.cap - self.n)
        if k <= 0:
            return
        s = slice(self.n, self.n + k)
        self.pos[s], self.posb[s], self.vel[s] = pos[:k], pos[:k], vel[:k]
        self.size[s], self.rot[s], self.rotv[s], self.col[s], self.age[s] = size[:k], rot[:k], rotv[:k], col[:k], age[:k]
        fr = self.pe.get("frame") or {}
        cnt = max(1, int(fr.get("count", 1) or 1))
        fl = self.pe["flags"]
        self.frame[s] = self.rng.integers(0, cnt * 255, k) if fl & D_RANDOM_FRAME else 0
        self.ccw[s] = (self.rng.integers(0, 2, k) == 1) if (fl & D_ANIMATED and fl & D_RANDOM_PLAYBACK) else False
        self.n += k

    def _keep(self, mask):
        """Keep the live particles where mask is True (order kept, as RemoveParticle swaps - close enough)."""
        k = int(mask.sum())
        for a in (self.pos, self.posb, self.vel, self.size, self.rot, self.rotv, self.col, self.age, self.frame, self.ccw):
            a[:k] = a[:self.n][mask]
        self.n = k

    def stop(self):
        self.emitting = False

    def alive(self):
        return self.emitting or self.n > 0

    # ---- one engine step
    def step(self, dt=STEP):
        pe = self.pe
        if pe["flags"] & D_TIME_LIMIT and self.emitting and pe.get("time_limit", 0) > 0:
            self.elapsed -= dt
            if self.elapsed < 0:
                self.stop()
        tm_max = pe.get("time_limit", 0.0) or 1.0
        n = self.n
        for i, a in enumerate(pe["actions"]):
            nm = a["name"]
            p = slice(0, self.n)
            if nm == "Source":
                if not self.emitting or a["flags"] & SILENT:
                    continue
                rate = a["rate"] * dt
                k = int(math.floor(rate)) + (1 if self.rng.random() < rate - math.floor(rate) else 0)
                k = min(k, self.cap - self.n)
                if k <= 0:
                    continue
                pos = generate(a["position"], k, self.rng)
                siz = generate(a["size"], k, self.rng)
                if a["flags"] & SINGLE_SIZE:
                    siz = np.repeat(siz[:, :1], 3, 1)
                rot = generate(a["rot"], k, self.rng)
                vel = generate(a["velocity"], k, self.rng) + np.asarray(a["parent_vel"])
                if a.get("align_rot_vel", True) or "rot_vel" not in a:
                    rv = vel.copy()
                else:
                    rv = generate(a["rot_vel"], k, self.rng)
                ln = np.linalg.norm(rv, axis=1, keepdims=True)
                rv = np.where(ln > 1e-6, rv / np.maximum(ln, 1e-9), [1.0, 0.0, 0.0])
                col = generate(a["color"], k, self.rng)
                al = np.full((k, 1), a["alpha"])
                if a.get("random_alpha"):
                    al = a["alpha"] + (a["alpha2"] - a["alpha"]) * self.rng.random((k, 1))
                age = np.maximum(a["age"] + _nrand(self.rng, a["age_sigma"], k), 0.0)
                self._add(pos, vel, siz, rot, rv, np.hstack([col, al]), age)
            elif n == 0 and self.n == 0:
                continue
            elif nm == "Move":
                self.age[p] += dt
                self.posb[p] = self.pos[p]
                self.pos[p] += self.vel[p] * dt
            elif nm == "Gravity":
                self.vel[p] += np.asarray(a["direction"]) * dt
            elif nm == "KillOld":
                tm_max = a["age_limit"]
                young = self.age[p] < a["age_limit"]
                self._keep(young if not a["kill_less_than"] else ~young)
            elif nm == "TargetColor":
                s = a["scale"] * dt
                m = (self.age[p] >= a["time_from"] * tm_max) & (self.age[p] <= a["time_to"] * tm_max)
                tgt = np.array([*a["color"], a["alpha"]])
                c = self.col[p]
                c[m] += (tgt - c[m]) * s
            elif nm == "TargetSize":
                self.size[p] += (np.asarray(a["size"]) - self.size[p]) * (np.asarray(a["scale"]) * dt)
            elif nm in ("TargetRotate", "TargetRotateD"):
                s = a["scale"] * dt
                r = abs(a["rot"][0])
                x = self.rot[p, 0]
                x += (r - np.abs(x)) * np.where(x >= 0, s, -s)
            elif nm in ("TargetVelocity", "TargetVelocityD"):
                self.vel[p] += (np.asarray(a["velocity"]) - self.vel[p]) * (a["scale"] * dt)
            elif nm == "RandomVelocity":
                self.vel[p] = generate(a["gen_vel"], self.n, self.rng)
            elif nm == "RandomAccel":
                self.vel[p] += generate(a["gen_acc"], self.n, self.rng) * dt
            elif nm == "RandomDisplace":
                self.pos[p] += generate(a["gen_disp"], self.n, self.rng) * dt
            elif nm == "Damping":
                sc = 1.0 - (1.0 - np.asarray(a["damping"])) * dt
                v2 = (self.vel[p] ** 2).sum(1)
                m = (v2 >= a["vlow_sqr"]) & (v2 <= a["vhigh_sqr"])
                v = self.vel[p]
                v[m] *= sc
            elif nm == "SpeedLimit":
                sp = np.linalg.norm(self.vel[p], axis=1)
                t = np.clip(sp, a["min_speed"], a["max_speed"])
                f = np.where(sp > 1e-9, t / np.maximum(sp, 1e-9), 1.0)
                self.vel[p] *= f[:, None]
            elif nm in ("OrbitPoint", "Scatter", "Jet"):
                c = np.asarray(a["center"])
                d = (c - self.pos[p]) if nm == "OrbitPoint" else (self.pos[p] - c)
                r2 = (d ** 2).sum(1)
                m = r2 < a["max_radius"] ** 2 if a["max_radius"] < 1e30 else np.ones(len(r2), bool)
                md = a["magnitude"] * dt
                if nm == "OrbitPoint":
                    acc = d * (md / (np.sqrt(r2) + (r2 + a["epsilon"])))[:, None]
                elif nm == "Scatter":
                    acc = d / np.maximum(np.sqrt(r2), 1e-9)[:, None] * (md / (r2 + a["epsilon"]))[:, None]
                else:
                    acc = generate(a["acc"], self.n, self.rng) * (md / (r2 + a["epsilon"]))[:, None]
                v = self.vel[p]
                v[m] += acc[m]
            elif nm == "Vortex":
                c, ax = np.asarray(a["center"]), np.asarray(a["axis"], np.float64)
                off = self.pos[p] - c
                r2 = (off ** 2).sum(1)
                m = (r2 <= a["max_radius"] ** 2) & (r2 > 1e-12)
                if m.any():
                    r = np.sqrt(r2[m])
                    on = off[m] / r[:, None]
                    proj = on @ ax
                    w = ax * proj[:, None]
                    uu = on - w
                    vv = np.cross(ax, uu)
                    th = a["magnitude"] * dt / (r2[m] + a["epsilon"])
                    s, co = np.sin(th), np.cos(th)
                    pos = self.pos[p]
                    pos[m] = c + (w + uu * co[:, None] + vv * s[:, None]) * r[:, None]
            elif nm == "Explosion":
                st = self.state.setdefault(i, {"age": a["age"]})
                radius = a["velocity"] * st["age"]
                inv = 1.0 / max(a["stdev"], 1e-6)
                d = self.pos[p] - np.asarray(a["center"])
                d2 = (d ** 2).sum(1)
                dist = np.sqrt(d2)
                gd = np.exp((radius - dist) ** 2 * (-0.5 * inv * inv)) * (0.3989422804 * inv)
                self.vel[p] += d * (gd * a["magnitude"] * dt / ((dist + 1e-4) * (d2 + a["epsilon"])))[:, None]
                st["age"] += dt
            elif nm == "Turbulence":
                st = self.state.setdefault(i, {"age": 0.0})
                st["age"] += dt
                pv = self.pos[p] + np.asarray(a["offset"]) * st["age"]
                f = a["frequency"]
                g = np.stack([np.sin(pv[:, 1] * f * 2.1 + pv[:, 2] * f * 1.3), np.sin(pv[:, 2] * f * 1.7 + pv[:, 0] * f * 2.3),
                              np.sin(pv[:, 0] * f * 1.9 + pv[:, 1] * f * 1.1)], 1) * a["magnitude"] * 0.1
                sp = np.linalg.norm(self.vel[p], axis=1, keepdims=True)
                v = self.vel[p] + g
                self.vel[p] = v * (sp / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9))
            elif nm == "Sink":
                inside = within(a["position"], self.pos[p])
                self._keep(~inside if a["kill_inside"] else inside)
            elif nm == "SinkVelocity":
                inside = within(a["velocity"], self.vel[p])
                self._keep(~inside if a["kill_inside"] else inside)
            elif nm == "Bounce" and a["position"]["type"] == 3:
                d = a["position"]
                nrm = np.asarray(d["p2"])
                p1 = np.asarray(d["p1"])
                nxt = self.pos[p] + self.vel[p] * dt
                hit = ((self.pos[p] - p1) @ nrm >= 0) & ((nxt - p1) @ nrm < 0)
                if hit.any():
                    v = self.vel[p]
                    vn = (v[hit] @ nrm)[:, None] * nrm
                    vt = v[hit] - vn
                    v[hit] = vt * a["one_minus_friction"] - vn * a["resilience"]
        # sprite frames
        fl = pe["flags"]
        if fl & D_FRAMED and fl & D_ANIMATED and self.n:
            fr = pe["frame"]
            cnt = max(1, fr["count"])
            f = self.frame[:self.n] / 255.0 + np.where(self.ccw[:self.n], -1.0, 1.0) * fr["speed"] * dt
            f = np.where(f > cnt, f - cnt, f)
            f = np.where(f < 0, f + cnt, f)
            self.frame[:self.n] = np.floor(f * 255.0)
        self.time += dt

    def advance(self, seconds):
        self.acc += seconds
        steps = int(self.acc // STEP)
        self.acc -= steps * STEP
        for _ in range(min(steps, 3)):
            self.step()

    # ---- sprites
    def sprites(self, cam_right, cam_up, cam_dir):
        """-> (positions (4n, 3), uv (4n, 2), colors (4n, 4)) of the quads, as CParticleEffect::UpdateCache fills them"""
        n = self.n
        if n == 0:
            return None
        pe = self.pe
        fl = pe["flags"]
        size = np.clip(self.size[:n], 0, 1000)
        vs = size[:, :2] * 0.5
        sp = np.linalg.norm(self.vel[:n], axis=1)
        if fl & D_VEL_SCALE and pe.get("velocity_scale"):
            vs = vs + sp[:, None] * np.asarray(pe["velocity_scale"][:2])
        T = np.tile(np.asarray(cam_up, np.float64), (n, 1))
        Rr = np.tile(np.asarray(cam_right, np.float64), (n, 1))
        if fl & D_ALIGN_PATH:
            moving = sp >= 1e-4
            d = np.where(moving[:, None], self.vel[:n] / np.maximum(sp, 1e-9)[:, None], [0.0, 1.0, 0.0])
            side = np.cross(d, np.asarray(cam_dir, np.float64))
            side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
            if fl & D_FACE_ALIGN:
                k = d
                j = np.tile([0.0, 1.0, 0.0], (n, 1))
                j[np.abs((j * k).sum(1)) > 0.99] = [0.0, 0.0, 1.0]
                ii = np.cross(j, k)
                ii /= np.maximum(np.linalg.norm(ii, axis=1, keepdims=True), 1e-9)
                j = np.cross(k, ii)
                T, Rr = j, ii
            else:
                T, Rr = d, side
        ang = self.rot[:n, 0]
        sa, ca = np.sin(ang)[:, None], np.cos(ang)[:, None]
        Vr = T * vs[:, :1] * sa + Rr * vs[:, :1] * ca
        Vt = T * vs[:, 1:2] * ca - Rr * vs[:, 1:2] * sa
        a, b = Vt - Vr, Vt + Vr
        P = self.pos[:n]
        pos = np.stack([P - b, P + a, P - a, P + b], 1).reshape(-1, 3)
        lt, rb = np.zeros((n, 2)), np.ones((n, 2))
        fr = pe.get("frame")
        if fl & D_FRAMED and fr:
            fi = np.floor(self.frame[:n] / 255.0).astype(np.int64)
            dim = max(1, fr["dim_x"])
            tx, ty = fr["tex_size"]
            lt = np.stack([(fi % dim) * tx, (fi // dim) * ty], 1)
            rb = lt + [tx, ty]
        uv = np.stack([np.stack([lt[:, 0], rb[:, 1]], 1), lt, rb, np.stack([rb[:, 0], lt[:, 1]], 1)], 1).reshape(-1, 2)
        col = np.repeat(np.clip(self.col[:n], 0, 1), 4, axis=0)
        return pos.astype(np.float32), uv.astype(np.float32), col.astype(np.float32)


    def triangles(self, right, up, fwd, matrix=None, eye=None, whole=False):
        """The sprite triangles ready to draw: float32 (6 x sprites, 9) = position, uv, colour. matrix (4x4, rows =
        axes + position) places the effect; eye sorts back to front; whole maps the whole texture on every sprite."""
        R = None
        wfwd = np.asarray(fwd, np.float64)
        if matrix is not None:
            M = np.asarray(matrix, np.float64).reshape(4, 4)
            R, t = M[:3, :3], M[3, :3]
            Rn = R / np.maximum(np.linalg.norm(R, axis=1), 1e-9)[:, None]
            right, up, fwd = (np.asarray(v, np.float64) @ Rn.T for v in (right, up, fwd))
        q = self.sprites(right, up, fwd)
        if q is None:
            return np.zeros((0, 9), np.float32)
        pos, uv, col = q
        n = len(pos) // 4
        if R is not None:
            pos = (pos @ R + t).astype(np.float32)
        if whole:
            uv = np.tile(np.float32([[0, 1], [0, 0], [1, 1], [1, 0]]), (n, 1))
        quad = np.concatenate([pos, uv, col], 1).reshape(n, 4, 9)
        if eye is not None:
            depth = (pos.reshape(n, 4, 3).mean(1) - np.asarray(eye)) @ wfwd
            quad = quad[np.argsort(-depth)]
        return np.ascontiguousarray(quad[:, [0, 1, 2, 2, 1, 3]].reshape(-1, 9), np.float32)

    def positions(self):
        return self.pos[:self.n].astype(np.float32)


# ---- the Rust twin (native_rs/src/particles.rs): the same effect, packed for it
def _dom(d):
    return [float(d["type"]), *d["p1"], *d["p2"], *d["u"], *d["v"], d["r1"], d["r2"]]


def pack(a):
    """An action dict -> the flat parameters Action::read takes (see particles.rs)."""
    n, z = a["name"], [0.0] * 15
    if n == "Source":
        return (_dom(a["position"]) + _dom(a["velocity"]) + _dom(a["rot"]) + (_dom(a["rot_vel"]) if "rot_vel" in a else z)
                + _dom(a["size"]) + _dom(a["color"]) + [float(a.get("align_rot_vel", True)), float(a.get("random_alpha", False)),
                a["alpha"], a.get("alpha2", a["alpha"]), a["rate"], a["age"], a["age_sigma"], *a["parent_vel"]])
    if n == "Gravity":
        return list(a["direction"])
    if n == "KillOld":
        return [a["age_limit"], float(a["kill_less_than"])]
    if n == "TargetColor":
        return [*a["color"], a["alpha"], a["scale"], a["time_from"], a["time_to"]]
    if n == "TargetSize":
        return [*a["size"], *a["scale"]]
    if n in ("TargetRotate", "TargetRotateD"):
        return [*a["rot"], a["scale"]]
    if n in ("TargetVelocity", "TargetVelocityD"):
        return [*a["velocity"], a["scale"]]
    if n in ("RandomVelocity", "RandomAccel", "RandomDisplace"):
        return _dom(a[{"RandomVelocity": "gen_vel", "RandomAccel": "gen_acc", "RandomDisplace": "gen_disp"}[n]])
    if n == "Damping":
        return [*a["damping"], a["vlow_sqr"], a["vhigh_sqr"]]
    if n == "SpeedLimit":
        return [a["min_speed"], a["max_speed"]]
    if n in ("OrbitPoint", "Scatter"):
        return [*a["center"], a["magnitude"], a["epsilon"], a["max_radius"]]
    if n == "Jet":
        return [*a["center"], *_dom(a["acc"]), a["magnitude"], a["epsilon"], a["max_radius"]]
    if n == "Vortex":
        return [*a["center"], *a["axis"], a["magnitude"], a["epsilon"], a["max_radius"]]
    if n == "Explosion":
        return [*a["center"], a["velocity"], a["magnitude"], a["stdev"], a["age"], a["epsilon"]]
    if n == "Turbulence":
        return [a["frequency"], float(a["octaves"]), a["magnitude"], a["epsilon"], *a["offset"]]
    if n in ("Sink", "SinkVelocity"):
        return [float(a["kill_inside"])] + _dom(a["position" if n == "Sink" else "velocity"])
    if n == "Bounce":
        return _dom(a["position"]) + [a["one_minus_friction"], a["resilience"], a["cutoff_sqr"]]
    return []


class NativeEffect:
    """Effect in Rust, with the Python Effect's face (n, emitting, pe, stop, alive, advance, step, triangles)."""

    def __init__(self, pe, seed=1):
        from .fast import native
        self.pe = pe
        fr = pe.get("frame")
        frame = (int(fr["count"]), int(fr["dim_x"]), float(fr["speed"]), *map(float, fr["tex_size"])) if fr else None
        vs = pe.get("velocity_scale")
        acts = [(a["id"], a["flags"], [float(x) for x in pack(a)]) for a in pe["actions"]]
        self.e = native.Effect(int(pe["flags"]), int(pe.get("max_particles") or 0), float(pe.get("time_limit") or 0.0),
                               frame, (float(vs[0]), float(vs[1])) if vs else None, acts, int(seed))

    n = property(lambda self: self.e.n)
    emitting = property(lambda self: self.e.emitting)

    def stop(self):
        self.e.stop()

    def alive(self):
        return self.e.alive()

    def advance(self, seconds):
        self.e.advance(float(seconds))

    def step(self, dt=STEP):
        self.e.step()

    def positions(self):
        return self.e.positions()

    def triangles(self, right, up, fwd, matrix=None, eye=None, whole=False):
        m = None if matrix is None else [float(x) for x in np.asarray(matrix, np.float64).reshape(-1)]
        f3 = lambda v: [float(x) for x in v]  # noqa: E731
        return self.e.triangles(f3(right), f3(up), f3(fwd), m, None if eye is None else f3(eye), bool(whole))


def make_effect(pe, seed=1):
    """The Rust effect when the module is built, else the Python one."""
    from .fast import native
    if native is not None:
        try:
            return NativeEffect(pe, seed)
        except Exception:  # noqa: BLE001 - an older build of the module: the Python effect
            pass
    return Effect(pe, seed)


class Group:
    """A particle group: its effects start at time0 and stop at time1 (when set), the group ends after its time
    limit once every effect has no particles left."""

    def __init__(self, pg, lib, seed=1):
        self.pg = pg
        self.items = []
        for k, e in enumerate(pg["effects"]):
            pe = lib["effects"].get(e["effect"])
            if pe is not None and e["flags"] & 4:
                self.items.append((e, pe, seed + k))
        self.reset()

    def reset(self):
        self.time = 0.0
        self.live = [None] * len(self.items)

    def advance(self, seconds):
        self.time += seconds
        for k, (e, pe, seed) in enumerate(self.items):
            if self.live[k] is None and self.time >= e["time0"]:
                self.live[k] = make_effect(pe, seed)
            fx = self.live[k]
            if fx is None:
                continue
            if e["time1"] > 0 and self.time >= e["time1"]:
                fx.stop()
            fx.advance(seconds)

    def alive(self):
        if self.time < (self.pg.get("time_limit") or 0):
            return True
        return any(fx is None or fx.alive() for fx in self.live)

    def effects(self):
        return [(fx, self.items[k][1]) for k, fx in enumerate(self.live) if fx is not None]
