"""Light of moved props (xrMU_Reference::calc_lighting).

A placed model keeps one light value per vertex, computed once for the model alone ("factor", the vertex's
openness), and the placement maps it to its light by a line per channel: light = factor * c_scale + c_bias (r, g, b,
hemi, sun), both in OGF_TREEDEF2. xrLC fits that line to the light the vertices get at their place: the sky
(hemisphere) and the sun traced against the level, the static lights (rgb) too.

Here, at the new place: for (a sample of) the vertices, the share of the sky and the sun not blocked by the level's
collision mesh, a few jittered samples each, as xrLC's LightPoint does. To keep the level's own scale (its hemisphere
energy, its sun), the same is measured at the old place and the instance's stored light, divided by it, gives the
factor from "share of sky" to "hemi" (and from "sun seen" to "sun"). The rgb channels (static lamps, not in the
shipped level) are kept."""
import numpy as np

from .raycast import ANY, BACKEND

SAMPLES = 3
REACH = 1000.0 if BACKEND == "native" else 150.0     # xrLC traces 1000 m; numpy would take minutes
MAX_VERTS = 250


def _hemi_dirs(n=48, seed=7):
    """Directions over the upper hemisphere, roughly even (Fibonacci)."""
    i = np.arange(n) + 0.5
    y = i / n
    r = np.sqrt(1 - y * y)
    a = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([r * np.cos(a), y, r * np.sin(a)], 1)


HEMI = _hemi_dirs()


def _openness(mesh, P, N, sun_dir, seed=0):
    """-> (sky share, sun seen) per point, averaged over jittered samples."""
    rng = np.random.default_rng(seed)
    n = len(P)
    sky = np.zeros(n)
    sun = np.zeros(n)
    L = -np.asarray(sun_dir, np.float64)
    L /= np.linalg.norm(L)
    for _ in range(SAMPLES):
        jit = N + rng.normal(scale=0.25, size=N.shape)
        jit /= np.linalg.norm(jit, axis=1, keepdims=True)
        p = P + jit * rng.uniform(0, 0.2, (n, 1)) + N * 0.01
        # sky: directions facing the normal
        face = (N @ HEMI.T) > 0                                   # (n, k)
        idx = np.nonzero(face)
        o = p[idx[0]] + HEMI[idx[1]] * 0.001
        t, _ = mesh.cast(o, HEMI[idx[1]] * REACH, 1.0, ANY)
        free = np.zeros(face.shape)
        free[idx] = t < 0
        sky += free.sum(1) / len(HEMI)
        lit = (N @ L) > 0
        s = np.zeros(n)
        if lit.any():
            t, _ = mesh.cast(p[lit], np.repeat(L[None] * REACH, int(lit.sum()), 0), 1.0, ANY)
            s[lit] = t < 0
        sun += s
    return sky / SAMPLES, sun / SAMPLES


def _fit(a, b):
    """Least squares b = a * s + c."""
    A = np.c_[a, np.ones(len(a))]
    (s, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    return float(s), float(c)


def relight(mesh, inst, m_old, m_new, sun_dir, level_scale=None, seed=0):
    """-> (c_scale, c_bias) (5 floats each) for instance inst at m_new, or None (no light data).
    level_scale: (hemi, sun) factors from other props, used when the instance has none of its own (fully shaded)."""
    parts = [p for p in inst["parts"] if "c_scale" in p]
    if not parts:
        return None
    pos0 = np.concatenate([p["pos0"] for p in parts]).astype(np.float64)
    nor0 = np.concatenate([p["nor0"] for p in parts]).astype(np.float64)
    fac = np.concatenate([p["factor"] for p in parts]).astype(np.float64)
    cs0, cb0 = parts[0]["c_scale"].astype(np.float64), parts[0]["c_bias"].astype(np.float64)
    rng = np.random.default_rng(seed)
    if len(pos0) > MAX_VERTS:
        k = rng.choice(len(pos0), MAX_VERTS, replace=False)
        pos0, nor0, fac = pos0[k], nor0[k], fac[k]

    def place(M):
        M = np.asarray(M, np.float64)
        P = pos0 @ M[:3, :3] + M[3, :3]
        N = nor0 @ M[:3, :3]
        return P, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    Po, No = place(m_old)
    Pn, Nn = place(m_new)
    sky_o, sun_o = _openness(mesh, Po, No, sun_dir, seed)
    sky_n, sun_n = _openness(mesh, Pn, Nn, sun_dir, seed)
    stored = fac[:, None] * cs0 + cb0                             # (n, 5): r g b hemi sun as the level has them
    cs, cb = cs0.copy(), cb0.copy()
    slope = level_scale or (1.0, 1.0)
    for ch, raw_o, raw_n, k in ((3, sky_o, sky_n, slope[0]), (4, sun_o, sun_n, slope[1])):
        # the stored light plus the change in openness, at the level's slope "light per openness"
        target = np.clip(stored[:, ch] + k * (raw_n - raw_o), 0, 1)
        if np.ptp(fac) > 1e-3:
            cs[ch], cb[ch] = _fit(fac, target)
        else:
            cs[ch], cb[ch] = 0.0, float(target.mean())
    return cs.astype(np.float32), cb.astype(np.float32)


def level_scale(mesh, instances, sun_dir, count=8, seed=0):
    """(hemi, sun) light per unit of openness on this level: the slope of stored light over measured openness,
    pooled over some unmoved props."""
    rng = np.random.default_rng(seed)
    cand = [I for I in instances if I.get("kind") == "prop" and any("c_scale" in p for p in I["parts"])]
    if not cand:
        return None
    ks = rng.choice(len(cand), min(count, len(cand)), replace=False)
    X, Y = [], []
    for k in ks:
        I = cand[k]
        parts = [p for p in I["parts"] if "c_scale" in p]
        pos0 = np.concatenate([p["pos0"] for p in parts]).astype(np.float64)[:100]
        nor0 = np.concatenate([p["nor0"] for p in parts]).astype(np.float64)[:100]
        fac = np.concatenate([p["factor"] for p in parts]).astype(np.float64)[:100]
        M = np.asarray(I["matrix0"], np.float64)
        P = pos0 @ M[:3, :3] + M[3, :3]
        N = nor0 @ M[:3, :3]
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        sky, sun = _openness(mesh, P, N, sun_dir, seed)
        st = fac[:, None] * parts[0]["c_scale"] + parts[0]["c_bias"]
        X.append(np.c_[sky, sun])
        Y.append(st[:, 3:5])
    X, Y = np.concatenate(X), np.concatenate(Y)
    out = []
    for c in range(2):
        s, _b = _fit(X[:, c], Y[:, c]) if np.ptp(X[:, c]) > 1e-6 else (1.0, 0.0)
        out.append(float(np.clip(s, 0.1, 4.0)))
    return tuple(out)
