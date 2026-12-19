"""xrLC's lighting, ported from the X-Ray sources of build 2947 (SoC; xray-vss-archive commit 74f78298), with
the one difference Clear Sky's and Call of Pripyat's xrLC have in it (OpenXRay xray-15, IX-Ray): lamp falloff.

  lights         Editors/LevelEditor/Edit/BuilderRemote.cpp  BuildHemiLights, BuildSun, BuildPointLight
                 xrLC/Build_Load.cpp                         energy / colour split, range x 1.1
  light_point    xrLC/xrDeflectorLight.cpp                   LightPoint, rayTrace, getLastRP_Scale
  lightmaps      xrLC/xrDeflectoL_Direct.cpp                 L_Direct: jitter, normal, x 0.5
  vertices       xrLC/xrLight.cpp, xrPhase_AdaptiveHT.cpp    rgb + sun x 0.5, hemi as it is
  MU models      xrLC/xrMU_Model_Calc_lighting.cpp           6 samples in 30 deg, ambient, x 0.5, regression

Nothing is fitted here: the numbers are the sources'. What differs: the ray caster (ours) and see-through faces
(xrLC samples the texture's alpha where the ray hits: 1 - (a/255)^2 passes; we use that texture's mean of it,
decided per ray - the same on average, see shadow_scene)."""
import numpy as np

from .xrlc_hemi import HEMI

SUN_DISPERSION = np.deg2rad(3.0)          # BuildSun: "dispersion of sun"
SUN_SAMPLES = {0: 1, 1: 3, 2: 4, 3: 7}    # per side, by sun shadow quality
HEMI_ENERGY = 2.0                         # BuildHemiLights: xrHemisphereBuild(quality, 2.f, ...)
JITTER = {1: [(0, 0)], 4: [(-1, -1), (1, -1), (1, 1), (-1, 1)],
          9: [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]}
RAY_REACH = 1000.0


def _hp(d):
    """Fvector::getHP -> (h, p) of a direction"""
    d = np.asarray(d, np.float64) / np.linalg.norm(d)
    return float(np.arctan2(-d[0], d[2])), float(np.arcsin(np.clip(d[1], -1, 1)))


def _set_hp(h, p):
    """Fvector::setHP"""
    return np.array([-np.cos(p) * np.sin(h), np.sin(p), np.cos(p) * np.cos(h)])


class Lights:
    """L_static of xrLC: hemi, sun and rgb (the scene's lamps), as the SDK's builder makes them."""

    def __init__(self, sun_dir, lamps=(), hemi_quality=2, sun_quality=3, falloff=False):
        """falloff: the lamps' light goes to 0 at their range - xrLC of Clear Sky and later ("Igor: let A equal 0 at
        the light boundary": A = cos x (1/att - R x falloff)); SoC's (2947) has plain cos / att."""
        self.falloff = bool(falloff)
        # hemisphere: a directional light towards each dome vertex, energy 2/N (the light comes from there)
        H = np.asarray(HEMI[int(hemi_quality)], np.float64)
        self.hemi_dirs = H / np.linalg.norm(H, axis=1, keepdims=True)          # towards the light (Ldir)
        self.hemi_energy = HEMI_ENERGY / len(H)
        # sun: samples x samples directions within 3 degrees, energy 1/samples^2 each
        n = SUN_SAMPLES[int(sun_quality)]
        sd = np.asarray(sun_dir if sun_dir is not None else (0.4, -0.8, 0.4), np.float64)
        h0, p0 = _hp(sd)                          # the light's direction (down)
        da = SUN_DISPERSION / n
        dirs = [_set_hp(h0 - SUN_DISPERSION / 2 + j * da, p0 - SUN_DISPERSION / 2 + i * da)
                for i in range(n) for j in range(n)]
        self.sun_dirs = -np.asarray(dirs)          # towards the sun
        self.sun_energy = 1.0 / (n * n)
        # lamps: colour = diffuse x brightness; xrLC splits it into energy (the mean) and a colour of mean 1
        self.lamps = []
        for lp in lamps:
            c = np.asarray(lp["color"], np.float64)
            rng = float(lp["range"])                           # x 1.1 already
            a0, a1, a2 = tuple(lp["a"])
            den = a0 + a1 * rng + a2 * rng * rng
            self.lamps.append({"pos": np.asarray(lp["pos"], np.float64), "color": c, "range": rng, "a": (a0, a1, a2),
                               "falloff": 1.0 / (rng * den) if den > 0 else 0.0})


def light_point(scene, P, N, L, rgb=True, sun=True, hemi=True, chunk=50_000, progress=None, lift=0.01):
    """LightPoint for many points: P, N (n, 3) -> (rgb (n, 3), sun (n,), hemi (n,)), as xrLC sums them (not yet
    halved: lightmaps and MU models take x 0.5 of all, vertices of rgb and sun)."""
    from .raycast import ANY
    P = np.asarray(P, np.float64)
    N = np.asarray(N, np.float64)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    n = len(P)
    if getattr(scene, "fast", None) is not None:         # the Rust module: every point in parallel, one call a chunk
        return _light_point_fast(scene, P, N, L, rgb, sun, hemi, chunk * 4, progress, lift)
    out_rgb = np.zeros((n, 3))
    out_sun = np.zeros(n)
    out_hemi = np.zeros(n)

    def cast(o, d, length):
        if not len(o):
            return np.zeros(0)
        t, _tri = scene.cast(o, d * np.asarray(length, np.float64).reshape(-1, 1), 1.0, ANY)
        return (np.asarray(t) < 0).astype(np.float64)

    steps = max(1, (n + chunk - 1) // chunk)
    for si, s in enumerate(range(0, n, chunk)):
        if progress:
            progress(si / steps)
        p = P[s:s + chunk]
        nn = N[s:s + chunk]
        pn = p + nn * lift                                  # Pnew.mad(P, N, 0.01)
        if rgb:
            acc = np.zeros((len(p), 3))
            for lp in L.lamps:
                d = lp["pos"] - p
                sq = (d * d).sum(1)
                near = np.nonzero(sq <= lp["range"] ** 2)[0]
                if not len(near):
                    continue
                R = np.sqrt(sq[near])
                ld = d[near] / np.maximum(R, 1e-9)[:, None]
                D = (ld * nn[near]).sum(1)
                ok = D > 0
                near, R, ld, D = near[ok], R[ok], ld[ok], D[ok]
                if not len(near):
                    continue
                vis = cast(pn[near], ld, R)
                a0, a1, a2 = lp["a"]
                inv = 1.0 / np.maximum(a0 + a1 * R + a2 * R * R, 1e-9)
                if L.falloff:                                              # CS / CoP xrLC
                    inv = inv - R * lp["falloff"]
                A = D * vis * inv                                          # energy x diffuse = the colour
                acc[near] += A[:, None] * lp["color"][None]
            out_rgb[s:s + chunk] = acc
        if sun:
            Ld = L.sun_dirs
            D = nn @ Ld.T
            idx = np.nonzero(D > 0)
            if len(idx[0]):
                vis = cast(pn[idx[0]], Ld[idx[1]], np.full(len(idx[0]), RAY_REACH))
                out_sun[s:s + chunk] = np.bincount(idx[0], vis, len(p)) * L.sun_energy     # no cosine
        if hemi:
            Ld = L.hemi_dirs
            D = nn @ Ld.T
            idx = np.nonzero(D > 0)
            if len(idx[0]):
                o = pn[idx[0]] + Ld[idx[1]] * 0.001                                  # PMoved
                vis = cast(o, Ld[idx[1]], np.full(len(idx[0]), RAY_REACH))
                out_hemi[s:s + chunk] = np.bincount(idx[0], vis, len(p)) * L.hemi_energy  # no cosine
    return out_rgb, out_sun, out_hemi


def _lamp_arrays(L):
    lam = L.lamps
    pos = np.array([lp["pos"] for lp in lam], np.float32).reshape(-1, 3)
    col = np.array([lp["color"] for lp in lam], np.float32).reshape(-1, 3)
    par = np.array([[lp["range"], *lp["a"], lp["falloff"] if L.falloff else 0.0] for lp in lam], np.float32).reshape(-1, 5)
    return pos, col, par


GPU_MIN_POINTS = 20_000      # fewer points: the CPU (uploads and launches cost more than they save)
GPU_CHUNK = 1_000_000


def _light_point_fast(scene, P, N, L, rgb, sun, hemi, chunk, progress, lift):
    fast = scene.fast
    what = (1 if rgb and L.lamps else 0) | (2 if sun else 0) | (4 if hemi else 0)
    pos, col, par = _lamp_arrays(L)
    hd, sd = np.ascontiguousarray(L.hemi_dirs, np.float32), np.ascontiguousarray(L.sun_dirs, np.float32)
    n = len(P)
    out = np.zeros((n, 5), np.float32)
    gpu = scene.gpu() if n >= GPU_MIN_POINTS else None
    if gpu is not None:
        chunk = max(chunk, GPU_CHUNK)
    steps = max(1, (n + chunk - 1) // chunk)
    for si, s in enumerate(range(0, n, chunk)):
        if progress:
            progress(si / steps)
        args = (np.ascontiguousarray(P[s:s + chunk], np.float32), np.ascontiguousarray(N[s:s + chunk], np.float32), hd,
                float(L.hemi_energy), sd, float(L.sun_energy), pos, col, par, what, float(lift))
        if gpu is not None:
            try:
                out[s:s + chunk] = gpu.light_points(*args)
                continue
            except Exception as e:  # noqa: BLE001 - a CUDA error: the CPU from here on
                from . import cuda_light
                cuda_light.broke(e)
                scene._gpu = gpu = None
        out[s:s + chunk] = fast.light_points(*args)
    out = out.astype(np.float64)
    return out[:, :3], out[:, 3], out[:, 4]


def random_dirs(N, angle, rng):
    """Fvector::random_dir(N, angle) for each normal: a direction within angle of it"""
    N = np.asarray(N, np.float64)
    n = len(N)
    cos_max = np.cos(angle)
    z = rng.uniform(cos_max, 1.0, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    r = np.sqrt(np.maximum(0, 1 - z * z))
    a = np.where(np.abs(N[:, 1:2]) < 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]])
    u = np.cross(N, a)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    v = np.cross(N, u)
    return N * z[:, None] + u * (r * np.cos(phi))[:, None] + v * (r * np.sin(phi))[:, None]


def mu_light(scene, P, N, L, amb, rgb=True, sun=True, rng=None, samples=6):
    """xrMU_Model::calc_lighting for vertices P, N (world or model space): 6 samples with the normal turned up to
    30 degrees and moved up to 0.2 m along it, averaged; hemi + the faces' vert_ambient; x 0.5.
    -> (n, 5): r, g, b, sun, hemi"""
    rng = rng or np.random.default_rng(0)
    P = np.asarray(P, np.float64)
    N = np.asarray(N, np.float64)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    acc = np.zeros((len(P), 5))
    for k in range(samples):
        a = 0.2 * k / samples
        Nk = random_dirs(N, np.deg2rad(30.0), rng)
        c, s_, h = light_point(scene, P + Nk * a, Nk, L, rgb=rgb, sun=sun, hemi=True)
        acc[:, :3] += c
        acc[:, 3] += s_
        acc[:, 4] += h
    acc /= samples
    acc[:, 4] += np.asarray(amb, np.float64)
    return acc * 0.5


def smooth_ring(v, F, P, iters=5):
    """CBuild::u_SmoothVertColors: each vertex takes the mean of its ring (itself and every vertex of the faces
    around it), `iters` times. Vertices at the same place (split by uv or normal) count as one, as xrLC's welded
    ones do. v (n,), F (m, 3) indices, P (n, 3) -> v'"""
    v = np.asarray(v, np.float64)
    if not len(F) or not len(v):
        return v
    g = np.unique(np.round(np.asarray(P) * 1000).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    ng = int(g.max()) + 1
    val = np.bincount(g, v, ng) / np.maximum(np.bincount(g, minlength=ng), 1)
    G = g[np.asarray(F, np.int64)]
    a = np.concatenate([G[:, 0], G[:, 0], G[:, 1], G[:, 1], G[:, 2], G[:, 2], np.arange(ng)])
    b = np.concatenate([G[:, 1], G[:, 2], G[:, 0], G[:, 2], G[:, 0], G[:, 1], np.arange(ng)])
    ab = np.unique(a * ng + b)                     # the ring as unique pairs (a vertex once per neighbour)
    a, b = ab // ng, ab % ng
    cnt = np.bincount(a, minlength=ng)
    for _ in range(iters):
        val = np.bincount(a, val[b], ng) / np.maximum(cnt, 1)
    return val[g]


def translucency(Y, group, trans):
    """xrMU_Model::calc_lighting's last step: vertices at the same place (the two sides of a leaf) are grouped; each
    takes lerp(its colour, the group's per-channel max, its faces' vert_translucency), and not less than its own.
    Y (n, k), group (n,) ints, trans (n,) -> Y'"""
    Y = np.asarray(Y, np.float64)
    if not len(Y):
        return Y
    _u, g = np.unique(np.asarray(group), return_inverse=True)
    C = np.full((len(_u), Y.shape[1]), -np.inf)
    np.maximum.at(C, g, Y)
    t = np.clip(np.asarray(trans, np.float64), 0, 1)[:, None]
    return np.maximum(Y + (C[g] - Y) * t, Y)


def simple_optimize(A, B, scale, bias):
    """xrMU_Model_Calc_lighting.cpp simple_optimize, as it is (float64, EPS_L 1e-4, EPS 1e-4, at most 128 rounds)"""
    A = np.asarray(A, np.float64)
    B = np.asarray(B, np.float64)
    EPS_L, EPS = 1e-4, 1e-4
    error = np.inf
    n = float(len(A))
    count = 0
    while True:
        count += 1
        if count > 128:
            return scale, bias
        old_scale, old_bias = scale, bias
        ok = np.abs(A) > EPS_L
        s_ = float(((B[ok] - bias) / A[ok]).sum() / ok.sum()) if ok.any() else scale
        b_ = bias
        if abs(scale) > EPS:
            b_ = float((B - A / scale).sum() / n)
        conv = 7.0
        scale = ((conv - 1) * scale + s_) / conv
        bias = ((conv - 1) * bias + b_) / conv
        err = float((B - (A * scale + bias)).sum() / n)
        if err < error:
            error = err
            if error < EPS:
                return scale, bias
        else:
            return old_scale, old_bias


def mu_fit(f, Y):
    """xrMU_Reference::calc_lighting: per channel the regression on the model's hemi (vfComputeLinearRegression),
    then o_test(4, channel) - which takes the model's *sun* (index 4 of base_color_c), 0 for a model lit without
    sun, so simple_optimize keeps the scale and pulls the bias to the channel's mean. Y (n, 5): r g b hemi sun
    -> (c_scale (5,), c_bias (5,))"""
    cs, cb = np.zeros(5), np.zeros(5)
    zero = np.zeros(len(f))
    for c in range(5):
        a, b = regression(f, Y[:, c])
        cs[c], cb[c] = simple_optimize(zero, Y[:, c], a, b)
    return cs, cb


def regression(f, y):
    """vfComputeLinearRegression: y ~ c_scale * f + c_bias (least squares) -> (scale, bias)"""
    f = np.asarray(f, np.float64)
    y = np.asarray(y, np.float64)
    n = len(f)
    if n == 0:
        return 0.0, 0.0
    sx, sy = f.sum(), y.sum()
    sxx, sxy = (f * f).sum(), (f * y).sum()
    den = n * sxx - sx * sx
    if abs(den) < 1e-12:
        return 0.0, float(sy / n)
    a = (n * sxy - sx * sy) / den
    return float(a), float((sy - a * sx) / n)
