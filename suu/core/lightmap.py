"""Lightmaps for our xrLC (core/xrlc.py): charts, packing into pages, baking and writing.

As xrLC does it (Build: CDeflector, lm_layer, Lightmap.cpp), simplified:
* charts ("deflectors"): faces of one visual joined across shared edges while their normals stay within 45 degrees
  of the chart's first face; each chart is projected on the plane of its mean normal;
* size: the level's light_pixel_per_meter x the surface's lightmap density (shaders_xrlc.xr), scaled down as a whole
  when the level would need more than MAX_PAGES pages; one texel of border around every chart;
* pages of PAGE x PAGE texels; all charts of one visual go to one page (its shader names that page: lmap#N);
* each texel is lit as xrLC's L_Direct does (xrlc_light.light_point at 1 / 4 / 9 jittered points, normal =
  interpolated + face normal, x 0.5), texels no point reached along an edge as L_Direct_Edge does, then empty
  texels next to charts are filled from their neighbours (ApplyBorders);
* files, legacy layout (lmap_edit): lmap#N_1 = static light rgb (the lamps') + sun in alpha,
  lmap#N_2 = hemisphere as grey rgb + sun in alpha; plain 32-bit BGRA DDS, no mip maps."""
import struct

import numpy as np

PAGE = 1024
MAX_PAGES = 6
BORDER = 1                      # texels around a chart
CHART_COS = np.cos(np.radians(50.0))      # a face joins a chart within this of the chart's mean normal
FOLD_COS = np.cos(np.radians(75.0))       # ... and of its first face (no folding over in the projection)
MAX_SIDE = PAGE - 2 * BORDER - 2


def face_normals(C):
    n = np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-12)[:, None], a / 2


def charts(P, F):
    """Faces of one visual (welded vertices P, faces F) -> chart id per face."""
    C = P[F]
    fn, _area = face_normals(C)
    q = np.round(P * 1000).astype(np.int64)
    _u, vid = np.unique(q, axis=0, return_inverse=True)
    vid = vid.reshape(-1)
    Fp = vid[F]
    edges = {}
    for fi, (a, b, c) in enumerate(Fp.tolist()):
        for e in ((a, b), (b, c), (c, a)):
            edges.setdefault((min(e), max(e)), []).append(fi)
    nbr = [[] for _ in range(len(F))]
    for fs in edges.values():
        if 1 < len(fs) <= 4:
            for x in fs:
                nbr[x].extend(y for y in fs if y != x)
    out = np.full(len(F), -1, np.int64)
    _fn, area = face_normals(C)
    k = 0
    for s in np.argsort(-area):              # the biggest faces seed the charts
        if out[s] >= 0:
            continue
        acc = fn[s] * area[s]                # the chart's mean normal (area-weighted), growing with it
        ref = fn[s]
        out[s] = k
        stack = [s]
        while stack:
            x = stack.pop()
            for y in nbr[x]:
                if out[y] < 0 and float(fn[y] @ ref) >= CHART_COS and float(fn[y] @ fn[s]) >= FOLD_COS:
                    out[y] = k
                    acc = acc + fn[y] * area[y]
                    ref = acc / (np.linalg.norm(acc) or 1)
                    stack.append(y)
        k += 1
    return out


def project(C):
    """Corners of a chart's faces (f, 3, 3) -> 2D coordinates in metres (f, 3, 2) on the plane of its mean normal."""
    fn, area = face_normals(C)
    fn, area = np.nan_to_num(fn), np.nan_to_num(area)      # degenerate faces (zero area) have no normal
    n = (fn * area[:, None]).sum(0)
    if np.linalg.norm(n) < 1e-12:
        n = fn[0] if len(fn) and np.linalg.norm(fn[0]) > 1e-12 else np.array([0.0, 1.0, 0.0])
    n = n / max(np.linalg.norm(n), 1e-12)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    xy = np.stack([C @ u, C @ v], -1)
    pts = xy.reshape(-1, 2)
    best, best_a = None, 0.0                 # turned so the box around it is smallest (long diagonal strips)
    for ang in np.radians(np.arange(0, 90, 7.5)):
        c, s_ = np.cos(ang), np.sin(ang)
        r = pts @ np.array([[c, -s_], [s_, c]])
        ext = r.max(0) - r.min(0)
        a_ = float(ext[0] * ext[1])
        if best is None or a_ < best:
            best, best_a = a_, ang
    c, s_ = np.cos(best_a), np.sin(best_a)
    return xy @ np.array([[c, -s_], [s_, c]])


def compact(faces, xy, min_side=1.5, min_fill=0.5, depth=0):
    """A chart (face ids, their 2D corners in metres) cut in two along its longer side while its triangles fill less
    than min_fill of its box: a snaking or hollow chart wastes most of its rectangle. -> [(faces, xy)]"""
    pts = xy.reshape(-1, 2)
    lo, hi = pts.min(0), pts.max(0)
    ext = hi - lo
    e1, e2 = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    tri = float(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2)
    box = float(ext[0] * ext[1])
    if len(faces) < 2 or depth > 12 or ext.max() < min_side or box <= 0 or tri / box >= min_fill:
        return [(faces, xy)]
    ax = 0 if ext[0] >= ext[1] else 1
    c = xy[:, :, ax].mean(1)
    cut = np.median(c)
    left = c < cut
    if left.all() or not left.any():
        left = np.arange(len(c)) < len(c) // 2
    return (compact(faces[left], xy[left], min_side, min_fill, depth + 1)
            + compact(faces[~left], xy[~left], min_side, min_fill, depth + 1))


def rect_of(C, ppm, xy_m=None):
    """Texels (w, h) a chart takes at ppm, border included, and its 2D coordinates in texels from its corner.
    xy_m: the chart already projected (metres)."""
    xy = (project(C) if xy_m is None else xy_m) * ppm
    xy = xy - xy.reshape(-1, 2).min(0)
    size = xy.reshape(-1, 2).max(0)
    if size.max() > MAX_SIDE:
        k = MAX_SIDE / size.max()
        xy, size = xy * k, size * k
    return (int(np.ceil(size[0])) + 2 * BORDER, int(np.ceil(size[1])) + 2 * BORDER), xy


class Skyline:
    """Bottom-left skyline packing of one page: each rectangle goes where its top ends lowest."""

    def __init__(self):
        self.sky = [[0, 0, PAGE]]          # [x, y, width] segments, left to right
        self.used = 0

    def copy(self):
        s = Skyline()
        s.sky = [list(x) for x in self.sky]
        s.used = self.used
        return s

    def _fit(self, i, w, h):
        x = self.sky[i][0]
        if x + w > PAGE:
            return None
        y, left, j = 0, w, i
        while left > 0:
            if j >= len(self.sky):
                return None
            y = max(y, self.sky[j][1])
            if y + h > PAGE:
                return None
            left -= self.sky[j][2]
            j += 1
        return y

    def place(self, w, h):
        best = None
        for i in range(len(self.sky)):
            y = self._fit(i, w, h)
            if y is not None and (best is None or y + h < best[0] or (y + h == best[0] and self.sky[i][2] < best[2])):
                best = (y + h, i, self.sky[i][2], y)
        if best is None:
            return None
        _top, i, _w, y = best
        x = self.sky[i][0]
        new = [x, y + h, w]
        # cut away what the new segment covers
        out = self.sky[:i] + [new]
        end = x + w
        for seg in self.sky[i:]:
            sx, sy, sw = seg
            if sx + sw <= end:
                continue
            if sx < end:
                seg = [end, sy, sx + sw - end]
            out.append(seg)
        merged = []
        for seg in out:
            if merged and merged[-1][1] == seg[1]:
                merged[-1][2] += seg[2]
            else:
                merged.append(list(seg))
        self.sky = merged
        self.used += w * h
        return x, y


class Atlas:
    def __init__(self):
        self.pages = []

    def place_group(self, rects):
        """rects [(w, h)] that must share a page -> (page, [(x, y)]); a new page when none takes them all."""
        order = sorted(range(len(rects)), key=lambda i: -rects[i][1])
        for pi, page in enumerate(self.pages + [None]):
            if page is not None and page.used + sum(w * h for w, h in rects) > PAGE * PAGE:
                continue
            trial = Skyline() if page is None else page.copy()
            pos = [None] * len(rects)
            ok = True
            for i in order:
                p = trial.place(*rects[i])
                if p is None:
                    ok = False
                    break
                pos[i] = p
            if ok:
                if page is None:
                    self.pages.append(trial)
                else:
                    self.pages[pi] = trial
                return pi, pos
        raise ValueError("a group of charts does not fit one lightmap page")


def layout(groups, ppms):
    """groups: [[chart corners (f, 3, 3) per chart]] (one group = one visual), ppms: texels per metre of each ->
    (atlas, [[(page, uv corners (f, 3, 2) in 0..1, texel coords (f, 3, 2))]] per group)."""
    atlas = Atlas()
    out = []
    for g, ppm in zip(groups, ppms):
        rects, flat = [], []
        for C in g:
            if isinstance(C, tuple):         # (rect, xy) already measured
                r, xy = C
            else:
                r, xy = rect_of(C, ppm)
            rects.append(r)
            flat.append(xy)
        page, pos = atlas.place_group(rects)
        res = []
        for xy, (x, y) in zip(flat, pos):
            tx = xy + np.array([x + BORDER + 0.5, y + BORDER + 0.5])
            res.append((page, tx / PAGE, tx))
        out.append(res)
    return atlas, out


def raster(tx, C, Nc, off=None):
    """Texels whose centres lie in the triangles (texel coords tx (f, 3, 2), world corners C (f, 3, 3), corner normals
    Nc (f, 3, 3)) -> (ix, iy, world points, normals, face normals). off (dx, dy): sample that far from the centre
    instead (xrLC's jitter), and only inside the triangles."""
    xs, ys, ps, ns, fs = [], [], [], [], []
    fn, _a = face_normals(C)
    for i in range(len(tx)):
        t = tx[i]
        lo = np.floor(t.min(0) - 0.5).astype(int)
        hi = np.ceil(t.max(0) + 0.5).astype(int)
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        cx, cy = gx.ravel() + 0.5 + (off[0] if off else 0.0), gy.ravel() + 0.5 + (off[1] if off else 0.0)
        a, b, c = t
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        w0 = ((b[1] - c[1]) * (cx - c[0]) + (c[0] - b[0]) * (cy - c[1])) / den
        w1 = ((c[1] - a[1]) * (cx - c[0]) + (a[0] - c[0]) * (cy - c[1])) / den
        w2 = 1 - w0 - w1
        e = -0.02 if off is None else 0.0
        m = (w0 >= e) & (w1 >= e) & (w2 >= e)
        if not m.any():
            continue
        W = np.clip(np.stack([w0[m], w1[m], w2[m]], 1), 0, 1)
        W /= W.sum(1, keepdims=True)
        xs.append(gx.ravel()[m])
        ys.append(gy.ravel()[m])
        ps.append(W @ C[i])
        nn = W @ Nc[i]
        ns.append(nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9))
        fs.append(np.repeat(fn[i][None], int(m.sum()), 0))
    if not xs:
        z = np.zeros((0, 3))
        return np.zeros(0, int), np.zeros(0, int), z, z, z
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ps), np.concatenate(ns), np.concatenate(fs)


def edge_points(items, pg, mask, step=0.25):
    """xrLC's L_Direct_Edge: along every edge of the page's triangles, every step texels, the first point that lands
    in a texel not yet lit -> (ix, iy, points, face normals) for those texels"""
    X, Y, Ps, Ns = [], [], [], []
    for page, tx, C, Nc in items:
        if page != pg or not len(tx):
            continue
        fn, _a = face_normals(C)
        fn = fn * np.where((fn * Nc.mean(1)).sum(1, keepdims=True) < 0, -1.0, 1.0)
        for i0, i1 in ((0, 1), (1, 2), (2, 0)):
            a, b = tx[:, i0], tx[:, i1]
            n = np.maximum(1, np.ceil(np.abs(b - a).max(1) / step)).astype(int)
            rep = np.repeat(np.arange(len(tx)), n + 1)
            t = np.concatenate([np.arange(k + 1) / k for k in n])
            uv = a[rep] + (b - a)[rep] * t[:, None]
            x = np.floor(uv[:, 0]).astype(int)
            y = np.floor(uv[:, 1]).astype(int)
            ok = (x >= 0) & (x < PAGE) & (y >= 0) & (y < PAGE)
            ok[ok] = ~mask[y[ok], x[ok]]
            if not ok.any():
                continue
            P = C[rep, i0] + (C[rep, i1] - C[rep, i0]) * t[:, None]
            # a hair inside the face: a point right on a seam (walls not welded at a corner) would see through it
            P = P + (C.mean(1)[rep] - P) * 0.02
            X.append(x[ok]), Y.append(y[ok]), Ps.append(P[ok]), Ns.append(fn[rep][ok])
    if not X:
        z = np.zeros((0, 3))
        return np.zeros(0, int), np.zeros(0, int), z, z
    X, Y, P, N = np.concatenate(X), np.concatenate(Y), np.concatenate(Ps), np.concatenate(Ns)
    _k, first = np.unique(Y * PAGE + X, return_index=True)
    first = np.sort(first)
    return X[first], Y[first], P[first], N[first]


def dilate(img, mask, steps=3):
    """Empty texels next to filled ones take their neighbours' mean, steps times."""
    img = img.astype(np.float32)
    mask = mask.copy()
    for _ in range(steps):
        acc = np.zeros_like(img)
        cnt = np.zeros(mask.shape, np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                sm = np.roll(np.roll(mask, dy, 0), dx, 1)
                si = np.roll(np.roll(img, dy, 0), dx, 1)
                acc += si * sm[..., None]
                cnt += sm
        new = (~mask) & (cnt > 0)
        img[new] = acc[new] / cnt[new][:, None]
        mask |= new
    return img, mask


def dds_bgra(rgba):
    """(h, w, 4) uint8 RGBA -> a plain 32-bit DDS (A8R8G8B8), no mip maps."""
    h, w = rgba.shape[:2]
    head = struct.pack("<4sIIIIIII44x", b"DDS ", 124, 0x100F, h, w, w * 4, 0, 1)
    pf = struct.pack("<II4sIIIII", 32, 0x41, b"\0\0\0\0", 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    caps = struct.pack("<IIII4x", 0x1000, 0, 0, 0)
    bgra = rgba[..., [2, 1, 0, 3]]
    return head + pf + caps + np.ascontiguousarray(bgra).tobytes()


def bake_implicit(size, uv, C, Nc, light):
    """xrLC's implicit lighting (terrain): the faces' texture uv (f, 3, 2) in 0..1 over a size x size map, a point per
    texel centre lit (off the face along its normal) -> (lm RGBA: lamps rgb + sun, hemi (size, size) u8); texels no
    face covers take their neighbours' (ApplyBorders)"""
    tx = np.asarray(uv, np.float64) * size
    x, y, p, n, fn = raster(tx, np.asarray(C, np.float64), np.asarray(Nc, np.float64))
    img = np.zeros((size, size, 5), np.float32)
    mask = np.zeros((size, size), bool)
    ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
    x, y, p, n, fn = x[ok], y[ok], p[ok], n[ok], fn[ok]
    if len(x):
        fn = fn * np.where((fn * n).sum(1, keepdims=True) < 0, -1.0, 1.0)
        _k, first = np.unique(y * size + x, return_index=True)
        r_ = light(p[first] + fn[first] * 0.01, n[first], None)
        img[y[first], x[first], 0] = r_[0]
        img[y[first], x[first], 1] = r_[1]
        if len(r_) > 2 and r_[2] is not None:
            img[y[first], x[first], 2:5] = r_[2]
        mask[y[first], x[first]] = True
    img, _m = dilate(img, mask, 4)
    hemi = np.clip(img[..., 0] * 255 + 0.5, 0, 255).astype(np.uint8)
    sun = np.clip(img[..., 1] * 255 + 0.5, 0, 255).astype(np.uint8)
    rgb = np.clip(img[..., 2:5] * 255 + 0.5, 0, 255).astype(np.uint8)
    return np.concatenate([rgb, sun[..., None]], -1), hemi


def bake(atlas, items, light, progress=None, jitter=None):
    """items: [(page, texel corners (f, 3, 2), world corners (f, 3, 3), corner normals (f, 3, 3))];
    light(points, normals) -> (sky, sun[, rgb]) in 0..1. -> {page: (rgba _1, rgba _2)}

    jitter 1 / 4 / 9 (xrLC's L_Direct): each texel the mean of that many points around its centre (0.4999 texel
    out) that fall in a triangle, lit with the normal = interpolated + the face's; texels no point reached are
    filled from their neighbours (ApplyBorders). None: one point at the centre, the face normal off 1 cm (older)."""
    out = {}
    n_pages = len(atlas.pages)
    import os
    import time
    dbg = os.environ.get("SUU_TIMING")
    for pg in range(n_pages):
        t0 = time.time()
        xs, ys, ps, ns = [], [], [], []
        if jitter:
            from .xrlc_light import JITTER
            offs = [(jx * 0.4999, jy * 0.4999) for jx, jy in JITTER.get(int(jitter), JITTER[4])]
        for page, tx, C, Nc in items:
            if page != pg:
                continue
            if not jitter:
                x, y, p, n, fn = raster(tx, C, Nc)
                xs.append(x)
                ys.append(y)
                ps.append(p + fn * 0.01)        # off the surface along the face's own normal
                ns.append(n)
                continue
            for o in offs:
                x, y, p, n, fn = raster(tx, C, Nc, o)
                # the face's normal on the side of the vertex normals (our corner order winds the other way)
                fn = fn * np.where((fn * n).sum(1, keepdims=True) < 0, -1.0, 1.0)
                nn = n + fn                        # wN = normalize(bary normal) + face normal
                xs.append(x)
                ys.append(y)
                ps.append(p)
                ns.append(nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12))
        img = np.zeros((PAGE, PAGE, 5), np.float32)
        mask = np.zeros((PAGE, PAGE), bool)
        if xs:
            x, y = np.concatenate(xs), np.concatenate(ys)
            ok = (x >= 0) & (x < PAGE) & (y >= 0) & (y < PAGE)
            x, y = x[ok], y[ok]
            P, N = np.concatenate(ps)[ok], np.concatenate(ns)[ok]
            if jitter:                               # every sample; a texel is their mean
                key = y * PAGE + x
                r_ = light(P, N, (lambda f, pg=pg: progress(pg, n_pages, f)) if progress else None)
                vals = np.zeros((len(P), 5), np.float64)
                vals[:, 0], vals[:, 1] = r_[0], r_[1]
                if len(r_) > 2 and r_[2] is not None:
                    vals[:, 2:5] = r_[2]
                uk, inv = np.unique(key, return_inverse=True)
                inv = inv.reshape(-1)
                cnt = np.bincount(inv, minlength=len(uk)).astype(np.float64)
                acc = np.stack([np.bincount(inv, vals[:, c], len(uk)) for c in range(5)], 1) / cnt[:, None]
                ty, tx_ = uk // PAGE, uk % PAGE
                img[ty, tx_] = acc
                mask[ty, tx_] = True
                # L_Direct_Edge: texels the samples missed (thin faces) lit at a point of an edge, the face's normal
                ex, ey, eP, eN = edge_points(items, pg, mask)
                if len(ex):
                    r_ = light(eP, eN, None)
                    img[ey, ex, 0], img[ey, ex, 1] = r_[0], r_[1]
                    if len(r_) > 2 and r_[2] is not None:
                        img[ey, ex, 2:5] = r_[2]
                    mask[ey, ex] = True
            else:
                key = y * PAGE + x                       # a texel shared by two triangles: lit once
                _k, first = np.unique(key, return_index=True)
                if dbg:
                    print(f"page {pg}/{n_pages}: raster {time.time() - t0:.1f}s, texels {len(first)}", flush=True)
                r_ = light(P[first], N[first], (lambda f, pg=pg: progress(pg, n_pages, f)) if progress else None)
                sky, sun = r_[0], r_[1]
                img[y[first], x[first], 0] = sky
                img[y[first], x[first], 1] = sun
                if len(r_) > 2 and r_[2] is not None:      # the lamps' static light
                    img[y[first], x[first], 2:5] = r_[2]
                mask[y[first], x[first]] = True
        if dbg:
            print(f"page {pg}: covered {mask.mean():.3f}, boxes {atlas.pages[pg].used / PAGE / PAGE:.3f}", flush=True)
        img, _m = dilate(img, mask, 3)
        hemi = np.clip(img[..., 0] * 255 + 0.5, 0, 255).astype(np.uint8)
        sun = np.clip(img[..., 1] * 255 + 0.5, 0, 255).astype(np.uint8)
        rgb = np.clip(img[..., 2:5] * 255 + 0.5, 0, 255).astype(np.uint8)
        out[pg] = (np.concatenate([rgb, sun[..., None]], -1), np.stack([hemi, hemi, hemi, sun], -1))
    return out
