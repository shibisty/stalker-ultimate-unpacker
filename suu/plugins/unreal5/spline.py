"""SplineMeshComponent: a static mesh bent along one Hermite segment (UE's USplineMeshComponent::CalcSliceTransform).
Positions along the forward axis map to 0..1 of the segment; the cross-section is placed in the frame built from the
spline direction and the up vector, with roll, scale and offset interpolated between the ends. A port of gmvjs
@gmvjs/unreal5 spline.ts (numpy). Parts are in UE axes (cm)."""
import numpy as np


def _v3(v, d):
    return np.array([float(x) for x in v[:3]]) if isinstance(v, (list, tuple)) and len(v) >= 3 else np.array(d, float)


def _v2(v, d):
    return np.array([float(x) for x in v[:2]]) if isinstance(v, (list, tuple)) and len(v) >= 2 else np.array(d, float)


def params(p):
    s = p.get("SplineParams") or {}
    ax = str(p.get("ForwardAxis") or "X")
    bmin, bmax = float(p.get("SplineBoundaryMin") or 0), float(p.get("SplineBoundaryMax") or 0)
    return {"sp": _v3(s.get("StartPos"), [0, 0, 0]), "st": _v3(s.get("StartTangent"), [100, 0, 0]),
            "ep": _v3(s.get("EndPos"), [100, 0, 0]), "et": _v3(s.get("EndTangent"), [100, 0, 0]),
            "ss": _v2(s.get("StartScale"), [1, 1]), "es": _v2(s.get("EndScale"), [1, 1]),
            "sr": float(s.get("StartRoll") or 0), "er": float(s.get("EndRoll") or 0),
            "so": _v2(s.get("StartOffset"), [0, 0]), "eo": _v2(s.get("EndOffset"), [0, 0]),
            "fwd": 1 if ax.endswith("Y") else 2 if ax.endswith("Z") else 0,
            "up": _v3(p.get("SplineUpDir"), [0, 0, 1]),
            "boundary": (bmin, bmax) if bmin != bmax else None, "smooth": p.get("bSmoothInterpRollScale") is True}


def _norm(a):
    ln = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.where(ln > 0, ln, 1)


def frames(s, t):
    """slice frames at alphas t (n,): origin, direction, cross-section X and Y (scaled)"""
    t = np.asarray(t, np.float64)[:, None]
    t2, t3 = t * t, t * t * t
    h = [2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2]
    d = [6 * t2 - 6 * t, 3 * t2 - 4 * t + 1, -6 * t2 + 6 * t, 3 * t2 - 2 * t]
    pos = h[0] * s["sp"] + h[1] * s["st"] + h[2] * s["ep"] + h[3] * s["et"]
    dr = d[0] * s["sp"] + d[1] * s["st"] + d[2] * s["ep"] + d[3] * s["et"]
    bad = np.linalg.norm(dr, axis=1) == 0
    dr[bad] = [1, 0, 0]
    dr = _norm(dr)
    bx = _norm(np.cross(s["up"][None, :], dr))
    by = _norm(np.cross(dr, bx))
    k = t * t * (3 - 2 * t) if s["smooth"] else t
    roll = s["sr"] + (s["er"] - s["sr"]) * k
    c, sn = np.cos(roll), np.sin(roll)
    off = s["so"] + (s["eo"] - s["so"]) * k
    sc = s["ss"] + (s["es"] - s["ss"]) * k
    X = c * bx - sn * by
    Y = c * by + sn * bx
    return pos + off[:, :1] * bx + off[:, 1:] * by, dr, X * sc[:, :1], Y * sc[:, 1:]


def bend(parts, s):
    """copies of mesh parts (pos, nor in UE axes, component space) bent along the spline"""
    f = s["fwd"]
    a, b = (f + 1) % 3, (f + 2) % 3
    if s["boundary"]:
        lo, hi = s["boundary"]
    else:
        lo = min(float(p["pos"][:, f].min()) for p in parts)
        hi = max(float(p["pos"][:, f].max()) for p in parts)
    span = (hi - lo) or 1.0
    out = []
    for p in parts:
        P = np.asarray(p["pos"], np.float64)
        N = np.asarray(p["nor"], np.float64)
        o, dr, X, Y = frames(s, (P[:, f] - lo) / span)
        pos = o + P[:, a:a + 1] * X + P[:, b:b + 1] * Y
        nor = _norm(N[:, f:f + 1] * dr + N[:, a:a + 1] * X + N[:, b:b + 1] * Y)
        q = dict(p)
        q["pos"], q["nor"] = pos, nor
        out.append(q)
    return out
