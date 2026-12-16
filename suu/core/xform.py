"""X-Ray transforms: Fmatrix::setHPB / getHPB, placement matrices (row vectors: v * M) from position, rotation
and scale and back."""
import math

import numpy as np


def hpb_matrix(h, p, b):
    """X-Ray Fmatrix::setHPB: rows i, j, k of a rotation (row vectors: v * M)."""
    sh, ch, sp, cp, sb, cb = math.sin(h), math.cos(h), math.sin(p), math.cos(p), math.sin(b), math.cos(b)
    cc, cs, sc, ss = ch * cb, ch * sb, sh * cb, sh * sb
    return np.array([[cc - sp * ss, -cp * sb, sp * cs + sc], [sp * sc + cs, cp * cb, ss - sp * cc], [-cp * sh, sp, cp * ch]])


def matrix_hpb(R):
    """Fmatrix::getHPB of a pure rotation."""
    i, j, k = R
    cy = math.sqrt(j[1] * j[1] + i[1] * i[1])
    if cy > 1e-6:
        return -math.atan2(k[0], k[2]), -math.atan2(-k[1], cy), -math.atan2(i[1], j[1])
    return -math.atan2(-i[2], i[0]), -math.atan2(-k[1], cy), 0.0


def decompose(M):
    """4x4 row-vector matrix -> position, (h, p, b) radians, per-axis scale."""
    R = np.array(M[:3, :3], np.float64)
    s = np.linalg.norm(R, axis=1)
    s[s == 0] = 1
    return np.array(M[3, :3], np.float64), matrix_hpb(R / s[:, None]), s


def compose(pos, hpb, scale):
    M = np.eye(4)
    M[:3, :3] = np.asarray(scale, np.float64)[:, None] * hpb_matrix(*hpb)
    M[3, :3] = pos
    return M
