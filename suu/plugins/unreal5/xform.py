"""UE transforms as 4×4 matrices by rows (row vector × M, translation in the last row), UE axes and units (cm):
FRotator (Pitch, Yaw, Roll in degrees) as UE builds its rotation matrix; scale, then rotation, then translation."""
import numpy as np

IDENTITY = np.eye(4)


def transforms(loc, rot, scale):
    """batched: loc, rot, scale (k, 3) -> (k, 4, 4)"""
    loc, rot, scale = (np.asarray(x, np.float64).reshape(-1, 3) for x in (loc, rot, scale))
    r = np.radians(rot)
    sp, cp, sy, cy, sr, cr = np.sin(r[:, 0]), np.cos(r[:, 0]), np.sin(r[:, 1]), np.cos(r[:, 1]), np.sin(r[:, 2]), np.cos(r[:, 2])
    k = len(loc)
    M = np.zeros((k, 4, 4))
    M[:, 0, :3] = np.stack([cp * cy, cp * sy, sp], 1) * scale[:, :1]
    M[:, 1, :3] = np.stack([sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp], 1) * scale[:, 1:2]
    M[:, 2, :3] = np.stack([-(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp], 1) * scale[:, 2:3]
    M[:, 3, :3] = loc
    M[:, 3, 3] = 1
    return M


def transform(loc, rot, scale):
    return transforms(loc, rot, scale)[0]


def vec(v, d):
    return [float(x) for x in v] if isinstance(v, (list, tuple)) and len(v) == 3 and \
        all(isinstance(x, (int, float)) for x in v) else d


def local_of(p):
    return transform(vec(p.get("RelativeLocation"), [0, 0, 0]), vec(p.get("RelativeRotation"), [0, 0, 0]),
                     vec(p.get("RelativeScale3D"), [1, 1, 1]))


def normalized_rows(P, no_rot, no_scale):
    """rows 0..2 of a parent matrix without its rotation and/or scale"""
    out = np.zeros((3, 3))
    for i in range(3):
        ln = np.linalg.norm(P[i, :3]) or 1.0
        if no_rot:
            out[i, i] = 1.0 if no_scale else ln
        else:
            out[i] = P[i, :3] / ln if no_scale else P[i, :3]
    return out
