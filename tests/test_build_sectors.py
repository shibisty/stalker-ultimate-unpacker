"""Sectors of our build's collision faces against the original's (SoC escape).

The game takes the camera's sector from the collision face under it and draws from that sector through the portals.
A face with a wrong sector (bush collision once got sector 0, a small room) makes the level vanish when the player
stands on it. SUU_REF: the original level.cform; SUU_BUILT: our build's."""
import os

import numpy as np
import pytest

from conftest import game_ref
from suu.core import cform


def faces(path):
    _ver, v, f, _stride = cform.parse(open(path, "rb").read())
    return v[f[:, :3]].mean(1), f[:, 3] >> 16


def test_cform_sectors_match_the_original():
    scipy = pytest.importorskip("scipy.spatial")
    ref = game_ref("level.cform")
    built = os.path.join(os.environ.get("SUU_BUILT", ""), "level.cform")
    if not os.path.isfile(built):
        pytest.skip("our build of escape: set SUU_BUILT")
    co, so = faces(ref)
    cn, sn = faces(built)
    d, j = scipy.cKDTree(co).query(cn, distance_upper_bound=0.05)
    ok = np.isfinite(d)
    assert ok.mean() > 0.7
    wrong = ok & (so[np.where(ok, j, 0)] != sn)
    assert wrong.sum() < 100, f"{wrong.sum()} faces in another sector than the original's"   # 2026-12-18: 34
