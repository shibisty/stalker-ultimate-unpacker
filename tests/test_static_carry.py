"""Carrying the original's light that the decompiled scene has no lamps for (static-only and $hemi lamps)."""
import numpy as np

from suu.core import static_carry as sc


def test_nearest_point_decides():
    """a dark original point next to a lit one keeps our point dark: light does not spread past it"""
    pos = np.array([[0.0, 0, 0], [0.3, 0, 0]])
    nor = np.array([[0.0, 1, 0], [0.0, 1, 0]])
    C = sc.Carry(pos, nor, np.array([[0.5, 0.4, 0.3, 0.2], [0, 0, 0, 0]]))
    out = C.at(np.array([[0.05, 0, 0], [0.28, 0, 0], [0.05, 0, 0], [2.0, 0, 0]]),
               np.array([[0.0, 1, 0], [0.0, 1, 0], [0.0, -1, 0], [0.0, 1, 0]]))
    assert np.allclose(out[0], [0.5, 0.4, 0.3, 0.2])
    assert np.allclose(out[1], 0)                 # nearer to the dark one
    assert np.allclose(out[2], 0)                 # facing the other way
    assert np.allclose(out[3], 0)                 # too far from both


def test_rust_and_numpy_agree_on_single_points():
    rng = np.random.default_rng(1)
    pos = rng.uniform(0, 5, (2000, 3))
    nor = np.tile([0.0, 1.0, 0.0], (2000, 1))
    C = sc.Carry(pos, nor, rng.random((2000, 2)))
    P = pos[:300] + rng.normal(0, 0.01, (300, 3))
    a = C.at(P, nor[:300])
    C._near = None
    b = C.at(P, nor[:300])
    same = np.all(np.isclose(a, b), axis=1)
    assert same.mean() > 0.95                      # numpy looks at 4 points per cell, Rust at all of them


def test_ambient_of_snaps_to_the_library():
    """the original's factor = 0.5 x (own sky + vert_ambient): 0.05 above ours without ambient -> 0.1"""
    rng = np.random.default_rng(2)
    pos = rng.uniform(-1, 1, (200, 3))
    ours0 = rng.uniform(0, 0.4, 200)
    orig = (pos.copy(), ours0 + 0.05 + rng.normal(0, 0.004, 200))
    assert sc.ambient_of(pos, ours0, orig) == 0.1
    assert sc.ambient_of(pos, ours0, (pos.copy(), ours0)) == 0.0
    assert sc.ambient_of(pos, ours0, (pos[:10] + 5, ours0[:10])) is None      # no common vertices


def test_leaf_sides_share_light():
    from suu.core import xrlc_light as xl
    Y = np.array([[0.8, 0.6], [0.2, 0.1], [0.5, 0.5]])
    out = xl.translucency(Y, np.array([1, 1, 2]), np.array([0.4, 0.4, 0.4]))
    assert np.allclose(out[0], [0.8, 0.6])                  # the lit side keeps its light
    assert np.allclose(out[1], [0.2 + 0.6 * 0.4, 0.1 + 0.5 * 0.4])
    assert np.allclose(out[2], [0.5, 0.5])                  # alone at its place


def test_ring_smoothing():
    """u_SmoothVertColors: a lone bright vertex spreads over its ring; a uniform mesh stays as it is"""
    from suu.core import xrlc_light as xl
    P = np.array([[0.0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 1]])
    F = np.array([[0, 1, 2], [1, 3, 2]])
    assert np.allclose(xl.smooth_ring(np.full(4, 0.3), F, P), 0.3)
    v = xl.smooth_ring(np.array([1.0, 0, 0, 0]), F, P, 1)
    assert np.isclose(v[0], 1 / 3) and np.isclose(v[3], 0.0) and v[1] > 0
