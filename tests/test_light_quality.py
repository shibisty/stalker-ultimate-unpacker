"""The static light of our xrLC against the original SoC escape ("etalon": tests/ref/soc_escape_light.npz, taken by
scripts/make_light_ref.py from the game's own level).

SUU_BUILT: a folder with our build of escape (level, level.geom, lmap#*.dds) - made from the decompiled escape
with no edits. The thresholds are what the build reached when they were set: a change that makes the light worse
than that fails here."""
import os

import numpy as np
import pytest

from conftest import REF, game_ref
from suu.core import light_probe

REF_FILE = os.path.join(REF, "soc_escape_light.npz")
LM_SUN, LM_HEMI, LM_RGB = 3, 4, slice(0, 3)
VX_HEMI, VX_SUN = 3, 4


def reference():
    z = np.load(REF_FILE)
    return {k: {"pos": z[k + "_pos"].astype(np.float64), "nor": z[k + "_nor"].astype(np.float64),
                "ch": z[k + "_ch"].astype(np.float32) / 255.0} for k in ("lm", "vx", "tree")}


def test_reference_is_sane():
    ref = reference()
    for k, d in ref.items():
        assert len(d["pos"]) > 5000, k
    # what the original bakes: sunlit texels hold 127 whatever their angle; _1 and _2 carry the same sun
    lm = ref["lm"]["ch"]
    lit = lm[:, LM_SUN] > 0.1
    assert abs(np.median(lm[lit, LM_SUN]) - 0.498) < 0.01
    assert np.allclose(lm[:, LM_SUN], lm[:, 7], atol=0.02)


@pytest.fixture(scope="module")
def built():
    d = os.environ.get("SUU_BUILT", "")
    if not d or not os.path.isfile(os.path.join(d, "level.geom")):
        pytest.skip("our build of escape: set SUU_BUILT")
    return light_probe.probe(d)


def stats(ref, ours, kind):
    c = light_probe.compare(ref[kind], ours[kind])
    assert c["matched"] > 0.4 * c["n"], "too few points matched: not a build of escape?"
    return c, ref[kind]["ch"][c["idx"]], ours[kind]["ch"][c["j"]]


def test_lightmaps(built):
    c, a, b = stats(reference(), built, "lm")
    # 2026-12-18: hemi corr 0.80 mae 0.054 bias -0.011; sun corr 0.70 mae 0.041; lamps corr 0.80
    assert c["corr"][LM_HEMI] > 0.78
    assert c["mae"][LM_HEMI] < 0.06
    assert abs(c["bias"][LM_HEMI]) < 0.03
    assert c["corr"][LM_SUN] > 0.67
    assert abs(c["bias"][LM_SUN]) < 0.025
    assert c["corr"][LM_RGB].min() > 0.7
    # shadows where the original has them (6.3%), light where it has light (3.5%)
    assert ((a[:, LM_SUN] > 0.05) & (b[:, LM_SUN] < 0.01)).mean() < 0.07
    assert ((a[:, LM_SUN] < 0.01) & (b[:, LM_SUN] > 0.05)).mean() < 0.05


def test_vertex_lit(built):
    c, _a, _b = stats(reference(), built, "vx")
    # 2026-12-18: hemi corr 0.97 mae 0.050; sun corr 0.85 (props in a bunker no longer glow)
    assert c["corr"][VX_HEMI] > 0.95
    assert c["mae"][VX_HEMI] < 0.06
    assert c["corr"][VX_SUN] > 0.83


def test_trees(built):
    c, _a, b = stats(reference(), built, "tree")
    # 2026-12-18: hemi corr 0.79 mae 0.076 bias 0.000; sun corr 0.75 mae 0.072
    assert c["mae"][VX_HEMI] < 0.09
    assert c["corr"][VX_HEMI] > 0.75
    assert abs(c["bias"][VX_HEMI]) < 0.04
    assert c["corr"][VX_SUN] > 0.7
    assert b[:, VX_HEMI].std() > 0.05            # shaded inside the crown, not one value for the whole tree


def test_base_densities():
    """the original's lightmap density per texture comes back as xrLC's shader densities (1, 0.5, 0.3, 0.1)"""
    from suu.core import xrlc
    lv, ge = game_ref("level", "level.geom")
    d = xrlc.base_densities(open(lv, "rb").read(), open(ge, "rb").read(), 10.0)
    assert len(d) > 50
    assert d["prop\\prop_barbwire3"] < 0.15 and d["ston\\ston_floor_04"] > 0.8


def test_bunker(built):
    """Sidorovich's bunker: lit by lamps (some static-only, carried over from the original), no sky, no sun"""
    ref = reference()
    lo, hi = np.array([-262, -27, -142]), np.array([-238, -17, -122])
    for kind, hemi in (("lm", LM_HEMI), ("vx", VX_HEMI)):
        c, a, b = stats(ref, built, kind)
        p = ref[kind]["pos"][c["idx"]]
        m = ((p > lo) & (p < hi)).all(1)
        assert m.sum() > 50
        assert b[m, hemi].mean() < 0.05                       # 2026-12-18: 0.006 lightmaps, 0.029 vertices
        assert abs(b[m, :3].mean() - a[m, :3].mean()) < 0.03  # the lamps' light as much as the original's
