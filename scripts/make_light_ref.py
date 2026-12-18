"""Takes the reference ("etalon") of a compiled level's static light for tests/test_light_quality.py:
points on its surfaces with the light the original xrLC baked there.

    python scripts/make_light_ref.py <folder with level, level.geom, lmap#*.dds> tests/ref/<name>.npz

Per kind (lm: lightmapped triangles, vx: vertex-lit visuals, tree: trees) up to N random points:
pos, nor (float32), ch (the channels, uint8: lm = lmap _1 rgba + _2 rgba, vx / tree = rgb, hemi, sun)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from suu.core import light_probe  # noqa: E402

N = 15000


def main(src, dst):
    pr = light_probe.probe(src)
    rng = np.random.default_rng(7)
    out = {}
    for kind, d in pr.items():
        k = rng.choice(len(d["pos"]), min(N, len(d["pos"])), replace=False) if len(d["pos"]) else []
        out[kind + "_pos"] = d["pos"][k].astype(np.float32)
        out[kind + "_nor"] = d["nor"][k].astype(np.float16)
        out[kind + "_ch"] = np.clip(d["ch"][k] * 255 + 0.5, 0, 255).astype(np.uint8)
    np.savez_compressed(dst, **out)
    print(dst, os.path.getsize(dst), "bytes", {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main(*sys.argv[1:3])
