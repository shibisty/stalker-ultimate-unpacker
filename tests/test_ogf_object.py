import numpy as np

from suu.core import ogf_object, ogf_write, sdk


def test_rigid_ogf_to_object():
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float32)
    parts = [{"pos": P, "nor": np.tile([0, 0, 1], (4, 1)).astype(np.float32), "uv": P[:, :2].copy(),
              "idx": np.array([[0, 1, 2], [1, 3, 2]]), "texture": "a\\b", "shader": "models\\model"}]
    data = ogf_write.write_rigid(parts, "objects\\small_box", 2.0, "body")
    obj, kind = ogf_object.convert(data)
    assert obj is not None and kind == "skeleton_rigid"
    o = sdk.read_object(obj)
    assert o["flags"] & sdk.EO_DYNAMIC
    assert [s["texture"] for s in o["surfaces"]] == ["a\\b"]
    assert len(o["meshes"]) == 1 and len(o["meshes"][0]["faces"]) == 2
    np.testing.assert_allclose(o["meshes"][0]["pos"], P)
