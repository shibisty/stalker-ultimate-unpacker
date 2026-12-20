import struct

import numpy as np

from suu.plugins.survarium import vostok as V


def _cfg():
    """root table {name: "abc", n: 7, v: [1, 2, 3], a: [5]} as Vostok's binary config"""
    nodes, strs = [], b""
    names = {}

    def s(t):
        nonlocal strs
        if t not in names:
            names[t] = len(strs)
            strs += t.encode() + b"\0"
        return names[t]
    for t in ("", "name", "n", "v", "a", "abc"):
        s(t)
    base_nodes = 7 * 16
    vec_at = base_nodes
    str_at = vec_at + 12
    root = struct.pack("<IBBHI4x", 16, 0, 0x30, 4, 0)
    kids = [struct.pack("<IBBHI4x", str_at + names["abc"], 0, 0x50, 0, str_at + names["name"]),
            struct.pack("<iBBHI4x", 7, 0, 0x10, 0, str_at + names["n"]),
            struct.pack("<IBBHI4x", vec_at, 0, 0x70, 0, str_at + names["v"]),
            struct.pack("<IBBHI4x", 16 * 6, 0, 0x40, 1, str_at + names["a"])]
    item = struct.pack("<iBBHI4x", 5, 0, 0x10, 0, 0)
    pad = struct.pack("<IBBHI4x", 0, 0, 0, 0, 0)
    return root + b"".join(kids) + pad + item + struct.pack("<3f", 1, 2, 3) + strs


def test_config():
    c = V.parse_config(_cfg())
    assert c == {"name": "abc", "n": 7, "v": [1.0, 2.0, 3.0], "a": [5]}


def test_placement():
    W = V.placement([1, 2, 3], [0, 0, 0], [2, 2, 2])
    assert np.allclose(W[:3, :3], np.eye(3) * 2) and np.allclose(W[3, :3], [1, 2, 3])
    R = V.euler_matrix([0, np.pi / 2, 0])
    assert np.allclose(np.linalg.det(R), 1.0)
