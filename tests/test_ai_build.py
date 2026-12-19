"""A whole AI grid grown from seeds, and a new level added to the game graph (synthetic geometry and graph)."""
import struct

import numpy as np

from suu.core import ai_build, ai_map, game_graph as gg, level_register as lr, raycast


def _mesh():
    V, T = [], []

    def quad(a, b, c, d):
        i = len(V)
        V.extend([a, b, c, d])
        T.extend([[i, i + 1, i + 2], [i, i + 2, i + 3]])
    quad([0, 0, 0], [0, 0, 20], [20, 0, 20], [20, 0, 0])
    quad([5, 0.3, 5], [5, 0.3, 8], [8, 0.3, 8], [8, 0.3, 5])        # a step up 0.3 m
    quad([12, 0, -1], [12, 3, -1], [12, 3, 21], [12, 0, 21])         # a wall across x = 12
    quad([14, 0, 2], [14, 0, 6], [18, 0, 6], [18, 0, 2])             # beyond the wall: unreachable
    return raycast.Mesh(np.array(V, np.float32), np.array(T, np.uint32))


def test_grow_from_a_seed():
    ai, rep = ai_build.build(_mesh(), [[2, 0, 2]], 8, cover_rays=8)
    P = ai.positions()
    assert rep["seeded"] == 1 and ai.count > 300
    assert P[:, 0].max() < 12 and (P[:, 1] > 0.2).sum() > 10      # stopped by the wall, went up the step
    assert np.all(np.diff(ai.xz) >= 0)                             # the engine's order
    back = ai_map.LevelAI(ai.to_bytes())
    assert np.array_equal(back.links, ai.links) and back.count == ai.count
    # links are both ways
    L = ai.links
    for d in range(4):
        has = np.nonzero(L[:, d] != ai_map.NONE)[0]
        assert np.all(L[L[has, d], (d + 2) % 4] == has)


def _graph():
    """a SoC-like graph: one level, two vertices linked, one death point each"""
    V = np.zeros(2, gg.VERTEX)
    V["lp"] = [[0, 0, 0], [10, 0, 0]]
    V["gp"] = V["lp"] + 100
    V["ln"] = [1, 1 | (5 << 8)]
    V["nc"], V["dc"] = 1, 1
    V["eo"] = [2 * 42, 2 * 42 + 6]
    V["po"] = [2 * 42 + 12, 2 * 42 + 12 + 20]
    E = np.zeros(2, gg.EDGE)
    E["v"], E["d"] = [1, 0], [10, 10]
    D = np.zeros(2, gg.POINT)
    guid = bytes(range(16))
    head = struct.pack("<BHII", 8, 2, 2, 2) + guid + b"\x01" + b"l01\0" + struct.pack("<3f", 100, 100, 100) + b"\x01" \
        + b"level01\0" + bytes(16)
    return head + V.tobytes() + E.tobytes() + D.tobytes()


def test_register_in_soc():
    ai, _ = ai_build.build(_mesh(), [[2, 0, 2]], 8, cover_rays=0)
    ltx = b"[levels]\r\n\tlevel01\r\n\r\n[level01]\r\n name = l01\r\n"
    files = {"game.graph": _graph(), "config/game_levels.ltx": ltx}
    out, rep = lr.register(files.get, "metro_x", ai, [2, 0, 2], "soc")
    g = gg.GameGraph(out["game.graph"])
    assert [lv["name"] for lv in g.levels] == ["l01", "metro_x"] and rep["level_id"] == 200
    vs = g.level_vertices(200)
    assert len(vs) == rep["graph_points"] and vs[0] == 2
    assert np.allclose(g.vertices["lp"][vs[0]], ai.positions()[g.nodes()[vs[0]]])
    assert list(g.edges["v"][g.vertex_edges(0)]) == [1]                  # the old level's links stay
    for v in range(len(g.vertices)):
        assert g.vertex_edges(v).max(initial=0) < len(g.edges)
        assert g.vertex_points(v).max(initial=0) < len(g.points)
    ct = gg.CrossTable.parse_gct(out["levels/metro_x/level.gct"])
    assert len(ct.cells) == ai.count and ct.level_guid == ai.guid and ct.game_guid == g.guid
    text = out["config/game_levels.ltx"].decode("cp1251")
    assert "\tlevel200" in text.split("[level01]")[0] and "[level200]" in text and "name   = metro_x" in text
    # again: replaced, not added twice
    files.update(out)
    out2, rep2 = lr.register(files.get, "metro_x", ai, [2, 0, 2], "soc")
    g2 = gg.GameGraph(out2["game.graph"])
    assert len(g2.levels) == 2 and len(g2.vertices) == len(g.vertices) and rep2["level_id"] == 200
    assert out2["config/game_levels.ltx"].decode("cp1251").count("[level200]") == 1
