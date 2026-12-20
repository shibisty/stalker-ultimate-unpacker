"""Cryostasis' characters (Models/characters/actors) in S.T.A.L.K.E.R.:

* people (a Biped: pelvis, head, thighs, upper arms) become stalkers with their own look: the mesh skinned to the
  game's stalker skeleton (core.transfer.human_ogf) with the stalker's bone frames and the person's joint places
  (the game's bind pose is joint places only: its bones carry no rotation). The ship's crew turned by the cold
  (mechanics, guards, prisoners, the muffled ones...) are zombied stalkers - hostile; the rest (the captain, the
  doctor, the polar explorer...) stand as neutral stalkers. The hero (the player's model) is left out;
* dogs and the bear are the game's monsters (its own models): dogs as dogs, the bear as a pseudo-giant;
* fish and anything else with a skeleton stay props in their bind pose.

The game's space is mirrored into X-Ray's (game.MIRROR): a person faces -z and has the left hand at +x then, as the
stalker's bind does, so no turn is needed."""
import math
import os
import re

import numpy as np

from . import atmos as A, game as G

HOSTILE = re.compile(r"mechanic|guard|prisoner|muffled|tulupnik|butcher|welder|fog_man|maninblack|maninred|"
                     r"maninblue|zombie|seaman", re.I)
SKIP = re.compile(r"(^|/)_hero/", re.I)
MONSTERS = [(re.compile(r"(^|/)dogs/", re.I), "monster:dog|pseudodog"),
            (re.compile(r"white_bear|bear", re.I), "monster:gigant|pseudodog|dog")]
NO_TURN = np.eye(3)


def bone_names(bones):
    """the game's Biped names (Bip01Red L Thigh, Bip_Mech01 Pelvis...) -> the stalker's (bip01_l_thigh)"""
    low = [b["name"].lower().strip().replace(" ", "_") for b in bones]
    root = next((n for n in low if n + "_pelvis" in low), None)
    return [("bip01" + n[len(root):]) if root and n.startswith(root) else n for n in low]


def is_person(f):
    names = set(bone_names(f["bones"]))
    if not {"bip01_pelvis", "bip01_head", "bip01_l_thigh", "bip01_l_upperarm"} <= names:
        return False
    nm = bone_names(f["bones"])
    pel = f["bones"][nm.index("bip01_pelvis")]["pos"][1] * G.SCALE
    head = f["bones"][nm.index("bip01_head")]["pos"][1] * G.SCALE
    return pel > 0.6 and head > pel + 0.4                  # upright: not a dog, not a fish


def kind_of(model_path, f):
    """-> ("skip" | "person" | "monster:..." | "prop", community)"""
    if SKIP.search(model_path):
        return "skip", ""
    for rx, sec in MONSTERS:
        if rx.search(model_path):
            return sec, ""
    if f is not None and f["bones"] and is_person(f):
        return "person", "zombied" if HOSTILE.search(model_path) else "stalker"
    return "prop", ""


def skinned_parts(g, f):
    """the person's parts in X-Ray space with "nor", "bones" (n, 2) and "weights" (n, 2) per vertex"""
    from .scene import _normals
    nb = len(f["bones"])
    out = []
    for b, p in zip(*_blocks_parts(g, f)):
        src = p["src"]
        if b["bone0"] is not None:
            b0 = b["bone0"][src].astype(np.int64)
            b1 = b["bone1"][src].astype(np.int64) if b["bone1"] is not None else np.zeros(len(src), np.int64)
            w0 = b["w0"][src].astype(np.float64) if b["w0"] is not None else np.ones(len(src))
            w1 = b["w1"][src].astype(np.float64) if b["w1"] is not None else np.zeros(len(src))
        elif b["single"] is not None:
            b0, b1 = b["single"][src].astype(np.int64), np.zeros(len(src), np.int64)
            w0, w1 = np.ones(len(src)), np.zeros(len(src))
        else:
            continue
        w1 = np.where(b1 < nb, w1, 0.0)
        bad = b0 >= nb
        b0 = np.where(bad & (w1 > 0), b1, np.where(bad, 0, b0))
        w0 = np.where(bad & (w1 > 0), w1, np.where(bad, 1.0, w0))
        w1 = np.where(bad, 0.0, w1)
        b1 = np.where(b1 < nb, b1, 0)
        s = np.maximum(w0 + w1, 1e-9)
        q = G.xr_part(p)
        q["nor"] = _normals(q["pos"].astype(np.float64), q["idx"]).astype(np.float32)
        q["bones"] = np.stack([b0, b1], 1)
        q["weights"] = np.stack([w0 / s, w1 / s], 1)
        q["texture"] = G.tex_name(p["mat"]["texture"])
        out.append(q)
    return out


def _blocks_parts(g, f):
    """(block of each part, part) with "src": the source vertex of each split vertex"""
    blocks, parts = [], []
    for b in f["blocks"]:
        one = dict(f, blocks=[b])
        for p in A.meshes(one, g.shaders):
            if p["mat"]["hidden"]:
                continue
            blocks.append(b)
            parts.append(p)
    return blocks, parts


def human_model(g, f):
    """-> the model for human_ogf.build: stalker names, the stalker's frames at the person's joints"""
    names = bone_names(f["bones"])
    bones = [{"name": n, "parent": names[b["parent"]] if b["parent"] >= 0 else ""} for n, b in zip(names, f["bones"])]
    return {"bones": bones, "parts": skinned_parts(g, f), "names": names, "turn": NO_TURN}


def with_frames(model, tpl_world):
    """the bind of each bone: the stalker bone's frame (its rotation in the template's bind) at the person's
    joint place (the game keeps no bone rotation)"""
    W = []
    for n, b in zip(model["names"], model["src_bones"]):
        m = np.eye(4)
        if n in tpl_world:
            m[:3, :3] = tpl_world[n][:3, :3]
        m[3, :3] = G.xr_pos(b["pos"])
        W.append(m)
    return dict(model, world=W)


def yaw_of(W):
    """a placement -> the yaw of a person standing there (the person faces -z in its model)"""
    fwd = -np.asarray(W, np.float64)[2, :3]
    return float(math.atan2(fwd[0], fwd[2]))


def write_models(g, keys, tpl, tex, out_gamedata):
    """{model path} -> {model path: visual "cryostasis\\\\actors\\\\..."} (OGF files in gamedata/meshes)"""
    from ...core.transfer import human_ogf
    tw = human_ogf.stalker_world(tpl)
    vis = {}
    for path in sorted(keys):
        u = g.read("models/" + path)
        f = A.read(u) if u else None
        if f is None:
            vis[path] = None
            continue
        m = human_model(g, f)
        m["src_bones"] = f["bones"]
        m = with_frames(m, tw)
        for p in m["parts"]:
            tex.use(p["mat"]["texture"], p["mat"])
        try:
            data, _rep = human_ogf.build(m, tpl, lambda t: t)
        except ValueError:
            vis[path] = None
            continue
        rel = "cryostasis/" + re.sub(r"\.cmf$", "", path, flags=re.I).replace("characters/", "")
        pth = os.path.join(out_gamedata, "meshes", *rel.split("/")) + ".ogf"
        os.makedirs(os.path.dirname(pth), exist_ok=True)
        with open(pth, "wb") as fo:
            fo.write(data)
        vis[path] = rel.replace("/", "\\")
    return vis
