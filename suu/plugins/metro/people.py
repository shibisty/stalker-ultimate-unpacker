"""Metro's people as S.T.A.L.K.E.R. stalkers: who is a person (a Biped skeleton with skinned parts), where they stand,
and their models rebuilt on the game's stalker skeleton (human_ogf). The spawning is core.transfer.npc."""
import math
import os

import numpy as np

SKIP = {"PLAYER", "PLAYERS_HANDS", "PLAYERS_KNIFE", "PLAYER_MAP"}


def is_person(model):
    names = {b["name"].lower() for b in (model or {}).get("bones") or []}
    return "bip01_pelvis" in names and "bip01_head" in names and any("bones" in p for p in model.get("parts") or [])


def people(placed, model_of):
    """-> [(id, position, yaw, model file, preset)]"""
    out = []
    for e, W, f, preset in placed:
        if e["cls"] in SKIP or e.get("parent", 0xFFFF) != 0xFFFF:
            continue
        d = model_of(f)
        if not is_person(d):
            continue
        W = np.asarray(W, np.float64)
        fwd = W[2, :3]
        out.append((int(e["id"]), [float(v) for v in W[3, :3]], float(math.atan2(fwd[0], fwd[2])), f, preset or ""))
    return out


def write_models(items, model_of, tpl, tex, tex_name, out_gamedata):
    """the people's models as stalker OGFs (meshes/metro/<file>.ogf) -> {model key: visual name}"""
    from ...core.transfer import human_ogf
    from . import foura_model
    vis = {}
    for _id, _pos, _yaw, f, preset in items:
        key = f + ("@" + preset if preset else "")
        if key in vis:
            continue
        d = model_of(f)
        pre = next((p for p in d.get("presets") or [] if p["name"].lower() == preset), None) if preset else None
        parts = [p for p in foura_model.apply_preset(d["parts"], pre)
                 if not foura_model.COLLISION_RE.search(p.get("surface") or "")
                 and not foura_model.HIDDEN_TEX_RE.search(p["texture"])]
        for p in parts:
            tex.use(p["texture"], True)
        try:
            data, _rep = human_ogf.build(dict(d, parts=parts), tpl, tex_name)
        except ValueError:
            vis[key] = None
            continue
        rel = "metro/" + key.replace("@", "_")
        pth = os.path.join(out_gamedata, "meshes", *rel.split("/")) + ".ogf"
        os.makedirs(os.path.dirname(pth), exist_ok=True)
        with open(pth, "wb") as fo:
            fo.write(data)
        vis[key] = rel.replace("/", "\\")
    return vis


