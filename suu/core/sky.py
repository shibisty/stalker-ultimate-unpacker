"""Skies of the game: the weathers (their hours name a cube map with a colour and a turn) and the cube maps in
textures/sky. Weather files: CoP configs/environment/weathers/*.ltx and weather_effects/*.ltx (a file per weather, a
section per hour); SoC, CS and the builds an environment.ltx whose [weathers] names a section per weather that lists
its hours."""
import os

from .sdk import parse_ltx

CANDIDATE_FILES = ["environment.ltx", "config/environment.ltx", "configs/environment.ltx", "config/weathers/environment.ltx",
                   "configs/weathers/environment.ltx"]
CANDIDATE_DIRS = ["configs/environment/weathers", "configs/environment/weather_effects", "config/weathers", "configs/weathers"]


def _entry(group, label, sect):
    tex = sect.get("sky_texture", "").strip()
    if not tex:
        return None
    try:
        col = tuple(float(x) for x in sect.get("sky_color", "1,1,1").replace(" ", "").split(",")[:3])
    except ValueError:
        col = (1.0, 1.0, 1.0)
    try:
        rot = float(sect.get("sky_rotation", "0").split(",")[0])
    except ValueError:
        rot = 0.0
    return {"group": group, "label": label, "texture": tex.replace("/", "\\"), "color": col, "rotation": rot}


def catalog(read, listdir):
    """read(path from gamedata) -> bytes or None; listdir(path) -> file names. -> [entry] (group, label, texture,
    color, rotation); the plain cube maps of textures/sky under the group "" ."""
    out, seen = [], set()

    def text(path):
        b = read(path)
        return b.decode("cp1251", "replace") if b else None
    files = [p for p in CANDIDATE_FILES]
    for d in CANDIDATE_DIRS:
        for n in sorted(listdir(d) or []):
            if n.lower().endswith(".ltx"):
                files.append(d + "/" + n)
    for path in files:
        if path in seen:
            continue
        seen.add(path)
        t = text(path)
        if not t or "sky_texture" not in t:
            continue
        ltx = parse_ltx(t)
        stem = os.path.splitext(os.path.basename(path))[0]
        if "weathers" in ltx and os.path.basename(path).lower() == "environment.ltx":
            for weather, sect_name in ltx["weathers"].items():
                hours = ltx.get(sect_name.strip(), {})
                for hour, sname in sorted(hours.items()):
                    e = _entry(weather, hour, ltx.get(sname.strip(), {}))
                    if e:
                        out.append(e)
            continue
        for sname, sect in ltx.items():
            e = _entry(stem, sname, sect)
            if e:
                out.append(e)
    for n in sorted(listdir("textures/sky") or []):
        if n.lower().endswith(".dds") and "cube" in n.lower():
            out.append({"group": "", "label": n[:-4], "texture": "sky\\" + n[:-4], "color": (1.0, 1.0, 1.0),
                        "rotation": 0.0})
    return out
