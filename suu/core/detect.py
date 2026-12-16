"""Which game or build is mounted: by the executables of the folder and by the level names in the data."""
import os
import re

GAMES = {
    "soc": "S.T.A.L.K.E.R.: Shadow of Chernobyl",
    "cs": "S.T.A.L.K.E.R.: Clear Sky",
    "cop": "S.T.A.L.K.E.R.: Call of Pripyat",
    "anomaly": "S.T.A.L.K.E.R. Anomaly (X-Ray Monolith)",
    "la": "S.T.A.L.K.E.R.: Lost Alpha",
    "olr": "Oblivion Lost Remake",
    "ogsr": "OGSR Engine",
    "ixray": "IX-Ray",
    "ee": "S.T.A.L.K.E.R. Enhanced Edition",
    "build": "X-Ray build",
    "s2": "S.T.A.L.K.E.R. 2 (Unreal Engine 5)",
    "s2_2011": "S.T.A.L.K.E.R. 2 (2011 prototype, X-Ray 2.0)",
}


def _listing(root):
    names = []
    for sub in ("", "bin", "bins", "bin_x64", "binaries", "runtimes"):
        try:
            names += [(sub + "/" + n).lower() for n in os.listdir(os.path.join(root, sub))]
        except OSError:
            pass
    return names


def detect_game(vfs):
    src = vfs.source
    names = _listing(src) if os.path.isdir(src) else []
    blob = " ".join(names) + " " + src.lower()
    has = lambda p: vfs.find(p) is not None  # noqa: E731

    def pick(gid, extra=""):
        return gid, GAMES[gid] + (f" · {extra}" if extra else "")

    if "stalker2-x64.cmd" in blob or "xr2-dsgn" in blob or has("xr2-dsgn/resources") or \
            (has("resources/exported/models") and has("resources/sources/material_instances")) or \
            (has("exported/models") and has("sources/material_instances")):
        return pick("s2_2011")
    m = re.search(r"build[ _-]?(\d{3,4})", src.lower())
    if "anomaly" in blob:
        return pick("anomaly")
    if "ogsr" in blob:
        return pick("ogsr")
    if "ixray" in blob or "ix-ray" in blob:
        return pick("ixray")
    if "lost alpha" in blob or "lostalpha" in blob or "lost_alpha" in blob or "ladc" in blob:
        dc = re.search(r"lost.?alpha.?dc|\bladc|developer.?s.?cut", blob) or has("gamedata/levels.db0")
        return pick("la", "Developer's Cut" if dc else "")
    if re.search(r"\bolr\b|oblivion.?lost.?remake", blob):
        return pick("olr")
    if any(n.endswith((".pak", ".utoc", ".ucas")) for n in names) or "stalker2" in blob:
        return pick("s2")
    if "enhanced" in blob:
        return pick("ee")
    if m:
        return pick("build", m.group(1))
    if any(a.info.get("layout") in ("xrp", "xp", "build") for a in vfs.archives):
        return pick("build")
    for base in ("gamedata/levels/", "levels/"):
        if has(base + "zaton") or has(base + "jupiter"):
            return pick("cop")
        if has(base + "marsh") or has(base + "red_forest"):
            return pick("cs")
        if has(base + "l01_escape"):
            return pick("soc")
    if any(a.info.get("encrypted") for a in vfs.archives):
        return pick("soc")
    return "", ""
