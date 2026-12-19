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
    "metro2033": "Metro 2033 (4A Engine)",
    "metro2033_redux": "Metro 2033 Redux (4A Engine)",
    "metro_ll": "Metro: Last Light (4A Engine)",
    "metro_ll_redux": "Metro: Last Light Redux (4A Engine)",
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

    fa = next((a for a in vfs.archives if getattr(a, "kind", "") == "4a" and getattr(a, "game", None)), None)
    if fa is not None:                        # Metro: content.vfi / content.vfx
        return pick(fa.game)
    if "stalker2-x64.cmd" in blob or "xr2-dsgn" in blob or has("xr2-dsgn/resources") or \
            (has("resources/exported/models") and has("resources/sources/material_instances")) or \
            (has("exported/models") and has("sources/material_instances")):
        return pick("s2_2011")
    m = re.search(r"build[ _-]?(\d{3,4})", src.lower())
    if "anomaly" in blob or has("bin/anomalydx11.exe") or has("bin/anomalydx9.exe"):
        v = re.search(r"anomaly[ _-]?v?(\d+\.\d+(?:\.\d+)?)", blob)
        return pick("anomaly", v.group(1) if v else "")
    # OGSR: a single monolithic bin_x64/xrEngine.exe (no xrCore.dll beside it); editions for SoC and for CoP
    if "ogsr" in blob or ("bin_x64/xrengine.exe" in blob and "bin_x64/xrcore.dll" not in blob):
        ed = "CoP" if re.search(r"cop.?edition", blob) else "SoC" if re.search(r"sh?oc.?edition", blob) else ""
        if not ed:
            ed = "CoP" if has("gamedata/configs") else "SoC" if has("gamedata/config") else ""
        return pick("ogsr", ed)
    if "ixray" in blob or "ix-ray" in blob or "ixr_addons" in blob or "bin/xrabstractions.dll" in blob:
        return pick("ixray")
    if "lost alpha" in blob or "lostalpha" in blob or "lost_alpha" in blob or "ladc" in blob:
        dc = re.search(r"lost.?alpha.?dc|\bladc|developer.?s.?cut", blob) or has("gamedata/levels.db0")
        return pick("la", "Developer's Cut" if dc else "")
    if re.search(r"\bolr\b|oblivion.?lost.?remake", blob):
        return pick("olr")
    if any(n.endswith((".pak", ".utoc", ".ucas")) for n in names) or "stalker2" in blob:
        return pick("s2")
    # Enhanced Edition (2025, x64, DX12): fsgame_soc / _cs / _cop.ltx beside xrEngine.exe and the DLSS / FidelityFX
    # libraries; its install folders end with " - EE"
    ee_part = {"/fsgame_soc.ltx": "Shadow of Chornobyl", "/fsgame_cs.ltx": "Clear Sky", "/fsgame_cop.ltx": "Call of Prypiat"}
    part = next((v for k, v in ee_part.items() if k in blob), "")
    if "enhanced" in blob or re.search(r" - ee\b|_ee\b", src.lower()) or \
            (part and "/xrengine.exe" in blob and ("/sl.dlss.dll" in blob or "/amd_fidelityfx_dx12.dll" in blob)):
        return pick("ee", part)
    if m:
        return pick("build", m.group(1))
    if any(a.info.get("layout") in ("xrp", "xp", "build") for a in vfs.archives):
        return pick("build")
    # Shadow of Chernobyl: the region by the key of its archive tables (the world and the Russian editions share the
    # engine and the levels; they differ in voices, texts and patches)
    keys = {a.info.get("encrypted") for a in vfs.archives} - {None, ""}
    region = {"ww": "WW", "ru": "RU"}.get(next(iter(keys))) if len(keys) == 1 else ""
    for base in ("gamedata/levels/", "levels/"):
        if has(base + "zaton") or has(base + "jupiter"):
            return pick("cop")
        if has(base + "marsh") or has(base + "red_forest"):
            return pick("cs")
        if has(base + "l01_escape"):
            return pick("soc", region)
    if keys:
        return pick("soc", region)
    return "", ""
