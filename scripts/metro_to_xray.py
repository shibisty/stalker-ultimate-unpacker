"""Metro level -> X-Ray SDK scene (rawdata) + textures (gamedata), and, with --build, our xrLC's build of it.

    python scripts/metro_to_xray.py "<Metro 2033 folder>" maps/l04_riga metro_riga "<S.T.A.L.K.E.R. folder>" <out> \
        [--target soc|cs|cop] [--build] [--draft]

<out>/rawdata and <out>/gamedata are written (the scene, the textures, then the level's files, its AI grid, and the
game graph / game_levels.ltx with the level added: copy <out>/gamedata over the game's, then `jump_to_level <name>`). The target game's
folder gives shaders_xrlc.xr and gamemtl.xr (from its gamedata or archives)."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from suu.core import transfer, xrlc  # noqa: E402
from suu.plugins.metro import scene as metro_scene  # noqa: E402
from suu.core.vfs import VFS  # noqa: E402


def reader(v, prefixes):
    def read(p):
        p = p.replace("\\", "/")
        for pre in prefixes:
            n = v.find(pre + p)
            if n is not None and not n.is_dir:
                try:
                    return n.read()
                except (OSError, ValueError):
                    return None
        return None
    return read


def disk_reader(root):
    def read(p):
        f = os.path.join(root, *p.replace("\\", "/").split("/"))
        return open(f, "rb").read() if os.path.isfile(f) else None
    return read


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("metro")
    ap.add_argument("level", help="maps/<level> (Redux: maps/2033/<level>)")
    ap.add_argument("name", help="the X-Ray level's name")
    ap.add_argument("stalker")
    ap.add_argument("out")
    ap.add_argument("--target", default="soc", choices=("soc", "cs", "cop"))
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--draft", action="store_true", help="the build at the lowest quality (a quick look)")
    a = ap.parse_args()
    t = time.time()
    mv, sv = VFS.mount(a.metro), VFS.mount(a.stalker)
    mread, sread = reader(mv, ("content/", "")), reader(sv, ("gamedata/", ""))
    raw, gd = os.path.join(a.out, "rawdata"), os.path.join(a.out, "gamedata")

    def prog(i, n, what):
        print(f"[{time.time() - t:6.1f}s] {i:.0f}/{n} {what}", flush=True)
    def original(p):
        n = mv.find("content/" + p)
        arc = getattr(n, "archive", None) if n is not None else None
        return arc.read_original(p) if hasattr(arc, "read_original") else None
    rep = metro_scene.convert(mread, a.level.strip("/"), a.name, raw, gd, sread, prog, a.target, original)
    print({k: v for k, v in rep.items() if k != "seeds"}, "seeds:", len(rep.get("seeds", [])))
    if a.build:
        if a.draft:
            os.environ["SUU_BUILD_PARAMS"] = "lm_jitter=1,hemi_quality=1,sun_quality=1"
        own = disk_reader(gd)

        def game(p):
            return own(p) or sread(p)
        files, brep = xrlc.build(disk_reader(raw), game, f"levels/{a.name}.level", f"levels/{a.name}/", prog)
        for k, v in files.items():
            p = os.path.join(gd, *k.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(v)
        print(brep)
        files, grep_ = transfer.game_files(a.name, game, files[f"levels/{a.name}/level.cform"], rep.get("start"),
                                              rep.get("seeds", []), a.target, pickups=rep.get("pickups", ()),
                                              visuals=rep.get("pickup_visuals"), progress=lambda n: print(f"[{time.time() - t:6.1f}s] AI nodes {n}", flush=True)
                                              if n % 5000 < 200 else None)
        for k, v in files.items():
            p = os.path.join(gd, *k.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(v)
        print(grep_)


if __name__ == "__main__":
    main()
