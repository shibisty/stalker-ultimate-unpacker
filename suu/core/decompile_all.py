"""A whole game into rawdata at once: every level as an SDK scene (decompile.decompile) and every model of
meshes/ as an SDK object (rawdata/objects/<path>.object), so the game can be opened and changed in the editor
as its makers had it.

Models: every OGF as ActorEditor's .object (ogf_object): one mesh per OGF child with its texture and engine shader;
skeletons with their bones (rest pose, IK joints, shapes, masses), weights, user data and motion references."""
import os

STATIC_TYPES = {"NORMAL", "HIERARHY", "PROGRESSIVE", "LOD", "TREE_ST", "TREE_PM"}


class Cancelled(Exception):
    pass


def levels_of(read_list):
    """read_list(dir) -> [(name, is folder)]; -> ["levels/<name>/"] holding level and level.geom"""
    out = []
    for name, is_dir in read_list("levels"):
        if not is_dir:
            continue
        kids = {k.lower() for k, _d in read_list(f"levels/{name}")}
        if "level" in kids and "level.geom" in kids:
            out.append(f"levels/{name}/")
    return out


SKIP_KINDS = ("particle_effect", "particle_group")


def ogf_object(data):
    """OGF bytes -> (.object bytes, kind) or (None, why): static models and skeletons with their bones, weights,
    IK, user data and motion references (ogf_object.convert)"""
    from . import ogf_object as oo
    obj, kind = oo.convert(data)
    if obj is not None and kind in SKIP_KINDS:
        return None, kind
    return obj, kind


def run(read, read_list, out_raw, levels=True, models=True, progress=None, cancelled=None, overwrite=False):
    """read(path from the gamedata root) -> bytes; read_list(dir) -> [(name, is folder)];
    out_raw: the rawdata folder. -> report"""
    from . import decompile

    def check():
        if cancelled and cancelled():
            raise Cancelled()
    rep = {"levels": [], "level_errors": {}, "models": 0, "models_kept": 0, "models_skipped": {}, "model_errors": 0}
    todo_l = levels_of(read_list) if levels else []
    todo_m = []
    if models:
        stack = ["meshes"]
        while stack:
            d = stack.pop()
            for n, is_dir in read_list(d):
                p = f"{d}/{n}"
                if is_dir:
                    stack.append(p)
                elif n.lower().endswith(".ogf"):
                    todo_m.append(p)
        todo_m.sort()
    total = len(todo_l) * 10 + len(todo_m)
    done = 0
    for lv in todo_l:
        check()
        name = lv.rstrip("/").split("/")[-1]
        if not overwrite and os.path.isfile(os.path.join(out_raw, "levels", name + ".level")):
            rep["levels"].append(name + " (kept)")
            done += 10
            continue

        def lp(i, n, what, base=done):
            check()
            if progress:
                progress(base + 10 * i / max(n, 1), total, f"{name}: {what}")
        try:
            decompile.decompile(read, lv, out_raw, lp)
            rep["levels"].append(name)
        except Cancelled:
            raise
        except Exception as e:  # noqa: BLE001 - one level fails, the others go on
            rep["level_errors"][name] = str(e)
        done += 10
    for i, p in enumerate(todo_m):
        if i % 25 == 0:
            check()
            if progress:
                progress(done + i, total, p)
        rel = p[len("meshes/"):-len(".ogf")]
        dst = os.path.join(out_raw, "objects", *rel.split("/")) + ".object"
        if not overwrite and os.path.isfile(dst):
            rep["models_kept"] += 1
            continue
        data = read(p)
        if data is None:
            rep["model_errors"] += 1
            continue
        obj, kind = ogf_object(data)
        if obj is None:
            rep["models_skipped"][kind] = rep["models_skipped"].get(kind, 0) + 1
            continue
        rep.setdefault("kinds", {})
        rep["kinds"][kind] = rep["kinds"].get(kind, 0) + 1
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(obj)
        rep["models"] += 1
    if progress:
        progress(total, total, "")
    return rep
