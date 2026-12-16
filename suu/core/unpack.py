"""Extraction of files and folders to disk."""
import os

from .archive import Py7zArchive, SevenZipCli


def collect(nodes, skip=()):
    """Flat list of (node, relative path) for the selection; folders keep their own name on top.
    A selected archive is unpacked into a folder with its name. `skip`: disk paths not to copy (the archives
    already mounted into the tree: their content is there, copying the packed files too is pointless)."""
    out, seen = [], set()
    skip = {os.path.normcase(p) for p in skip}

    def add(f, rel):
        if id(f) in seen or (f.disk and f.archive is None and os.path.normcase(f.disk) in skip):
            return
        seen.add(id(f))
        out.append((f, rel))

    for n in nodes:
        if n.is_archive:
            for c in n.sorted_children():
                for f, rel in c.walk_files(f"{n.name}/{c.name}"):
                    add(f, rel)
        else:
            for f, rel in n.walk_files(n.name if n.is_dir else ""):
                add(f, rel)
    return out


def safe_join(dest, rel):
    parts = [p for p in rel.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    parts = ["".join("_" if c in '<>:"|?*' else c for c in p) for p in parts]
    return os.path.join(dest, *parts)


def extract(files, dest, progress=None, cancelled=None):
    """Write the files under `dest`. Returns (written, errors). progress(done, total, name)."""
    errors, done = [], 0
    total = len(files)
    groups = {}   # files of a solid 7z read through a table (Anomaly): ask for all of them, one pass cuts them out
    for f, _rel in files:
        if f.archive is not None and f.disk is None and hasattr(f.archive, "prefetch"):
            groups.setdefault(id(f.archive), (f.archive, []))[1].append(f.entry)
    for arc, entries in groups.values():
        arc.prefetch(entries)
    # solid 7z/rar: all files of one archive in one pass
    batches = {}
    for f, rel in files:
        if isinstance(f.archive, (SevenZipCli, Py7zArchive)) and total > 3:
            batches.setdefault(id(f.archive), (f.archive, []))[1].append((f, rel))
    batched = set()
    for arc, items in batches.values():
        if cancelled and cancelled():
            break
        tmp = os.path.join(dest, ".suu_tmp")
        try:
            if progress:
                progress(done, total, arc.name)
            arc.extract_many([f.entry for f, _ in items], tmp)
            for f, rel in items:
                src = os.path.join(tmp, *f.entry.offset.replace("\\", "/").split("/"))
                out = safe_join(dest, rel)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                os.replace(src, out)
                batched.add(id(f))
                done += 1
        except Exception as e:  # noqa: BLE001
            errors.append(f"{arc.name}: {e}")
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
    for f, rel in files:
        if id(f) in batched:
            continue
        if cancelled and cancelled():
            break
        if progress and (done & 15) == 0:
            progress(done, total, rel)
        try:
            out = safe_join(dest, rel)
            os.makedirs(os.path.dirname(out) or dest, exist_ok=True)
            data = f.read()
            with open(out, "wb") as o:
                o.write(data)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{rel}: {e}")
        done += 1
    if progress:
        progress(done, total, "")
    return done - len(errors), errors
