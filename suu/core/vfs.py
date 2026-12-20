"""Virtual file system: a game folder (loose files + all its archives merged the way the engine mounts them),
a single archive, or any folder. Archives (X-Ray and zip/7z/rar) also open in place as folders, nested ones too."""
import hashlib
import os
import re
import threading

from .archive import ArchiveError, DiskOverlay, cache_dir, is_archive_name, is_xray_name, open_archive

_LIST_LOCK = threading.RLock()
SKIP_SCAN = {"gamedata", "_appdata_", "_appdata_ixray_", "appdata", "bin", "bins", "logs", "savedgames", "screenshots", "shaders_cache"}


def _yaml_list(v):
    v = v.strip()
    if v.startswith("[") and v.endswith("]"):
        v = v[1:-1]
    return [x.strip().strip("'\"") for x in v.split(",") if x.strip()]


def read_addon_init(text):
    """addon.init of IX-Ray (a tiny YAML): name, platform, depends, script. Lists inline ([a, b]) or as '- a' lines."""
    out, key = {}, None
    for line in text.splitlines():
        line = line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        m = re.match(r"\s*-\s*(.+)$", line)
        if m and key:
            out.setdefault(key, []).append(m.group(1).strip().strip("'\""))
            continue
        m = re.match(r"\s*([A-Za-z_]+)\s*:\s*(.*)$", line)
        if m:
            key, val = m.group(1).lower(), m.group(2)
            out[key] = _yaml_list(val) if key in ("platform", "depends") else val.strip().strip("'\"")
    return out


def ixray_platform(root):
    """[general] Platform of gamedata/configs/engine_external.ltx (cop / cs / soc), as IX-Ray reads it."""
    p = os.path.join(root, "gamedata", "configs", "engine_external.ltx")
    try:
        with open(p, "rb") as f:
            text = f.read().decode("cp1251", "replace")
    except OSError:
        return "cop"
    sec = ""
    for line in text.splitlines():
        line = line.split(";", 1)[0].strip()
        if line.startswith("["):
            sec = line.strip("[]").strip().lower()
        elif sec == "general" and "=" in line:
            k, v = (x.strip() for x in line.split("=", 1))
            if k.lower() == "platform" and v:
                return v.lower()
    return "cop"


def ixray_addons(root, errors=None):
    """IX-Ray addons: every folder under ixr_addons with an addon.init lays its files over gamedata/,
    platforms/<platform>/ of the addon after its root; addons mount after their `depends`, missing ones are skipped.
    Archive addons (ixr_addons/*.db) are ordinary archives and come with the archive scan."""
    base = os.path.join(root, "ixr_addons")
    if not os.path.isdir(base):
        return []
    plat = ixray_platform(root)
    found = []
    for d, dirs, files in os.walk(base):
        dirs.sort(key=str.lower)
        if "addon.init" in (f.lower() for f in files):
            init = next(f for f in files if f.lower() == "addon.init")
            try:
                with open(os.path.join(d, init), "rb") as f:
                    meta = read_addon_init(f.read().decode("utf-8", "replace"))
            except OSError:
                meta = {}
            plats = [p.lower() for p in meta.get("platform") or []]
            if plats and plat not in plats:
                continue
            found.append({"dir": d, "name": meta.get("name") or os.path.basename(d), "depends": meta.get("depends") or []})
    done, order, work = set(), [], list(found)
    while work:
        ready = [a for a in work if all(dep.lower() in done for dep in a["depends"])]
        if not ready:
            for a in work:
                if errors is not None:
                    errors.append(f"IX-Ray addon '{a['name']}' skipped: missing dependencies")
            break
        for a in ready:
            order.append(a)
            done.add(a["name"].lower())
            work.remove(a)
    out = []
    for a in order:
        files, pdir = [], os.path.join(a["dir"], "platforms")
        for d, dirs, fs in os.walk(a["dir"]):
            if os.path.normcase(d) == os.path.normcase(pdir):
                dirs[:] = []
                continue
            dirs.sort(key=str.lower)
            for f in sorted(fs, key=str.lower):
                if f.lower() == "addon.init":
                    continue
                rel = os.path.relpath(os.path.join(d, f), a["dir"]).replace(os.sep, "/")
                files.append((rel, os.path.join(d, f)))
        pd = os.path.join(pdir, plat)
        for d, dirs, fs in os.walk(pd):
            dirs.sort(key=str.lower)
            for f in sorted(fs, key=str.lower):
                files.append((os.path.relpath(os.path.join(d, f), pd).replace(os.sep, "/"), os.path.join(d, f)))
        arc = DiskOverlay(a["dir"], files, name="ixr_addons/" + a["name"])
        arc.prefix = "gamedata/"
        out.append(arc)
    return out


class Node:
    __slots__ = ("name", "parent", "children", "is_dir", "disk", "archive", "entry", "listed", "shadow", "opened")

    def __init__(self, name, parent=None, is_dir=False):
        self.name, self.parent, self.is_dir = name, parent, is_dir
        self.children = {} if is_dir else None
        self.disk = None      # real path (file or folder)
        self.archive = None   # Archive the file comes from
        self.entry = None
        self.listed = True    # False: a disk folder / an archive not read yet
        self.opened = None    # Archive opened in place (for archive files)
        self.shadow = None    # name of the archive whose file this loose file overrides

    # ---- info
    @property
    def path(self):
        parts, n = [], self
        while n and n.parent is not None:
            parts.append(n.name)
            n = n.parent
        return "/".join(reversed(parts))

    @property
    def size(self):
        if self.entry is not None:
            return self.entry.real
        if self.disk and not self.is_dir:
            try:
                return os.path.getsize(self.disk)
            except OSError:
                return 0
        return 0

    @property
    def is_archive(self):
        return not self.is_dir and is_archive_name(self.name)

    @property
    def expandable(self):
        return self.is_dir or self.is_archive

    def child(self, name, is_dir):
        key = name.lower()
        if self.children is None:
            self.children = {}
        c = self.children.get(key)
        if c is None:
            c = self.children[key] = Node(name, self, is_dir)
        elif is_dir and not c.is_dir:
            c.is_dir = True
            c.children = c.children or {}
        return c

    def add_file(self, relpath, archive, entry):
        n = self
        parts = [p for p in relpath.split("/") if p]
        for p in parts[:-1]:
            n = n.child(p, True)
        f = n.child(parts[-1], False)
        if f.is_dir:
            return
        if f.disk and f.listed and not f.archive:
            f.shadow = archive.name   # a loose file wins
            return
        f.archive, f.entry, f.disk = archive, entry, None

    # ---- lazy listing
    def ensure_listed(self):
        with _LIST_LOCK:   # the tree is listed lazily from the GUI and from texture threads
            self._ensure_listed()

    def _ensure_listed(self):
        if self.is_dir:
            if self.listed:
                return
        elif not self.is_archive or self.children is not None:
            return
        if self.is_dir and self.disk:
            self.listed = True
            try:
                items = list(os.scandir(self.disk))
            except OSError:
                return
            for it in items:
                try:
                    d = it.is_dir()
                except OSError:
                    continue
                c = self.child(it.name, d)
                if d:
                    if c.disk is None:
                        c.disk = it.path
                        c.listed = False
                elif not c.is_dir:
                    if c.archive is not None:
                        c.shadow = c.archive.name
                    c.archive = c.entry = None
                    c.disk = it.path
        elif self.is_archive:
            self.children = {}
            self.listed = True
            arc = self.opened if self.opened is not None else open_archive(self.materialize())
            self.opened = arc
            for e in arc.entries:
                self.add_file(e.path, arc, e)

    def sorted_children(self):
        self.ensure_listed()
        return sorted((self.children or {}).values(), key=lambda c: (not c.is_dir, c.name.lower()))

    # ---- data
    def read(self) -> bytes:
        if self.archive is not None:
            return self.archive.read(self.entry)
        with open(self.disk, "rb") as f:
            return f.read()

    def read_head(self, n) -> bytes:
        if self.archive is not None:
            return self.archive.read(self.entry)[:n]
        with open(self.disk, "rb") as f:
            return f.read(n)

    def materialize(self) -> str:
        """A real file path: the file itself, or a copy extracted into the cache (files inside archives)."""
        if self.disk and self.archive is None:
            return self.disk
        e = self.entry
        key = hashlib.sha1(f"{self.archive.path}|{e.path}|{e.real}|{e.packed}".encode()).hexdigest()[:20]
        d = os.path.join(cache_dir(), "nested", key)
        p = os.path.join(d, self.name)
        if not os.path.isfile(p):
            os.makedirs(d, exist_ok=True)
            with open(p + ".part", "wb") as f:
                f.write(self.read())
            os.replace(p + ".part", p)
        return p

    def walk_files(self, rel=""):
        """(node, relative path) for every file below; archives are files here (not entered)."""
        if not self.is_dir:
            yield self, rel or self.name
            return
        for c in self.sorted_children():
            yield from c.walk_files(f"{rel}/{c.name}" if rel else c.name)


class VFS:
    def __init__(self):
        self.root = Node("", None, True)
        self.title = ""
        self.source = ""
        self.archives = []
        self.errors = []
        self.game = ("", "")

    @classmethod
    def mount(cls, path, progress=None, scan=True):
        path = os.path.abspath(path)
        v = cls()
        v.source = path
        v.title = os.path.basename(path.rstrip("\\/")) or path
        if os.path.isdir(path):
            v._mount_folder(path, progress, scan)
        else:
            arc = open_archive(path)
            v.archives.append(arc)
            for e in arc.entries:
                v.root.add_file(e.path, arc, e)
            from . import solid
            if solid.should_mount(arc):   # a whole game in one solid 7z: its X-Ray archives mounted like on disk
                v._mount_solid(solid.SolidGame(arc, progress))
        from .detect import detect_game
        v.game = detect_game(v)
        return v

    def _mount_folder(self, root, progress, scan_archives=True):
        self.root.disk = root
        self.root.listed = False
        if not scan_archives:
            return
        found = []

        def scan(d, depth):
            try:
                items = sorted(os.scandir(d), key=lambda i: i.name.lower())
            except OSError:
                return
            for it in items:
                try:
                    if it.is_dir():
                        if depth < 3 and it.name.lower() not in SKIP_SCAN:
                            scan(it.path, depth + 1)
                    elif is_xray_name(it.name):
                        found.append(it.path)
                except OSError:
                    pass
        scan(root, 0)
        from . import plugin_api              # other games: their own files are not X-Ray archives
        skip = set()
        for pl in plugin_api.plugins():
            try:
                skip |= {os.path.normcase(os.path.abspath(x)) for x in pl.skip_files(root)}
            except Exception as e:  # noqa: BLE001 - a plugin's error does not stop the mount
                self.errors.append(f"{pl.id}: {e}")
        if skip:
            found = [p for p in found if os.path.normcase(os.path.abspath(p)) not in skip]
        found = [(p, None) for p in found]
        found += self._folder_archives(root)

        def order(p):  # engine order: base archives, then patches; later ones override
            rel = os.path.relpath(p, root).lower()
            return ("patch" in rel, [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", rel)])
        found.sort(key=lambda f: order(f[0]))
        for i, (p, prefix) in enumerate(found):
            if progress:
                progress(i, len(found), os.path.basename(p))
            try:
                arc = open_archive(p)
            except (ArchiveError, OSError, ValueError) as e:
                self.errors.append(str(e))
                continue
            if prefix is not None:
                arc.prefix = prefix
            self.archives.append(arc)
            for e in arc.entries:
                self.root.add_file(arc.prefix + e.path, arc, e)
        for pl in plugin_api.plugins():          # other games' archives (Metro, Survarium...)
            try:
                arcs = pl.mount(root) or []
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"{pl.id}: {e}")
                continue
            for arc in arcs:
                self.archives.append(arc)
                for e in arc.entries:
                    self.root.add_file(arc.prefix + e.path, arc, e)
        for arc in ixray_addons(root, self.errors):   # IX-Ray: folder addons go over the archives
            self.archives.append(arc)
            for e in arc.entries:
                self.root.add_file(arc.prefix + e.path, arc, e)

    def _mount_solid(self, game):
        def order(a):
            rel = a.container_entry.path.lower()
            return ("patch" in rel, [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", rel)])
        for arc in sorted(game.archives, key=order):
            node = self.find(arc.container_entry.path)
            if node is not None:
                node.opened = arc       # expanding the .db in the tree uses the table already read
            self.archives.append(arc)
            for e in arc.entries:
                self.root.add_file(arc.prefix + e.path, arc, e)

    def refresh(self, paths):
        """Files written or deleted on disk after the mount (an export, a build): the folders holding them are
        listed again - a new loose file wins over the archive's copy - and a deleted loose file falls back to the
        archive it overrode (or leaves the tree)."""
        want = {os.path.normcase(os.path.abspath(p)) for p in paths if p}
        dirs = {os.path.dirname(p) for p in want}

        def under(n, d):
            return n.disk and d.startswith(os.path.normcase(os.path.abspath(n.disk)))

        def walk(n):
            if not n.is_dir:
                return
            here = os.path.normcase(os.path.abspath(n.disk)) if n.disk else None
            if here in dirs:
                n.listed = False
                n.ensure_listed()
                for key, c in list((n.children or {}).items()):
                    if c.is_dir or not c.disk or os.path.normcase(os.path.abspath(c.disk)) not in want:
                        continue
                    if os.path.exists(c.disk):
                        continue
                    arc = next((a for a in self.archives if a.name == c.shadow), None)
                    rel = c.path.lower()
                    ent = next((e for e in arc.entries if (arc.prefix + e.path).lower() == rel), None) if arc else None
                    if ent is not None:
                        c.archive, c.entry, c.disk, c.shadow = arc, ent, None, None
                    else:
                        del n.children[key]
            for c in list((n.children or {}).values()):
                if c.is_dir and any(under(c, d) for d in dirs):
                    walk(c)
        walk(self.root)

    def relist(self, vpaths):
        """Like refresh, but by paths inside the tree ("<game>/gamedata/levels/x/level"): the folders holding them
        are listed again from their own disk folder, whatever spelling the writer used for it (forward or back
        slashes, a junction or a link to the Steam library). A loose file now wins over the archive's copy; one
        that is gone falls back to the archive or leaves the tree."""
        done = set()
        for vp in vpaths:
            d = vp.replace("\\", "/").rsplit("/", 1)[0] if "/" in vp else ""
            n = self.find(d) if d else self.root
            while n is None and "/" in d:                # a folder the export made: its nearest listed parent
                d = d.rsplit("/", 1)[0]
                n = self.find(d)
            if n is None or id(n) in done:
                continue
            done.add(id(n))
            self._relist_node(n)

    def _relist_node(self, n):
        if not n.is_dir:
            return
        if not n.disk and n.parent is not None and n.parent.disk:      # never listed from disk: its folder now
            p = os.path.join(n.parent.disk, n.name)
            if os.path.isdir(p):
                n.disk = p
        if not n.disk:
            return
        n.listed = False
        n.ensure_listed()
        for key, c in list((n.children or {}).items()):
            if c.is_dir or not c.disk or os.path.exists(c.disk):
                continue
            arc = next((a for a in self.archives if a.name == c.shadow), None)
            rel = c.path.lower()
            ent = next((e for e in arc.entries if (arc.prefix + e.path).lower() == rel), None) if arc else None
            if ent is not None:
                c.archive, c.entry, c.disk, c.shadow = arc, ent, None, None
            else:
                del n.children[key]

    def prefetch(self, nodes):
        """Tell archives that can batch slow reads (files of a solid 7z) what will be read next."""
        groups = {}
        for n in nodes:
            if n is not None and not n.is_dir and n.archive is not None and n.disk is None and hasattr(n.archive, "prefetch"):
                groups.setdefault(id(n.archive), (n.archive, []))[1].append(n.entry)
        for arc, entries in groups.values():
            arc.prefetch(entries)

    @staticmethod
    def _folder_archives(root):
        """Lost Alpha DC: archives inside gamedata named after the folder they fill - gamedata/textures.db0 holds
        gamedata/textures/..., gamedata/levels/la01_escape.db0 holds gamedata/levels/la01_escape/...
        Returns [(path, prefix)]; an archive called gamedata.db* there keeps its own entry point."""
        gd = None
        try:
            gd = next((it.path for it in os.scandir(root) if it.is_dir() and it.name.lower() == "gamedata"), None)
        except OSError:
            pass
        if gd is None:
            return []
        out = []

        def scan(d, rel, depth):
            try:
                items = sorted(os.scandir(d), key=lambda i: i.name.lower())
            except OSError:
                return
            for it in items:
                try:
                    if it.is_dir():
                        # only gamedata/levels holds such archives (levels/<level>.db0); walking every folder
                        # of an unpacked gamedata costs tens of seconds on Windows
                        if depth == 0 and it.name.lower() == "levels":
                            scan(it.path, rel + it.name + "/", depth + 1)
                    elif is_xray_name(it.name) and re.fullmatch(r"[^.]+\.db\d+", it.name, re.I):
                        stem = it.name.rsplit(".", 1)[0]
                        if stem.lower() != "gamedata":
                            out.append((it.path, "gamedata/" + rel + stem + "/"))
                except OSError:
                    pass
        scan(gd, "", 0)
        return out

    def find(self, path):
        n = self.root
        for p in [x for x in path.replace("\\", "/").split("/") if x]:
            n.ensure_listed()
            n = (n.children or {}).get(p.lower())
            if n is None:
                return None
        return n

    def search(self, text, limit=3000):
        """Files whose path contains every word of `text`. Loose folders are listed on the way."""
        words = text.lower().split()
        out = []

        def rec(n, rel):
            if len(out) >= limit:
                return
            for c in n.sorted_children():
                p = f"{rel}/{c.name}" if rel else c.name
                if c.is_dir:
                    rec(c, p)
                else:
                    lp = p.lower()
                    if all(w in lp for w in words):
                        out.append((c, p))
                        if len(out) >= limit:
                            return
        rec(self.root, "")
        return out

    def close(self):
        for a in self.archives:
            a.close()
