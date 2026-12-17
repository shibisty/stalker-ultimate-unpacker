"""The game's configuration (configs/system.ltx or config/system.ltx with its #include files) and string tables.

Sections keep their parents ([name]:parent1,parent2) and their own keys; a key is looked up in the section, then in
its parents left to right, the way CInifile merges them at load. Only reading - nothing here writes LTX."""
import fnmatch
import re

_INCLUDE = re.compile(r'^\s*#include\s+"([^"]+)"', re.I)
_SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*(?::\s*([^;]*))?")
_STRING = re.compile(rb'<string\s+id\s*=\s*"([^"]+)"\s*>\s*<text>(.*?)</text>', re.S | re.I)


class Config:
    def __init__(self):
        self.parents = {}        # section -> [parent names]
        self.own = {}            # section -> {key: value}
        self.files = 0
        self._cache = {}

    def load(self, read, path, listdir=None, _seen=None):
        """read(path) -> bytes or None (paths with '/', relative to gamedata); listdir(folder) -> names (for
        wildcard includes)."""
        seen = _seen if _seen is not None else set()
        key = path.lower()
        if key in seen:
            return self
        seen.add(key)
        data = read(path)
        if data is None:
            return self
        self.files += 1
        folder = path.rsplit("/", 1)[0] + "/" if "/" in path else ""
        cur = None
        for raw in data.decode("cp1251", "replace").splitlines():
            m = _INCLUDE.match(raw)
            if m:
                inc = (folder + m.group(1).replace("\\", "/")).replace("//", "/")
                if any(c in inc for c in "*?") and listdir is not None:
                    d, pat = inc.rsplit("/", 1) if "/" in inc else ("", inc)
                    for name in sorted(listdir(d) or ()):
                        if fnmatch.fnmatch(name.lower(), pat.lower()):
                            self.load(read, (d + "/" if d else "") + name, listdir, seen)
                else:
                    self.load(read, inc, listdir, seen)
                continue
            line = raw.split(";", 1)[0].strip()
            if not line:
                continue
            m = _SECTION.match(line)
            if m and line.startswith("["):
                cur = m.group(1).strip()
                parents = [p.strip() for p in (m.group(2) or "").split(",") if p.strip()]
                if cur in self.own and not parents:     # a section continued in another file keeps its parents
                    parents = self.parents.get(cur, [])
                self.parents[cur] = parents
                self.own.setdefault(cur, {})
                continue
            if cur is None:
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                self.own[cur][k.strip()] = v.strip().strip('"')
            else:
                self.own[cur][line] = ""
        self._cache.clear()
        return self

    def sections(self):
        return list(self.own)

    def get(self, sect, key, default=None, _depth=0):
        own = self.own.get(sect)
        if own is None or _depth > 32:
            return default
        if key in own:
            return own[key]
        for p in self.parents.get(sect, ()):
            v = self.get(p, key, None, _depth + 1)
            if v is not None:
                return v
        return default

    def flat(self, sect):
        """Every key of the section with its parents' (the section's own win)."""
        if sect in self._cache:
            return self._cache[sect]
        out = {}
        for p in reversed(self.parents.get(sect, ())):
            if p != sect:
                out.update(self.flat(p))
        out.update(self.own.get(sect, {}))
        self._cache[sect] = out
        return out


def load(read, listdir=None):
    """The game's config, wherever its system.ltx is (CS/CoP: configs/, SoC and builds: config/)."""
    for root in ("configs/system.ltx", "config/system.ltx"):
        if read(root) is not None:
            return Config().load(read, root, listdir)
    return Config()


def string_table(read, listdir, lang="rus"):
    """id -> text of configs/text/<lang>/*.xml (the names the game shows); English when the language is missing."""
    out = {}
    for base in ("configs/text/", "config/text/"):
        for lg in (lang, "eng", "rus"):
            names = listdir(base + lg) or []
            if not names:
                continue
            for n in names:
                if not n.lower().endswith(".xml"):
                    continue
                data = read(base + lg + "/" + n)
                if not data:
                    continue
                for m in _STRING.finditer(data):
                    t = m.group(2).decode("cp1251", "replace").strip()
                    if t:
                        out.setdefault(m.group(1).decode("cp1251", "replace"), t)
            if out:
                return out
    return out
