"""The user's profile and the saves of what was open.

unpacker.ini - the profile: language, theme, window, recent sources, last folders, cache (everything the program
used to keep in the registry). It lives next to the program when that folder can be written (a portable setup:
the profile goes along with it), else in the user's settings folder. SUU_PROFILE points it elsewhere.

saves/<name>-<hash>.usave - one per opened source (a game folder, an archive, a model file: the same path opened
again is the same save): the file that was open, and per 3D file its views (cameras, how many windows, zoom, speed,
sky, view switches), JSON."""
import hashlib
import json
import os
import re
import sys
import time

APP_DIR = (os.path.dirname(sys.executable) if getattr(sys, "frozen", False)
           else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PROFILE_NAME = "unpacker.ini"


def _writable(d):
    try:
        probe = os.path.join(d, ".suu_write_probe")
        with open(probe, "w") as f:
            f.write("")
        os.remove(probe)
        return True
    except OSError:
        return False


def profile_path():
    env = os.environ.get("SUU_PROFILE")
    if env:
        return os.path.abspath(env)
    here = os.path.join(APP_DIR, PROFILE_NAME)
    if os.path.isfile(here) or _writable(APP_DIR):
        return here
    from PyQt6.QtCore import QStandardPaths
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppConfigLocation) or os.path.expanduser("~")
    d = os.path.join(base, "StalkerUltimateUnpacker")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, PROFILE_NAME)


def saves_dir():
    d = os.path.join(os.path.dirname(profile_path()), "saves")
    os.makedirs(d, exist_ok=True)
    return d


def source_key(path):
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def save_path(source):
    key = source_key(source)
    stem = re.sub(r"[^0-9A-Za-z._-]+", "_", os.path.basename(key.rstrip("\\/")) or "root")[:40]
    return os.path.join(saves_dir(), f"{stem}-{hashlib.sha1(key.encode('utf-8')).hexdigest()[:10]}.usave")


def load_save(source):
    try:
        with open(save_path(source), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) and d.get("source_key") == source_key(source) else {}
    except (OSError, ValueError):
        return {}


def write_save(source, data):
    """Atomically (a crash never leaves half a save)."""
    data = dict(data, source=os.path.abspath(source), source_key=source_key(source), saved=time.strftime("%Y-%m-%d %H:%M:%S"),
                version=1)
    path = save_path(source)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except OSError:
        pass


def migrate_registry(ini):
    """The first start with unpacker.ini: take over what the old registry settings held."""
    from PyQt6.QtCore import QSettings
    old = QSettings("shibisty", "StalkerUltimateUnpacker")
    keys = old.allKeys()
    for k in keys:
        if not ini.contains(k):
            ini.setValue(k, old.value(k))
    ini.sync()
    return len(keys)
