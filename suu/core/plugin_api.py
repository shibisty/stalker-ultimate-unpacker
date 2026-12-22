"""Game plugins: reading other games (archives, levels, models, textures) and bringing their levels into
S.T.A.L.K.E.R. The program itself knows X-Ray; everything else is a plugin. How to write one: docs/plugins.md.

A plugin is a Python package with a module-level `PLUGIN` - an instance of a GamePlugin subclass. Plugins shipped
with the program are in suu/plugins/<id>/; others are loaded from the folders of plugin_dirs() (the program's
plugins/ folder beside main.py, and every path in the SUU_PLUGINS environment variable, separated by os.pathsep).
A plugin overrides only what its game has; every hook has a "does nothing" default.

The program calls, in this order of a session:
  mount(root)               opening a game folder: the plugin's archives as the file tree's sources
  skip_files(root)          disk files of the game the X-Ray archive scan must not open (they are the plugin's)
  open_archive(path)        a single file of the game opened as an archive (Open file...)
  detect(vfs)               which game is mounted -> one of `games`
  level_of(node, vfs)       is this tree node a level of the game? -> a handle (anything) or None
  load_level(handle, ...)   the level for the viewport: meshes (as core.level.parse gives them) + texture reader
  level_rows(r)             lines for the properties panel
  load_model(node, ...)     a model file for the model view
  load_image(node, ...)     an image file the program cannot decode itself (texture pieces...)
  level_name(handle)        the default name of the level in S.T.A.L.K.E.R.
  to_sdk(handle, ...)       Editor: the level as an SDK scene of a S.T.A.L.K.E.R. game (core.transfer.to_sdk); the
                            program then opens it in the editor and "To the game" runs core.transfer.sdk_to_game."""
import importlib
import importlib.util
import os
import sys
import traceback

API_VERSION = 1


class GamePlugin:
    """What the program asks a game plugin. Override what the game has."""
    id = ""                  # unique, lowercase: "metro"
    api = API_VERSION        # the API the plugin was written for
    title = ""               # the start page card's title: "Metro 2033 / Metro 2033 Redux"
    card = "game.plugin"     # locale key of the card's description (in `locales`)
    badge = "badge.beta"     # locale key of the card's badge, "" for none
    games = {}               # game id -> name shown in the window title: {"metro2033": "Metro 2033 (4A Engine)"}
    locales = {}             # language -> {key: text}: merged into the program's (ui/i18n.py)
    level_prefix = ""        # the default S.T.A.L.K.E.R. level name starts with it: "metro_"
    editor_keys = "mx"       # locale keys of the Editor dialog's title and text: <keys>.title, <keys>.info
    model_exts = ()          # file extensions (lower case, with the dot) the model view opens through load_model
    # more choices of the Editor dialog: [{"key", "label" (locale key), "choices": [(value, label locale key or text)],
    # "default"}]; to_sdk then gets options={key: value, "center": the camera (X-Ray axes) or None}
    editor_options = ()

    # ---- files
    def mount(self, root):
        """a game folder opened: [core.archive.Archive] with .prefix set (where its files appear in the tree)"""
        return []

    def skip_files(self, root):
        """disk paths (absolute) of this game's files the X-Ray archive scan must not try to open"""
        return set()

    def is_archive_name(self, name):
        """a file name the tree should offer to open as an archive (content.vfi...)"""
        return False

    def open_archive(self, path):
        """a single file opened (Open file...) -> core.archive.Archive or None when it is not this game's"""
        return None

    def detect(self, vfs):
        """the mounted folder is this game -> one of the ids of `games`, else None"""
        return None

    # ---- viewing
    def level_of(self, node, vfs):
        """a tree node (core.vfs.Node) that is a level of this game -> a handle (anything the other calls take)"""
        return None

    def load_level(self, handle, node, vfs, stage):
        """-> (r, resolver). r: {"meshes": [mesh], "visuals", "shown", "skipped", "version", ...} as core.level.parse
        gives one; a mesh: pos (n,3), nor (n,3), uv (n,2), uv2 (n,2), light (n,4 u8: rgb + sky), sun (n u8), lmap
        (a lightmap texture name or ""), idx (m,3), texture, shader, material, inst (m, -1). Optional r["start"]:
        ((x, y, z), (fx, fy, fz)) where the camera starts. resolver(texture name) -> DDS bytes or None, with
        .node(name) -> the tree node of the texture (or None) and .prefetch(names). stage(i, n, text): progress."""
        raise NotImplementedError

    def level_rows(self, r):
        """[(label, value)] for the properties panel of a level load_level gave"""
        return []

    def load_model(self, node, data, vfs):
        """a model file -> {"format", "type", "meshes": [mesh], "bones": [names], ...} or None (not this game's)"""
        return None

    def model_resolver(self, node, vfs):
        """textures of a model load_model gave -> resolver as in load_level, or None (the program's own)"""
        return None

    def load_image(self, node, vfs):
        """an image file the program cannot read -> DDS (or any image) bytes, or None"""
        return None

    # ---- into S.T.A.L.K.E.R.
    def level_name(self, handle):
        """the default name of the level in the S.T.A.L.K.E.R. game (letters, digits, _)"""
        return self.level_prefix + "level"

    def to_sdk(self, handle, node, vfs, name, game_folder, target, progress, source):
        """the level as an SDK scene of the game in game_folder: core.transfer.to_sdk(name, game_folder,
        converter, target, progress, indoor, source) with the plugin's converter. -> its report. A plugin with
        editor_options takes them as one more keyword argument: options"""
        raise NotImplementedError


# ---------------------------------------------------------------- the registry
_plugins = None
errors = []


def plugin_dirs():
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    dirs = [os.path.join(here, "plugins")]
    dirs += [d for d in os.environ.get("SUU_PLUGINS", "").split(os.pathsep) if d]
    return dirs


def _load_external(folder):
    out = []
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return out
    for n in names:
        path = os.path.join(folder, n)
        init = os.path.join(path, "__init__.py")
        if not os.path.isfile(init):
            continue
        mod_name = f"suu_plugin_{n}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, init, submodule_search_locations=[path])
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            out.append(mod.PLUGIN)
        except Exception:  # noqa: BLE001 - a broken plugin does not stop the program
            errors.append(f"{path}: " + traceback.format_exc(limit=3))
    return out


def plugins():
    """every plugin, the shipped ones first; a later one with the same id replaces the earlier"""
    global _plugins
    if _plugins is None:
        found = []
        here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plugins")
        for n in sorted(os.listdir(here)) if os.path.isdir(here) else []:
            if os.path.isfile(os.path.join(here, n, "__init__.py")):
                try:
                    found.append(importlib.import_module(f"suu.plugins.{n}").PLUGIN)
                except Exception:  # noqa: BLE001
                    errors.append(f"suu.plugins.{n}: " + traceback.format_exc(limit=3))
        for d in plugin_dirs():
            found += _load_external(d)
        by = {}
        for p in found:
            if not isinstance(p, GamePlugin) or not p.id:
                errors.append(f"{p!r}: not a GamePlugin with an id")
                continue
            if p.api > API_VERSION:
                errors.append(f"{p.id}: written for plugin API {p.api}, the program has {API_VERSION}")
                continue
            by[p.id] = p
        _plugins = list(by.values())
    return _plugins


def get(pid):
    return next((p for p in plugins() if p.id == pid), None)


def level_of(node, vfs):
    """-> (plugin, handle) of the plugin whose level this node is, or (None, None)"""
    for p in plugins():
        try:
            h = p.level_of(node, vfs)
        except Exception:  # noqa: BLE001
            h = None
        if h is not None:
            return p, h
    return None, None


def game_names():
    out = {}
    for p in plugins():
        out.update(p.games)
    return out


def locales(lang):
    out = {}
    for p in plugins():
        out.update(p.locales.get(lang, {}))
    return out
