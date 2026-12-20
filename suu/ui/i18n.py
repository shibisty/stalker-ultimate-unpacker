"""Interface languages: one JSON file per language in suu/locales (add a file — the language appears in the list)."""
import json
import os

_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "locales")
_cur, _fallback = {}, {}
current = "en"


def languages():
    out = []
    for f in sorted(os.listdir(_DIR)):
        if f.endswith(".json"):
            try:
                with open(os.path.join(_DIR, f), encoding="utf-8") as h:
                    out.append((f[:-5], json.load(h).get("_name", f[:-5])))
            except (OSError, ValueError):
                pass
    return out


def _load(code):
    try:
        with open(os.path.join(_DIR, code + ".json"), encoding="utf-8") as h:
            return json.load(h)
    except (OSError, ValueError):
        return {}


def _plugins(code):
    try:
        from ..core import plugin_api
        return plugin_api.locales(code)
    except Exception:  # noqa: BLE001 - the program's own texts still work
        return {}


def set_language(code):
    """the language's texts; game plugins add theirs (core/plugin_api.py: GamePlugin.locales)"""
    global _cur, _fallback, current
    _fallback = {**_plugins("en"), **_load("en")}
    _cur = {**_plugins(code), **_load(code)} if _load(code) else _fallback
    current = code


def tr(key, **kw):
    s = _cur.get(key) or _fallback.get(key) or key
    return s.format(**kw) if kw else s
