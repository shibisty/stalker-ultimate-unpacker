import os

from suu.core import plugin_api


def test_shipped_plugins():
    ids = {p.id for p in plugin_api.plugins()}
    assert {"metro", "survarium"} <= ids
    assert not plugin_api.errors
    assert plugin_api.game_names()["survarium"].startswith("Survarium")


def test_external_plugin(tmp_path, monkeypatch):
    d = tmp_path / "plugins" / "demo"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text(
        "from suu.core.plugin_api import GamePlugin\n"
        "class Demo(GamePlugin):\n"
        "    id = 'demo'\n"
        "    title = 'Demo'\n"
        "    games = {'demo': 'Demo game'}\n"
        "    locales = {'en': {'game.demo': 'A demo'}}\n"
        "PLUGIN = Demo()\n", encoding="utf-8")
    monkeypatch.setenv("SUU_PLUGINS", str(tmp_path / "plugins"))
    monkeypatch.setattr(plugin_api, "_plugins", None)
    try:
        assert plugin_api.get("demo") is not None
        assert plugin_api.locales("en")["game.demo"] == "A demo"
    finally:
        monkeypatch.setattr(plugin_api, "_plugins", None)
        os.environ.pop("SUU_PLUGINS", None)
