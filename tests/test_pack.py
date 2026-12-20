import os

from suu.core import pack
from suu.core.archive import XrayArchive


def test_pack_roundtrip(tmp_path):
    src = tmp_path / "gd"
    (src / "textures" / "a").mkdir(parents=True)
    (src / "config").mkdir()
    (src / "textures" / "a" / "x.dds").write_bytes(b"DDS " + bytes(range(256)) * 10)
    (src / "config" / "system.ltx").write_bytes("[a]\r\nб = 1\r\n".encode("cp1251"))
    out = tmp_path / "gamedata.db_test"
    r = pack.pack(str(out), pack.folder_items(str(src)) + [("levels/x/empty", lambda: b"")])
    assert r["files"] == 3
    a = XrayArchive(str(out))
    assert a.prefix == "gamedata/" and a.info["encrypted"] == ""
    by = {e.path: e for e in a.entries}
    assert a.read(by["textures/a/x.dds"]) == (src / "textures" / "a" / "x.dds").read_bytes()
    assert a.read(by["config/system.ltx"]).decode("cp1251").startswith("[a]")
    a.close()
    assert not os.path.exists(str(out) + ".part")
