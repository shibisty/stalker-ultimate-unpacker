"""After an export writes into gamedata, the file tree shows the new files (no restart of the program)."""
import os

from suu.core.vfs import VFS


def test_written_files_are_seen(tmp_path):
    lv = tmp_path / "gamedata" / "levels" / "l01"
    lv.mkdir(parents=True)
    (lv / "level").write_bytes(b"old")
    v = VFS.mount(str(tmp_path), scan=False)
    n = v.find("gamedata/levels/l01/level")
    assert n.read() == b"old"
    (lv / "level").write_bytes(b"new level")
    (lv / "lmap#1_1.dds").write_bytes(b"lm")
    v.refresh([str(lv / "level"), str(lv / "lmap#1_1.dds")])
    assert v.find("gamedata/levels/l01/level").read() == b"new level"
    assert v.find("gamedata/levels/l01/lmap#1_1.dds").read() == b"lm"
    os.remove(lv / "lmap#1_1.dds")
    v.refresh([str(lv / "lmap#1_1.dds")])
    assert v.find("gamedata/levels/l01/lmap#1_1.dds") is None


def test_relist_by_tree_path(tmp_path):
    """the export spelt the disk path otherwise (a junction, other slashes): the tree's own path still finds it"""
    from suu.core.archive import Archive, Entry

    class Arc(Archive):
        def __init__(self):
            super().__init__(str(tmp_path / "gamedata.db0"))
            self.name, self.prefix, self.data = "gamedata.db0", "", {}

        def read(self, e):
            return self.data[e.path]
    lv = tmp_path / "gamedata" / "levels" / "l01"
    lv.mkdir(parents=True)
    v = VFS.mount(str(tmp_path), scan=False)
    a = Arc()
    for p, d in (("gamedata/levels/l01/level", b"archive"), ("gamedata/levels/l01/lmap#1_1.dds", b"old lm")):
        e = Entry(p, 0, len(d), len(d), None)
        a.entries.append(e)
        a.data[p] = d
        v.root.add_file(p, a, e)
    v.archives.append(a)
    n = v.find("gamedata/levels/l01/level")
    assert n.read() == b"archive"
    (lv / "level").write_bytes(b"built")
    (lv / "lmap#1_1.dds").write_bytes(b"new lm")
    v.refresh(["Z:/somewhere/else/level"])                 # the disk path matches nothing
    assert n.read() == b"archive"
    v.relist(["gamedata/levels/l01/level", "gamedata/levels/l01/lmap#1_1.dds"])
    assert n.read() == b"built"                            # the same node object, now the loose file
    assert v.find("gamedata/levels/l01/lmap#1_1.dds").read() == b"new lm"
    os.remove(lv / "lmap#1_1.dds")
    v.relist(["gamedata/levels/l01/lmap#1_1.dds"])
    assert v.find("gamedata/levels/l01/lmap#1_1.dds").read() == b"old lm"    # back to the archive's copy
