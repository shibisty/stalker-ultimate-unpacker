"""The scene's history (Ctrl+Z / Ctrl+Y): steps are found by comparing the touched instances, whatever changed them."""
import numpy as np
import pytest

QtCore = pytest.importorskip("PyQt6.QtCore")
from suu.ui.history import History, TouchSet, state_of  # noqa: E402

_app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])


class FakeView:
    def __init__(self, inst):
        self.inst = inst
        self._op = None
        self._painting = False
        self.grass_strokes = []
        self.new_sectors = []
        self.history = History(self)
        self.edited = TouchSet(self.history.touch)
        self.drawn = []

    def instances(self):
        return self.inst

    def selected(self):
        return []

    def apply_state(self, k, st):
        I = self.inst[k]
        if st is None:
            I["deleted"] = True
            return
        for key in set(state_of(I)) - set(st):
            I.pop(key)
        I.update({key: (v.copy() if isinstance(v, np.ndarray) else v) for key, v in st.items()})
        self.drawn.append(k)

    def after_history(self, ks, glob):
        pass


def scene():
    return FakeView([{"matrix": np.eye(4), "name": "a", "parts": [1]},
                     {"matrix": np.eye(4), "light": {"color": "1,1,1"}, "parts": [2]}])


def step(v):
    v.history.timer.stop()
    v.history.checkpoint()


def test_move_and_colour_undo_redo():
    v = scene()
    v.history.arm()
    v.inst[0]["matrix"] = np.eye(4) * 2
    v.edited.add(0)
    step(v)
    v.inst[1]["light_edit"] = {"color": "1,0,0,1"}
    v.edited.add(1)
    step(v)
    assert v.history.counts() == (2, 0)
    v.history.undo()
    assert "light_edit" not in v.inst[1]
    v.history.undo()
    assert np.array_equal(v.inst[0]["matrix"], np.eye(4))
    v.history.redo()
    v.history.redo()
    assert v.inst[1]["light_edit"]["color"] == "1,0,0,1" and v.inst[0]["matrix"][0, 0] == 2


def test_new_edit_drops_redo():
    v = scene()
    v.history.arm()
    v.inst[0]["name"] = "b"
    v.edited.add(0)
    step(v)
    v.history.undo()
    v.inst[0]["name"] = "c"
    v.edited.add(0)
    step(v)
    assert v.history.counts() == (1, 0)


def test_created_object_goes_and_comes_back():
    v = scene()
    v.history.arm()
    v.inst.append({"matrix": np.eye(4), "placed": {"payload": "spawn:x"}, "parts": []})
    v.history.touch()
    step(v)
    v.history.undo()
    assert v.inst[2]["deleted"]
    v.history.redo()
    assert not v.inst[2].get("deleted")


def test_nothing_before_the_first_input():
    v = scene()
    v.inst[0]["name"] = "loaded later"       # the scene still loading: not an edit
    v.edited.add(0)
    step(v)
    assert v.history.counts() == (0, 0)


def test_a_drag_is_one_step():
    v = scene()
    v.history.arm()
    v._op = {"mode": "move"}
    for i in range(5):
        v.inst[0]["matrix"] = np.eye(4) * (i + 2)
        v.edited.add(0)
        step(v)                                # postponed while the drag goes on
    v._op = None
    step(v)
    assert v.history.counts() == (1, 0)
    v.history.undo()
    assert np.array_equal(v.inst[0]["matrix"], np.eye(4))


def test_grass_strokes():
    v = scene()
    v.history.arm()
    v.grass_strokes.append({"mode": "grass_erase"})
    v.history.touch()
    step(v)
    v.history.undo()
    assert v.grass_strokes == []
    v.history.redo()
    assert len(v.grass_strokes) == 1
