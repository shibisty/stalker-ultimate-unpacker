"""One history of the scene's edits for Ctrl+Z / Ctrl+Y, whatever made them: the view (move, rotate, delete,
duplicate, brushes), the inspector (lamp colour, spawn data, zone type and size, sector, portal sides, names), the
spawner and the library (placed objects), way and AI tools, terrain and grass.

It needs no hook in each tool: an edit always ends by marking its instances edited (GLView.edited is a TouchSet) or
by one of the view's signals. A short while after the last such mark the history compares the touched instances
with what it saw before (the state of every instance is kept from the first user input on) and keeps the
difference as one step. Undo / redo put the old / new state back and draw it (GLView.apply_state)."""
import copy

import numpy as np
from PyQt6.QtCore import QTimer

# geometry, fixed fields and what a save rewrites (its baseline, part sections): not part of an edit's state
SKIP = {"parts", "textures", "id", "matrix0", "section", "gone"}
SETTLE_MS = 400                               # edits closer than this become one step (spin boxes, typing)
MAX_STEPS = 300


def _copy(v):
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, (dict, list, tuple, set)):
        return copy.deepcopy(v)
    return v


def _eq(a, b):
    if a is b:
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 - not comparable: different
        return False


def state_of(I):
    """What of an instance an edit can change -> dict (copies)"""
    return {k: _copy(v) for k, v in I.items() if k not in SKIP and not k.startswith("_")}


class TouchSet(set):
    """GLView.edited: a set that tells the history which instances were just changed."""

    def __init__(self, touch, *a):
        super().__init__(*a)
        self._touch = touch

    def add(self, k):
        super().add(k)
        self._touch(k)

    def discard(self, k):
        super().discard(k)
        self._touch(k)

    def update(self, *its):
        for it in its:
            for k in it:
                self.add(k)

    def __ior__(self, other):
        self.update(other)
        return self


class History:
    def __init__(self, view):
        self.view = view
        self.timer = QTimer()
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.checkpoint)
        self.reset()

    # ---- recording
    def reset(self):
        """A new scene: no steps; the states are taken at the first user input (the scene loads in parts)."""
        self.timer.stop()
        self.seen = None
        self.globals_seen = None
        self.touched = set()
        self.done, self.undone = [], []
        self.restoring = False

    def arm(self):
        """Before the first edit (the application's first mouse or key press over a loaded scene): every instance's
        state as it is now."""
        if self.seen is not None:
            return
        inst = self.view.instances() or []
        if not inst:
            return
        self.seen = [state_of(I) for I in inst]
        self.globals_seen = self._globals()

    def touch(self, k=None):
        if self.restoring:
            return
        if self.seen is None:            # an edit before any input (loading): part of the scene as it is
            return
        if k is not None:
            self.touched.add(k)
        self.timer.start(SETTLE_MS)

    def _globals(self):
        v = self.view
        return {"grass_strokes": _copy(list(getattr(v, "grass_strokes", []) or [])),
                "new_sectors": _copy(list(getattr(v, "new_sectors", []) or []))}

    def busy(self):
        v = self.view
        return getattr(v, "_op", None) is not None or bool(getattr(v, "_painting", False))

    def checkpoint(self):
        """The touched instances (and new ones, and the selection) against what was seen -> one step if any differ."""
        if self.seen is None or self.restoring:
            return
        if self.busy():                  # a drag or a brush stroke goes on: one step when it ends
            self.timer.start(SETTLE_MS)
            return
        inst = self.view.instances() or []
        cand = set(self.touched) | set(range(len(self.seen), len(inst)))
        cand |= {k for k in self.view.selected() if k is not None}
        self.touched = set()
        step = {}
        for k in sorted(cand):
            if k >= len(inst):
                continue
            now = state_of(inst[k])
            before = self.seen[k] if k < len(self.seen) else None
            if before is None or not _eq(before, now):
                step[k] = (before, now)
        g = self._globals()
        gstep = {key: (self.globals_seen.get(key), g[key]) for key in g if not _eq(self.globals_seen.get(key), g[key])}
        while len(self.seen) < len(inst):
            self.seen.append(None)
        for k, (_b, now) in step.items():
            self.seen[k] = now
        self.globals_seen = g
        if not step and not gstep:
            return
        self.done.append({"inst": step, "glob": gstep})
        del self.done[:-MAX_STEPS]
        self.undone = []

    # ---- moving through it
    def undo(self):
        self.timer.stop()
        self.checkpoint()                # an edit still settling is a step of its own
        if not self.done:
            return False
        st = self.done.pop()
        self._apply(st, 0)
        self.undone.append(st)
        return True

    def redo(self):
        self.timer.stop()
        self.checkpoint()
        if not self.undone:
            return False
        st = self.undone.pop()
        self._apply(st, 1)
        self.done.append(st)
        return True

    def _apply(self, st, which):
        self.restoring = True
        try:
            ks = []
            for k, pair in st["inst"].items():
                self.view.apply_state(k, pair[which])
                self.seen[k] = state_of(self.view.instances()[k]) if pair[which] is not None else None
                ks.append(k)
            for key, pair in st["glob"].items():
                setattr(self.view, key, _copy(pair[which]) or [])
                self.globals_seen[key] = _copy(pair[which])
            self.view.after_history(ks, st["glob"].keys())
        finally:
            self.restoring = False
            self.touched = set()

    def counts(self):
        return len(self.done), len(self.undone)
