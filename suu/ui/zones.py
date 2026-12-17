"""Window zones: left, right and bottom, the sides split in two by height (after sdk-python's sdk/zones.py).

Every panel is its own QDockWidget; the docks sit as tabs in their zones:

    left_top     |            | right_top
    -------------|  viewport  |-------------
    left_bottom  |            | right_bottom
                 |------------|
                 |   bottom   |

Dragging a tab to another zone, splitting a zone, the width and height of the zones and floating a panel are
Qt's own dock features; here only the starting layout, saving it and putting it back.

The layout saves itself 1.5 s after the last change, into unpacker.ini:

    [window]  geometry, state   - Qt's exact state
    [zones]   version           - the layout scheme: with another number the state is not read
              left_top = files  - who is in which zone, in words (also read when there is no state)
              hidden = log      - closed panels
"""
from PyQt6.QtCore import QEvent, QObject, Qt, QTimer
from PyQt6.QtWidgets import QDockWidget, QMainWindow, QTabBar, QTabWidget

ZONES = ("left_top", "left_bottom", "right_top", "right_bottom", "bottom")
LAYOUT_VERSION = 2
DEFAULT_LAYOUT = {"left_top": ["files"], "left_bottom": ["spawner", "library"], "right_top": ["scene"], "right_bottom": ["props"],
                  "bottom": ["log"]}
DEFAULT_HIDDEN = ()
FALLBACK_ZONE = "right_top"
SAVE_DELAY_MS = 1500
_AREAS = {"left": Qt.DockWidgetArea.LeftDockWidgetArea, "right": Qt.DockWidgetArea.RightDockWidgetArea,
          "bottom": Qt.DockWidgetArea.BottomDockWidgetArea}
SIZES = {"left": 330, "right": 340, "bottom": 150}


def _list(settings, key):
    v = settings.value(key, "")
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if str(x)]
    return [x.strip() for x in str(v or "").split(",") if x.strip()]


def normalise(layout, keys):
    """Every panel in exactly one known zone; unknown zones and panels dropped, missing panels to their default."""
    known, seen = set(keys), set()
    out = {zone: [] for zone in ZONES}
    for zone in ZONES:
        for key in layout.get(zone, []) or []:
            if key in known and key not in seen:
                out[zone].append(key)
                seen.add(key)
    for key in keys:
        if key not in seen:
            out[next((z for z in ZONES if key in DEFAULT_LAYOUT.get(z, [])), FALLBACK_ZONE)].append(key)
    return out


class Zones(QObject):
    """The window's docks laid out in zones, with the layout saved by itself."""

    def __init__(self, window: QMainWindow, settings=None):
        super().__init__(window)
        self.window, self.settings = window, settings
        self._docks, self._titles = {}, {}
        self._ready = False
        self.paused = False          # the start page: the docks are hidden, that is not a layout to keep
        window.setDockNestingEnabled(True)
        window.setDockOptions(QMainWindow.DockOption.AllowNestedDocks | QMainWindow.DockOption.AllowTabbedDocks
                              | QMainWindow.DockOption.AnimatedDocks)
        window.setTabPosition(Qt.DockWidgetArea.AllDockWidgetAreas, QTabWidget.TabPosition.North)
        window.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea)
        window.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(SAVE_DELAY_MS)
        self._timer.timeout.connect(self.save)

    def add(self, key, widget, title):
        dock = QDockWidget(title, self.window)
        dock.setObjectName("zone_" + key)
        dock.setWidget(widget)
        dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
                             | Qt.DockWidgetArea.BottomDockWidgetArea)
        self.window.addDockWidget(_AREAS["right"], dock)
        dock.dockLocationChanged.connect(self.schedule_save)
        dock.topLevelChanged.connect(self.schedule_save)
        dock.visibilityChanged.connect(self.schedule_save)
        dock.installEventFilter(self)
        self._docks[key] = dock
        return dock

    def keys(self):
        return list(self._docks)

    def dock(self, key):
        return self._docks.get(key)

    def docks(self):
        return list(self._docks.values())

    # ---- layout
    def apply(self, layout=None, hidden=DEFAULT_HIDDEN):
        was, self._ready = self._ready, False
        layout = normalise(layout if layout is not None else DEFAULT_LAYOUT, self.keys())
        w = self.window
        for dock in self._docks.values():
            dock.setFloating(False)
            w.removeDockWidget(dock)
        first = {}
        for zone in ZONES:   # one dock per zone first (the sides split by height), then the tabs
            if not layout[zone]:
                continue
            side, _, half = zone.partition("_")
            dock = self._docks[layout[zone][0]]
            upper = first.get(side + "_top") if half == "bottom" else None
            if upper is not None:
                w.splitDockWidget(upper, dock, Qt.Orientation.Vertical)
            else:
                w.addDockWidget(_AREAS[side], dock)
            first[zone] = dock
        for zone in ZONES:
            for key in layout[zone]:
                dock = self._docks[key]
                if dock is not first[zone]:
                    w.tabifyDockWidget(first[zone], dock)
                dock.show()
        hide = set(hidden or ())
        for key, dock in self._docks.items():
            if key in hide:
                dock.hide()
        for zone in first:
            shown = [self._docks[k] for k in layout[zone] if k not in hide]
            if shown:
                shown[0].raise_()
        self._sizes(first)
        QTimer.singleShot(0, lambda: self._sizes(first))   # once more after the window has laid the docks out
        self._ready = was

    def _sizes(self, first):
        w = self.window
        for side in ("left", "right"):
            d = first.get(side + "_top") or first.get(side + "_bottom")
            if d is not None:
                w.resizeDocks([d], [SIZES[side]], Qt.Orientation.Horizontal)
            pair = [first[z] for z in (side + "_top", side + "_bottom") if z in first]
            if len(pair) == 2:
                h = max(200, w.height() - 120)
                share = 0.45 if side == "left" else 0.68
                w.resizeDocks(pair, [int(h * share), int(h * (1 - share))], Qt.Orientation.Vertical)
        if "bottom" in first:
            w.resizeDocks([first["bottom"]], [SIZES["bottom"]], Qt.Orientation.Vertical)

    def zone_of(self, key):
        dock = self._docks.get(key)
        if dock is None or dock.isFloating():
            return None
        area = self.window.dockWidgetArea(dock)
        side = next((n for n, v in _AREAS.items() if v == area), None)
        if side in (None, "bottom"):
            return side
        frame = self.window.rect()

        def box(d):
            for c in [d] + list(self.window.tabifiedDockWidgets(d)):
                if c.toggleViewAction().isChecked() and frame.intersects(c.geometry()):
                    return c.geometry()
            return None
        mine = box(dock)
        boxes = [b for b in (box(d) for d in self._docks.values()
                             if not d.isFloating() and self.window.dockWidgetArea(d) == area) if b is not None]
        if mine is None or not boxes:
            return side + "_top"
        top, bottom = min(b.top() for b in boxes), max(b.bottom() for b in boxes)
        if all(abs(b.top() - top) <= 2 for b in boxes):
            return side + "_top"
        return side + ("_top" if mine.center().y() < (top + bottom) / 2 else "_bottom")

    def layout(self):
        out = {zone: [] for zone in ZONES}
        for key in self._docks:
            out[self.zone_of(key) or FALLBACK_ZONE].append(key)
        order = {}
        for bar in self.window.findChildren(QTabBar):
            if bar.parent() is self.window:
                for i in range(bar.count()):
                    order.setdefault(bar.tabText(i), i)
        titles = {k: d.windowTitle() for k, d in self._docks.items()}
        for keys in out.values():
            keys.sort(key=lambda k: order.get(titles[k], len(order)))
        return out

    def hidden(self):
        return [k for k, d in self._docks.items() if not d.toggleViewAction().isChecked()]

    # ---- saving
    def restore(self):
        s, exact = self.settings, False
        if s is not None:
            state = s.value("window/state")
            if str(s.value("zones/version", "")) == str(LAYOUT_VERSION) and state is not None:
                exact = bool(self.window.restoreState(state))
            if not exact:
                stored = {zone: _list(s, f"zones/{zone}") for zone in ZONES}
                if any(stored.values()):
                    self.apply(stored, _list(s, "zones/hidden"))
                else:
                    self.apply()
        else:
            self.apply()
        self._ready = True
        return exact

    def reset(self):
        self.apply()
        self.schedule_save()

    def schedule_save(self, *_):
        if self._ready and not self.paused:
            self._timer.start()

    def save(self):
        self._timer.stop()
        s = self.settings
        if s is None or not self._ready or self.paused:
            return
        s.setValue("window/state", self.window.saveState())
        s.setValue("zones/version", str(LAYOUT_VERSION))
        for zone, keys in self.layout().items():
            s.setValue(f"zones/{zone}", ",".join(keys))
        s.setValue("zones/hidden", ",".join(self.hidden()))
        s.sync()

    def eventFilter(self, watched, event):  # noqa: N802 - Qt naming
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Move):
            self.schedule_save()
        return False
