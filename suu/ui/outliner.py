"""The scene of a level in the right sidebar: props grouped by model, spawn objects by section, SDK scene objects by
their model; an icon tells what each is. Under the search a row of icon buttons (and the same as a "Types" list with
titles) shows or hides every object of a kind at once. A row selects its object in the 3D view (and the other way round), a double
click flies the camera to it, the check box hides it, the context menu focuses, resets or hides; the search finds by
name, model and texture (Enter goes to the next match); "follow" scrolls the list to what the active view looks at;
the transform panel of the view sits under the list."""
import re

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, QSortFilterProxyModel, Qt, QTimer
from PyQt6.QtGui import QBrush, QColor, QFont, QIcon, QPainter, QPen, QPixmap, QPolygonF, QStandardItem, QStandardItemModel
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (QAbstractItemView, QHBoxLayout, QLayout, QLineEdit, QMenu, QPushButton, QSizePolicy, QToolButton,
                             QTreeView, QVBoxLayout, QWidget)

from .i18n import tr

ROLE_K = Qt.ItemDataRole.UserRole + 1          # instance index (leaves) or -1 (groups)
ROLE_SEARCH = Qt.ItemDataRole.UserRole + 2
ROLE_CAT = Qt.ItemDataRole.UserRole + 3        # kind of object (leaves): what the type filter hides
CATEGORY_ORDER = ["prop", "tree", "physics", "character", "weapon", "item", "anomaly", "restrictor", "smart", "graph",
                  "ladder", "light", "particles", "sector", "collision"]


class FlowLayout(QLayout):
    """Buttons in rows that wrap to the width of the panel."""

    def __init__(self, parent=None, spacing=3):
        super().__init__(parent)
        self._items = []
        self._sp = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return self._place(QRect(0, 0, w, 0), True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._place(rect, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        sz = QSize()
        for it in self._items:
            sz = sz.expandedTo(it.minimumSize())
        return sz

    def _place(self, rect, test):
        x, y, line = rect.x(), rect.y(), 0
        for it in self._items:
            hint = it.sizeHint()
            if x + hint.width() > rect.right() + 1 and line > 0:
                x, y, line = rect.x(), y + line + self._sp, 0
            if not test:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._sp
            line = max(line, hint.height())
        return y + line - rect.y()


class _Filter(QSortFilterProxyModel):
    """Rows matching every word; a group stays when any child matches."""

    def __init__(self):
        super().__init__()
        self.words = []
        self.cats_off = set()        # kinds left out of the list (they stay in the view)
        self.setRecursiveFilteringEnabled(True)

    def set_words(self, text):
        self.words = [w for w in text.lower().split() if w]
        self.invalidateFilter()

    def set_cats_off(self, cats):
        self.cats_off = set(cats)
        self.invalidateFilter()

    def filterAcceptsRow(self, row, parent):
        if not self.words and not self.cats_off:
            return True
        idx = self.sourceModel().index(row, 0, parent)
        k = idx.data(ROLE_K)
        if k is None or k < 0:                  # a group: shown when one of its objects is (recursive filtering)
            if self.cats_off:
                return False
        elif (idx.data(ROLE_CAT) or "item") in self.cats_off:
            return False
        hay = (idx.data(ROLE_SEARCH) or "").lower()
        return all(w in hay for w in self.words)


class _StayMenu(QMenu):
    """A menu of check boxes that stays open while they are clicked."""

    def mouseReleaseEvent(self, e):
        a = self.activeAction()
        if a is not None and a.isCheckable() and a.isEnabled():
            a.trigger()
            return
        super().mouseReleaseEvent(e)


# ---- icons: drawn here, so they look the same everywhere and follow no icon theme
CATEGORY_RE = [
    ("anomaly", re.compile(r"^zone_|anomal|_field_|mine_|witches|fireball|burning", re.I)),
    ("restrictor", re.compile(r"restrictor|level_changer|camp_zone|_zone$|^zone$|no_weapon", re.I)),
    ("graph", re.compile(r"graph_point", re.I)),
    ("smart", re.compile(r"smart_terrain|smart_cover|animpoint|campfire", re.I)),
    ("ladder", re.compile(r"climable|ladder", re.I)),
    ("light", re.compile(r"light|lamp|projector", re.I)),
    ("character", re.compile(r"^(stalker|sim_|m_|bloodsucker|dog|boar|flesh|snork|zombie|controller|chimera|burer|"
                             r"poltergeist|pseudo|tushkan|rat_|rat$|crow|gigant|trader|actor|cat_|fracture|izlom)", re.I)),
    ("weapon", re.compile(r"^wpn_|^ammo_|grenade|^mp_wpn", re.I)),
    ("physics", re.compile(r"physic|breakable|inventory_box|box|door|barrel|bochka|car|vehicle|helicopter|destroyable", re.I)),
]
ICON_COLORS = {"tree": "#4caf50", "prop": "#b08850", "anomaly": "#e05555", "restrictor": "#8e7cc3", "graph": "#3d8fe0",
               "smart": "#26a69a", "ladder": "#a1887f", "light": "#f4c542", "character": "#ef8f3a", "weapon": "#9aa5b1",
               "physics": "#c0894f", "item": "#7f8c99", "sector": "#5c9e57", "collision": "#4fd06b", "group": "#8a96a3",
               "particles": "#ff7a3d"}
_ICONS = {}


def category(I):
    kind = I.get("kind")
    if kind == "prop" or (kind == "sdk" and "\\mu\\" in (I.get("visual") or "").replace("/", "\\")):
        tex = " ".join(I.get("textures", [])).lower()
        return "tree" if re.search(r"tree|bush|kust|elka|sosna|vetka|kamish|osoka", tex) else "prop"
    if kind == "sdk":
        ref = (I.get("visual") or "").lower()
        return "collision" if ref.endswith("_collision") else "sector" if "_sector_" in ref else "prop"
    sec = I.get("section", "")
    for cat, rx in CATEGORY_RE:
        if rx.search(sec):
            return cat
    return "item"


def icon(cat):
    """A 16 px glyph per kind of object."""
    if cat in _ICONS:
        return _ICONS[cat]
    pm = QPixmap(32, 32)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    c = QColor(ICON_COLORS.get(cat, "#8a96a3"))
    p.setPen(QPen(c.darker(150), 2))
    p.setBrush(c)
    P = lambda pts: QPolygonF([QPointF(x, y) for x, y in pts])  # noqa: E731
    if cat == "tree":
        p.drawPolygon(P([(16, 2), (29, 22), (3, 22)]))
        p.setBrush(QColor("#7b5a3a"))
        p.drawRect(QRectF(13, 22, 6, 8))
    elif cat in ("prop", "physics"):
        p.drawPolygon(P([(16, 3), (29, 9), (29, 23), (16, 29), (3, 23), (3, 9)]))
        p.setPen(QPen(c.darker(170), 1.5))
        p.drawLine(QPointF(3, 9), QPointF(16, 15))
        p.drawLine(QPointF(29, 9), QPointF(16, 15))
        p.drawLine(QPointF(16, 15), QPointF(16, 29))
    elif cat == "anomaly":
        for r, a in ((13, 70), (9, 140), (5, 255)):
            cc = QColor(c)
            cc.setAlpha(a)
            p.setBrush(cc)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(16, 16), r, r)
    elif cat == "restrictor":
        p.setBrush(QColor(c.red(), c.green(), c.blue(), 70))
        p.setPen(QPen(c, 2.5, Qt.PenStyle.DashLine))
        p.drawRect(QRectF(4, 6, 24, 20))
    elif cat == "graph":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(c, 2.5))
        p.drawEllipse(QPointF(16, 16), 11, 11)
        p.setBrush(c)
        p.drawEllipse(QPointF(16, 16), 4.5, 4.5)
    elif cat == "smart":
        p.drawPolygon(P([(16, 2), (28, 7), (26, 20), (16, 30), (6, 20), (4, 7)]))
    elif cat == "ladder":
        p.setPen(QPen(c, 3))
        p.drawLine(QPointF(9, 3), QPointF(9, 29))
        p.drawLine(QPointF(23, 3), QPointF(23, 29))
        for y in (8, 16, 24):
            p.drawLine(QPointF(9, y), QPointF(23, y))
    elif cat == "light":
        p.drawEllipse(QPointF(16, 13), 9, 9)
        p.setBrush(QColor("#888"))
        p.drawRect(QRectF(12, 22, 8, 7))
    elif cat == "character":
        p.drawEllipse(QPointF(16, 8), 5.5, 5.5)
        p.drawPolygon(P([(6, 30), (8, 17), (24, 17), (26, 30)]))
    elif cat == "weapon":
        p.drawRect(QRectF(3, 11, 24, 6))
        p.drawPolygon(P([(8, 17), (14, 17), (12, 28), (7, 28)]))
    elif cat == "sector":
        p.drawPolygon(P([(2, 24), (10, 12), (17, 19), (23, 8), (30, 24)]))
    elif cat == "collision":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(c, 2))
        p.drawPolygon(P([(4, 26), (16, 4), (28, 26)]))
        p.drawLine(QPointF(10, 15), QPointF(22, 15))
        p.drawLine(QPointF(16, 4), QPointF(16, 26))
    elif cat == "particles":
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(P([(16, 2), (24, 13), (25, 21), (21, 28), (16, 30), (10, 28), (7, 21), (9, 14), (13, 18)]))
        p.setBrush(QColor("#ffd54f"))
        p.drawPolygon(P([(16, 14), (20, 21), (19, 26), (16, 28), (13, 26), (12, 21)]))
    elif cat == "group":
        p.drawRoundedRect(QRectF(3, 8, 26, 19), 3, 3)
        p.drawRect(QRectF(3, 5, 11, 5))
    else:            # an item: a bag
        p.drawRoundedRect(QRectF(6, 11, 20, 17), 4, 4)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(QRectF(11, 4, 10, 12), 0, 180 * 16)
    p.end()
    _ICONS[cat] = QIcon(pm)
    return _ICONS[cat]


def _short(path):
    p = (path or "").replace("\\", "/")
    return p.rsplit("/", 1)[-1] or p


class Outliner(QWidget):
    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 0)
        head = QHBoxLayout()
        head.addStretch(1)          # the panel's title (the dock) says "Scene"
        self.follow = QToolButton()
        self.follow.setText("◎ " + tr("sc.follow"))
        self.follow.setToolTip(tr("sc.follow_tip"))
        self.follow.setCheckable(True)
        self.follow.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        # on: the orange of the row it follows, a filled dot and "on"; off: a plain outlined button
        self.follow.setStyleSheet("QToolButton { border: 1px solid palette(mid); border-radius: 4px; padding: 2px 8px; }"
                                  "QToolButton:checked { background: #c76a1a; color: white; border-color: #e08a3a;"
                                  " font-weight: bold; }")
        self.follow.toggled.connect(self._follow_toggled)
        head.addWidget(self.follow)
        lay.addLayout(head)
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("sc.search"))
        self.search.setClearButtonEnabled(True)
        lay.addWidget(self.search)
        # kinds of objects: a check button with the icon each, and the same as a list with titles
        # kinds of objects: the icon buttons leave a kind out of this list (it stays in the view); the list under them
        # (check box, icon, title) shows or hides a kind in the view
        self.types = QWidget()
        self.types_flow = FlowLayout(self.types)
        lay.addWidget(self.types)
        self.cat_buttons, self.cat_actions, self.cat_hidden, self.cat_unlisted = {}, {}, set(), set()
        self.types_menu_btn = QPushButton()
        self.types_menu_btn.setToolTip(tr("sc.types_tip"))
        self.types_menu_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.types_menu_btn.setStyleSheet("QPushButton { text-align: left; padding: 4px 8px; }"
                                          "QPushButton::menu-indicator { subcontrol-position: right center; right: 8px; }")
        lay.addWidget(self.types_menu_btn)
        self.types_menu = _StayMenu(self)
        self.types_menu_btn.setMenu(self.types_menu)
        self.model = QStandardItemModel()
        self.proxy = _Filter()
        self.proxy.setSourceModel(self.model)
        self.tree = QTreeView()
        self.tree.setModel(self.proxy)
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        lay.addWidget(self.tree, 1)
        self.panel_slot = QVBoxLayout()                # the view's transform panel goes here
        lay.addLayout(self.panel_slot)
        self.rows = {}                                  # instance -> item
        self._busy = False
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(200)
        self._search_timer.timeout.connect(lambda: self.proxy.set_words(self.search.text()))
        self.search.textChanged.connect(lambda _t: self._search_timer.start())
        self.search.returnPressed.connect(self._next_match)
        self._match = -1
        self._follow_timer = QTimer(self)
        self._follow_timer.setInterval(350)
        self._follow_timer.timeout.connect(self._follow_step)
        self._follow_state = None
        self._follow_row = None
        self._centers = None
        self.tree.selectionModel().currentChanged.connect(self._picked)
        self.tree.doubleClicked.connect(self._focus_index)
        self.tree.customContextMenuRequested.connect(self._menu)
        self.model.itemChanged.connect(self._checked)
        view.selectionChanged.connect(self._from_view)
        view.sceneEdited.connect(self._edited)

    # ---- filling
    def fill(self, instances):
        self._busy = True
        self.model.clear()
        self.rows = {}
        props, objs, sdk_objs, sdk_marks, pss = {}, {}, {}, {}, {}
        for k, I in enumerate(instances):
            if I.get("deleted"):
                continue
            if I.get("kind") == "prop":
                props.setdefault(I.get("model", 0), []).append(k)
            elif I.get("kind") == "spawn":
                objs.setdefault(I.get("section", ""), []).append(k)
            elif I.get("kind") == "ps":
                pss.setdefault(I.get("ps_ref", ""), []).append(k)
            elif I.get("kind") == "sdk" and I.get("marker"):
                sdk_marks.setdefault(I["marker"], []).append(k)
            elif I.get("kind") == "sdk":
                sdk_objs.setdefault(I.get("visual", ""), []).append(k)

        def group(text, search, cat="group"):
            it = QStandardItem(icon(cat), text)
            it.setData(-1, ROLE_K)
            it.setData(search, ROLE_SEARCH)
            it.setCheckable(True)
            it.setCheckState(Qt.CheckState.Checked)
            f = it.font()
            f.setWeight(QFont.Weight.DemiBold)
            it.setFont(f)
            return it
        if props:
            top = group(tr("sc.props", n=sum(len(v) for v in props.values())), "props пропсы")
            for model, ks in sorted(props.items(), key=lambda x: (-len(x[1]), x[0])):
                I0 = instances[ks[0]]
                tex = ", ".join(_short(t) for t in I0.get("textures", [])[:2])
                g = group(tr("sc.model", m=model, t=tex, n=len(ks)), f"model {model} {' '.join(I0.get('textures', []))}",
                          category(I0))
                for k in ks:
                    g.appendRow(self._leaf(k, tr("sc.prop", n=k), f"#{k} {k} {' '.join(I0.get('textures', []))}",
                                           category(instances[k])))
                top.appendRow(g)
            self.model.appendRow(top)
        if objs:
            top = group(tr("sc.spawn", n=sum(len(v) for v in objs.values())), "spawn спавн")
            for sec, ks in sorted(objs.items(), key=lambda x: x[0]):
                g = group(f"{sec}  ({len(ks)})", sec, category(instances[ks[0]]))
                for k in sorted(ks, key=lambda k: instances[k].get("name", "")):
                    I = instances[k]
                    vis = _short(I.get("visual"))
                    g.appendRow(self._leaf(k, I.get("name", "") + (f"  · {vis}" if vis else ""),
                                           f"{I.get('name', '')} {sec} {I.get('visual') or ''}", category(I)))
                top.appendRow(g)
            self.model.appendRow(top)
        if pss:
            top = group(tr("sc.mark_particles", n=sum(len(v) for v in pss.values())), "particles партиклы", "particles")
            for ref, ks in sorted(pss.items()):
                g = group(f"{ref}  ({len(ks)})", ref, "particles")
                for k in ks:
                    g.appendRow(self._leaf(k, f"#{k}", f"{ref} #{k}", "particles"))
                top.appendRow(g)
            self.model.appendRow(top)
        if sdk_objs:
            top = group(tr("sc.objects", n=sum(len(v) for v in sdk_objs.values())), "objects объекты")
            for ref, ks in sorted(sdk_objs.items(), key=lambda x: x[0]):
                if len(ks) == 1:
                    I = instances[ks[0]]
                    top.appendRow(self._leaf(ks[0], I.get("name", ""), f"{I.get('name', '')} {ref}", category(I)))
                    continue
                g = group(f"{_short(ref)}  ({len(ks)})", ref, category(instances[ks[0]]))
                for k in ks:
                    I = instances[k]
                    g.appendRow(self._leaf(k, I.get("name", ""), f"{I.get('name', '')} {ref}", category(I)))
                top.appendRow(g)
            self.model.appendRow(top)
        for mk, ks in sorted(sdk_marks.items()):
            top = group(tr("sc.mark_" + mk, n=len(ks)), mk, {"glow": "light", "way": "graph"}.get(mk, mk))
            if mk in ("way", "spawn", "particles"):
                by = {}
                for k in ks:
                    by.setdefault(instances[k].get("group", ""), []).append(k)
                for wname, wk in sorted(by.items()):
                    cat = "graph" if mk == "way" else "particles" if mk == "particles" else category({"section": wname})
                    g = group(f"{wname}  ({len(wk)})", wname, cat)
                    for k in wk:
                        g.appendRow(self._leaf(k, instances[k]["name"].split(" · ")[-1], instances[k]["name"], cat))
                    top.appendRow(g)
            else:
                for k in ks:
                    top.appendRow(self._leaf(k, instances[k]["name"], instances[k]["name"], "light"))
            self.model.appendRow(top)
        for r in range(self.model.rowCount()):
            self.tree.expand(self.proxy.mapFromSource(self.model.index(r, 0)))
        self._busy = False
        self._centers = None
        self._build_types()
        self._follow_row = None
        self._match = -1

    # ---- the type filter: hides every object of a kind at once (in the view and as unchecked rows)
    def _build_types(self):
        while self.types_flow.count():
            w = self.types_flow.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.types_menu.clear()
        self.cat_buttons, self.cat_actions, self.cat_hidden, self.cat_unlisted = {}, {}, set(), set()
        self.proxy.set_cats_off(())
        counts = {}
        for k, it in self.rows.items():
            c = it.data(ROLE_CAT) or "item"
            counts[c] = counts.get(c, 0) + 1
        cats = [c for c in CATEGORY_ORDER if c in counts] + sorted(c for c in counts if c not in CATEGORY_ORDER)
        self.types.setVisible(len(cats) > 1)
        self.types_menu_btn.setVisible(len(cats) > 1)
        self._cats = cats
        for c in cats:
            title = tr("sc.cat_" + c) if tr("sc.cat_" + c) != "sc.cat_" + c else c
            b = QToolButton()
            b.setIcon(icon(c))
            b.setIconSize(QSize(18, 18))
            b.setCheckable(True)
            b.setChecked(True)
            b.setAutoRaise(True)
            b.setToolTip(tr("sc.list_tip", t=title, n=counts[c]))
            b.setStyleSheet("QToolButton { border: 1px solid transparent; border-radius: 4px; padding: 1px; }"
                            "QToolButton:checked { border-color: palette(mid); background: palette(base); }")
            b.toggled.connect(lambda on, c=c: self.set_listed(c, on))
            self.types_flow.addWidget(b)
            self.cat_buttons[c] = b
            a = QAction(icon(c), f"{title}  ({counts[c]})", self)
            a.setCheckable(True)
            a.setChecked(True)
            a.toggled.connect(lambda on, c=c: self.set_category(c, on))
            self.types_menu.addAction(a)
            self.cat_actions[c] = a
        self.types_menu.addSeparator()
        self.types_menu.addAction(tr("sc.types_all"), lambda: [self.set_category(c, True) for c in cats])
        self.types_menu.addAction(tr("sc.types_none"), lambda: [self.set_category(c, False) for c in cats])
        self._dim_buttons()
        self._types_label()

    def _types_label(self):
        n = len(self.cat_hidden)
        self.types_menu_btn.setText(tr("sc.map_all") if not n else tr("sc.map_hidden", n=n, m=len(getattr(self, "_cats", []))))

    def _dim_buttons(self):
        """A kind left out of the list: its button faded."""
        for c, b in self.cat_buttons.items():
            eff = b.graphicsEffect()
            if c in self.cat_unlisted:
                if eff is None:
                    from PyQt6.QtWidgets import QGraphicsOpacityEffect
                    eff = QGraphicsOpacityEffect(b)
                    eff.setOpacity(0.35)
                    b.setGraphicsEffect(eff)
            elif eff is not None:
                b.setGraphicsEffect(None)

    def set_listed(self, cat, on):
        """A kind in this list or out of it; the view keeps showing it."""
        (self.cat_unlisted.discard if on else self.cat_unlisted.add)(cat)
        b = self.cat_buttons.get(cat)
        if b is not None and b.isChecked() != on:
            b.blockSignals(True)
            b.setChecked(on)
            b.blockSignals(False)
        self.proxy.set_cats_off(self.cat_unlisted)
        if not self.cat_unlisted:
            for r in range(self.model.rowCount()):
                self.tree.expand(self.proxy.mapFromSource(self.model.index(r, 0)))
        self._dim_buttons()

    def set_category(self, cat, on):
        """Show or hide every object of a kind in the view; its entry and the rows' check boxes follow."""
        if (cat not in self.cat_hidden) == on:
            return
        (self.cat_hidden.discard if on else self.cat_hidden.add)(cat)
        for w in (self.cat_actions.get(cat),):
            if w is not None and w.isChecked() != on:
                w.blockSignals(True)
                w.setChecked(on)
                w.blockSignals(False)
        ks = [k for k, it in self.rows.items() if (it.data(ROLE_CAT) or "item") == cat]
        self._busy = True
        self.view.set_hidden(ks, not on)
        st = Qt.CheckState.Checked if on else Qt.CheckState.Unchecked
        for k in ks:
            self.rows[k].setCheckState(st)
        self._fix_groups()
        self._busy = False
        self._types_label()

    def _fix_groups(self):
        """A group row checked when any of its objects is shown, unchecked when none is."""
        def walk(item):
            if item.rowCount() == 0:
                return item.checkState() == Qt.CheckState.Checked
            any_on = False
            for r in range(item.rowCount()):
                any_on = walk(item.child(r)) or any_on
            item.setCheckState(Qt.CheckState.Checked if any_on else Qt.CheckState.Unchecked)
            return any_on
        for r in range(self.model.rowCount()):
            walk(self.model.item(r))

    def _leaf(self, k, text, search, cat="item"):
        it = QStandardItem(icon(cat), text)
        it.setData(k, ROLE_K)
        it.setData(cat, ROLE_CAT)
        it.setData(search, ROLE_SEARCH)
        it.setCheckable(True)
        it.setCheckState(Qt.CheckState.Checked)
        it.setToolTip(text)
        self.rows[k] = it
        return it

    # ---- search: Enter goes from match to match (selects it and brings the camera)
    def _leaves_in_view(self, parent=None):
        out = []
        parent = parent if parent is not None else self.tree.rootIndex()
        for r in range(self.proxy.rowCount(parent)):
            idx = self.proxy.index(r, 0, parent)
            k = self._k(idx)
            if k is not None and k >= 0:
                out.append(idx)
            out += self._leaves_in_view(idx)
        return out

    def _next_match(self):
        self._search_timer.stop()
        self.proxy.set_words(self.search.text())
        if not self.search.text().strip():
            return
        hits = self._leaves_in_view()
        if not hits:
            return
        self._match = (self._match + 1) % len(hits)
        idx = hits[self._match]
        self.tree.setCurrentIndex(idx)
        self.tree.scrollTo(idx, QAbstractItemView.ScrollHint.PositionAtCenter)
        k = self._k(idx)
        self.view.select(k)
        self.view.focus(k)

    # ---- follow: the list keeps to what the active view looks at
    def _follow_toggled(self, on):
        self.follow.setText(("◉ " if on else "◎ ") + tr("sc.follow") + (" · " + tr("sc.follow_on") if on else ""))
        if on:
            self._follow_state = None
            self._follow_timer.start()
        else:
            self._follow_timer.stop()
            self._mark_follow(None)

    def _instance_centres(self):
        inst = self.view.instances()
        if self._centers is None or len(self._centers) != len(inst):
            c = np.zeros((len(inst), 3))
            for k, I in enumerate(inst):
                bb = I.get("bbox")
                c[k] = (np.asarray(bb[0]) + np.asarray(bb[1])) / 2 if bb is not None else np.asarray(I["matrix"])[3, :3]
            self._centers = c
        return self._centers

    def _follow_step(self):
        v = self.view
        if not self.isVisible() or v.mode != "fly" or not v.instances():
            return
        cam = v.cams[v.act]
        state = (v.act, round(cam.eye.x(), 2), round(cam.eye.y(), 2), round(cam.eye.z(), 2), round(cam.yaw, 3),
                 round(cam.pitch, 3), cam.ortho, round(cam.osize, 2), len(v.edited))
        if state == self._follow_state:
            return
        self._follow_state = state
        k = self.in_view()
        if k is None or k == self._follow_row:
            return
        self._follow_row = k
        it = self.rows.get(k)
        if it is None:
            return
        pidx = self.proxy.mapFromSource(self.model.indexFromItem(it))
        if pidx.isValid():
            self._mark_follow(it)
            self.tree.scrollTo(pidx, QAbstractItemView.ScrollHint.PositionAtCenter)

    def in_view(self):
        """The object the active view looks at: the one under the middle of the view, else the visible one nearest
        to the middle (and to the camera)."""
        v = self.view
        rx, ry, rw, rh = v._rects()[v.act]
        hit = v.pick_at(rx + rw / 2, ry + rh / 2)
        if hit is not None and hit[0] >= 0 and not v.instance(hit[0]).get("hidden"):
            return hit[0]
        C = self._instance_centres()
        if not len(C):
            return None
        m = np.array(v._matrices(v.act).data(), np.float64).reshape(4, 4).T
        clip = np.c_[C, np.ones(len(C))] @ m.T
        w = clip[:, 3]
        ok = w > 1e-3
        ndc = np.zeros((len(C), 2))
        ndc[ok] = clip[ok, :2] / w[ok, None]
        ok &= (np.abs(ndc) <= 1).all(1)
        if not ok.any():
            return None
        depth = np.where(ok, w, np.inf)
        score = np.hypot(ndc[:, 0], ndc[:, 1]) + depth / max(np.nanmax(depth[ok]), 1.0) * 0.5
        score[~ok] = np.inf
        return int(np.argmin(score))

    def _mark_follow(self, item):
        prev = getattr(self, "_follow_item", None)
        self._busy = True
        if prev is not None:
            try:
                prev.setBackground(QBrush())
            except RuntimeError:
                pass
        if item is not None:
            item.setBackground(QColor(255, 170, 40, 70))
        self._follow_item = item
        self._busy = False

    # ---- list -> view
    def _k(self, pidx):
        return self.proxy.mapToSource(pidx).data(ROLE_K) if pidx.isValid() else None

    def _picked(self, cur, _prev):
        if self._busy:
            return
        k = self._k(cur)
        if k is not None and k >= 0:
            self._busy = True
            self.view.select(k)
            self._busy = False

    def _focus_index(self, pidx):
        k = self._k(pidx)
        if k is not None and k >= 0:
            self.view.select(k)
            self.view.focus(k)

    def _checked(self, item):
        if self._busy or not item.isCheckable():
            return
        self._busy = True
        hide = item.checkState() == Qt.CheckState.Unchecked
        ks = self._leaves(item)
        self.view.set_hidden(ks, hide)
        self._set_checks(item, item.checkState())
        self._busy = False

    def _leaves(self, item):
        k = item.data(ROLE_K)
        if k is not None and k >= 0:
            return [k]
        out = []
        for r in range(item.rowCount()):
            out += self._leaves(item.child(r))
        return out

    def _set_checks(self, item, state):
        for r in range(item.rowCount()):
            c = item.child(r)
            c.setCheckState(state)
            self._set_checks(c, state)

    def _menu(self, pos):
        pidx = self.tree.indexAt(pos)
        if not pidx.isValid():
            return
        item = self.model.itemFromIndex(self.proxy.mapToSource(pidx))
        ks = self._leaves(item)
        m = QMenu(self)
        if len(ks) == 1:
            m.addAction(tr("sc.focus"), lambda: (self.view.select(ks[0]), self.view.focus(ks[0])))
        hidden = item.checkState() == Qt.CheckState.Unchecked
        m.addAction(tr("sc.show") if hidden else tr("sc.hide"),
                    lambda: item.setCheckState(Qt.CheckState.Checked if hidden else Qt.CheckState.Unchecked))
        m.addAction(tr("sc.only"), lambda: self._only(item))
        m.addAction(tr("sc.show_all"), self._show_all)
        edited = [k for k in ks if k in self.view.edited]
        if edited:
            m.addSeparator()
            m.addAction(tr("sc.reset", n=len(edited)), lambda: self._reset(edited))
        if self.view.edited:
            m.addSeparator()
            m.addAction(tr("sel.export", n=len(self.view.edited)), self.view.exportRequested.emit)
        m.exec(self.tree.viewport().mapToGlobal(pos))

    def _only(self, item):
        keep = set(self._leaves(item))
        self._busy = True
        self.view.set_hidden([k for k in self.rows if k not in keep], True)
        self.view.set_hidden(list(keep), False)
        for r in range(self.model.rowCount()):
            top = self.model.item(r)
            top.setCheckState(Qt.CheckState.Checked)
            self._set_checks(top, Qt.CheckState.Unchecked)
        cur = item
        while cur is not None:
            cur.setCheckState(Qt.CheckState.Checked)
            cur = cur.parent()
        self._set_checks(item, Qt.CheckState.Checked)
        self._busy = False

    def _show_all(self):
        for c in list(self.cat_hidden):
            self.set_category(c, True)
        self._busy = True
        self.view.set_hidden(list(self.rows), False)
        for r in range(self.model.rowCount()):
            top = self.model.item(r)
            top.setCheckState(Qt.CheckState.Checked)
            self._set_checks(top, Qt.CheckState.Checked)
        self._busy = False

    def _reset(self, ks):
        for k in ks:
            I = self.view.instance(k)
            if I is not None:
                self.view.undo.append((k, I["matrix"].copy()))
                self.view.set_matrix(k, I["matrix0"])
                self.view.edited.discard(k)
                self._mark(k)

    # ---- view -> list
    def _from_view(self, inst):
        if self._busy:
            return
        k = None
        if inst is not None:
            k = self.view.sel
        self._busy = True
        if k is None or k not in self.rows:
            self.tree.clearSelection()
        else:
            pidx = self.proxy.mapFromSource(self.model.indexFromItem(self.rows[k]))
            if pidx.isValid():
                self.tree.setCurrentIndex(pidx)
                self.tree.scrollTo(pidx, QAbstractItemView.ScrollHint.PositionAtCenter)
        self._busy = False

    def _edited(self):
        k = self.view.sel
        if k is not None:
            self._mark(k)

    def _mark(self, k):
        it = self.rows.get(k)
        if it is None:
            return
        f = it.font()
        f.setItalic(k in self.view.edited)
        self._busy = True
        it.setFont(f)
        text = it.text().lstrip("● ")
        it.setText(("● " if k in self.view.edited else "") + text)
        self._busy = False
