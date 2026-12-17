"""OpenGL view for models and levels (OpenGL 2.1, GLSL 1.20): textured batches, orbit and fly cameras.
Textures are taken through a resolver (name -> DDS bytes) and uploaded a few per frame, DXT without decoding."""
import ctypes
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QActionGroup, QBrush, QColor, QFont, QImage, QMatrix4x4, QPainter, QPen, QPolygonF, QVector3D
from PyQt6.QtOpenGL import (QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram, QOpenGLTexture, QOpenGLVersionFunctionsFactory,
                            QOpenGLVersionProfile)
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import (QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QMenu, QProgressBar, QPushButton, QToolButton,
                             QVBoxLayout, QWidget)

from ..core import dds, tga
from . import scene as sc
from . import theme
from .i18n import tr

GL_TRIANGLES, GL_UNSIGNED_INT, GL_FLOAT = 0x0004, 0x1405, 0x1406
GL_DEPTH_TEST, GL_BLEND, GL_CULL_FACE = 0x0B71, 0x0BE2, 0x0B44
GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT = 0x4000, 0x0100
GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA = 0x0302, 0x0303
GL_FRONT_AND_BACK, GL_LINE, GL_FILL = 0x0408, 0x1B01, 0x1B02

GL_UNSIGNED_BYTE = 0x1401
GL_POINTS, GL_SCISSOR_TEST, GL_POLYGON_OFFSET_LINE, GL_POLYGON_OFFSET_FILL = 0x0000, 0x0C11, 0x2A02, 0x8037

VS = """#version 120
attribute vec3 a_pos; attribute vec4 a_nor; attribute vec2 a_uv; attribute vec2 a_uv2; attribute vec4 a_light;
uniform mat4 u_mvp;
varying vec3 v_nor; varying vec2 v_uv; varying vec2 v_uv2; varying vec4 v_light; varying float v_sun;
void main() {
  v_nor = a_nor.xyz * 2.0 - 1.0; v_sun = a_nor.w; v_uv = a_uv; v_uv2 = a_uv2; v_light = a_light;
  gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""
# u_lit: 0 = models (a fixed light), 1 = levels (light baked by xrLC: static rgb + hemi * sky + sun * sun colour,
# stored at half range like the engine does). u_dmode: 0 no detail, 1 one detail texture, 2 four by the terrain mask.
FS = """#version 120
uniform sampler2D u_tex; uniform sampler2D u_lm; uniform sampler2D u_det; uniform sampler2D u_mask;
uniform sampler2D u_dt1; uniform sampler2D u_dt2; uniform sampler2D u_dt3;
uniform float u_has_tex; uniform float u_aref; uniform float u_alpha; uniform vec3 u_color;
uniform float u_lit; uniform float u_has_lm; uniform float u_lm_sun; uniform float u_dmode; uniform float u_dscale; uniform float u_bright;
varying vec3 v_nor; varying vec2 v_uv; varying vec2 v_uv2; varying vec4 v_light; varying float v_sun;
void main() {
  vec4 c = mix(vec4(u_color, 1.0), texture2D(u_tex, v_uv), u_has_tex);
  if (u_aref > 0.0 && c.a < u_aref) discard;
  if (u_dmode > 1.5) {
    vec4 m = texture2D(u_mask, v_uv);
    m /= max(dot(m, vec4(1.0)), 0.001);
    vec2 t = v_uv * u_dscale;
    vec3 d = texture2D(u_det, t).rgb * m.r + texture2D(u_dt1, t).rgb * m.g + texture2D(u_dt2, t).rgb * m.b + texture2D(u_dt3, t).rgb * m.a;
    c.rgb *= 2.0 * d;
  } else if (u_dmode > 0.5) {
    c.rgb *= 2.0 * texture2D(u_det, v_uv * u_dscale).rgb;
  }
  vec3 light;
  if (u_lit > 0.5) {
    vec3 st = v_light.rgb; float sun = v_sun;
    float hemi = v_light.a;
    if (u_has_lm > 0.5) {
      vec4 lm = texture2D(u_lm, v_uv2); st = lm.rgb;
      if (u_lm_sun > 0.5) sun = lm.a; else { sun = 0.0; hemi = 0.0; }   // early builds: RGB is all the light
    }
    light = 2.0 * (st + hemi * vec3(0.46, 0.50, 0.56) + sun * vec3(0.80, 0.73, 0.62)) * u_bright;
  } else {
    float l = dot(normalize(v_nor), normalize(vec3(0.35, 0.8, -0.45)));
    light = vec3((0.62 + 0.38 * l) * (u_has_tex > 0.5 ? 1.25 : 1.0));
  }
  gl_FragColor = vec4(c.rgb * light, u_alpha > 0.0 ? c.a * u_alpha : 1.0);
}
"""
VERTEX = sc.VERTEX
SAMPLERS = ("u_tex", "u_lm", "u_det", "u_mask", "u_dt1", "u_dt2", "u_dt3")
UNIFORMS = SAMPLERS + ("u_mvp", "u_color", "u_bright", "u_has_tex", "u_aref", "u_alpha", "u_lit", "u_dmode", "u_dscale",
                       "u_has_lm", "u_lm_sun")
GRASS_DIST = 150.0     # metres: grass further away is not drawn (the game fades it out much closer)
UPLOAD_SLICE = 8 << 20
SPARE_V, SPARE_I = 1 << 18, 1 << 20     # room on the card for objects placed later (vertices, indices)
from .glview_mime import PLACE_MIME  # noqa: E402 - a spawner / library row dragged onto the view
DXT = {"DXT1": (QOpenGLTexture.TextureFormat.RGBA_DXT1, 8), "DXT3": (QOpenGLTexture.TextureFormat.RGBA_DXT3, 16),
       "DXT5": (QOpenGLTexture.TextureFormat.RGBA_DXT5, 16)}



_K = Qt.Key
# physical keys of the flight controls: W A S D Q E C
FLY_SCAN_WIN = {0x1A: _K.Key_BracketLeft, 0x1B: _K.Key_BracketRight, 0x11: _K.Key_W, 0x1E: _K.Key_A, 0x1F: _K.Key_S, 0x20: _K.Key_D, 0x10: _K.Key_Q, 0x12: _K.Key_E, 0x2E: _K.Key_C}
FLY_SCAN_XKB = {34: _K.Key_BracketLeft, 35: _K.Key_BracketRight, 25: _K.Key_W, 38: _K.Key_A, 39: _K.Key_S, 40: _K.Key_D, 24: _K.Key_Q, 26: _K.Key_E, 54: _K.Key_C}
FLY_VK_MAC = {33: _K.Key_BracketLeft, 30: _K.Key_BracketRight, 13: _K.Key_W, 0: _K.Key_A, 1: _K.Key_S, 2: _K.Key_D, 12: _K.Key_Q, 14: _K.Key_E, 8: _K.Key_C}
# edit keys on a selected object: G move, R rotate, T scale, X Y Z axes (also by their places on the keyboard)
FLY_SCAN_WIN.update({0x22: _K.Key_G, 0x13: _K.Key_R, 0x14: _K.Key_T, 0x2D: _K.Key_X, 0x15: _K.Key_Y, 0x2C: _K.Key_Z})
FLY_SCAN_XKB.update({42: _K.Key_G, 27: _K.Key_R, 28: _K.Key_T, 53: _K.Key_X, 29: _K.Key_Y, 52: _K.Key_Z})
FLY_VK_MAC.update({5: _K.Key_G, 15: _K.Key_R, 17: _K.Key_T, 7: _K.Key_X, 16: _K.Key_Y, 6: _K.Key_Z})
# Qt has no key codes for Cyrillic letters: key() is the upper-case letter's code point (ЙЦУКЕН places of QWE.. ; Ukrainian І is on S)
FLY_CYRILLIC = {ord(c): k for c, k in (("Х", _K.Key_BracketLeft), ("Ъ", _K.Key_BracketRight), ("Ї", _K.Key_BracketRight), ("Ц", _K.Key_W), ("Ф", _K.Key_A), ("Ы", _K.Key_S), ("І", _K.Key_S), ("В", _K.Key_D),
                                       ("Й", _K.Key_Q), ("У", _K.Key_E), ("С", _K.Key_C), ("П", _K.Key_G), ("К", _K.Key_R),
                                       ("Е", _K.Key_T), ("Ч", _K.Key_X), ("Н", _K.Key_Y), ("Я", _K.Key_Z))}
GL_LEQUAL, GL_ALWAYS = 0x0203, 0x0207
INSPECTOR_W = 400
AXIS_COLORS = {"x": QColor(230, 70, 80), "y": QColor(120, 200, 60), "z": QColor(70, 130, 240)}
GIZMO_PX = 90           # gizmo size on screen
CUBE_PX = 34            # half size of the navigation cube
AI_DIST = 220.0         # AI nodes are drawn within this distance (millions of points further away are noise)
# navigation cube faces: X-Ray axis direction of the face -> (label key, camera yaw, pitch) looking at that face
CUBE_FACES = {(0, 1, 0): ("cube.top", 0.0, -1.5697), (0, -1, 0): ("cube.bottom", 0.0, 1.5697),
              (0, 0, -1): ("cube.front", 0.0, 0.0), (0, 0, 1): ("cube.back", math.pi, 0.0),
              (-1, 0, 0): ("cube.left", math.pi / 2, 0.0), (1, 0, 0): ("cube.right", -math.pi / 2, 0.0)}


class Camera:
    """One view's camera: position (GL space: X-Ray with Z flipped), yaw, pitch, perspective or orthographic."""
    __slots__ = ("eye", "yaw", "pitch", "ortho", "osize", "face")

    def __init__(self, eye=None, yaw=0.6, pitch=0.3, ortho=False, osize=50.0):
        self.eye = QVector3D(eye) if eye is not None else QVector3D()
        self.yaw, self.pitch, self.ortho, self.osize, self.face = yaw, pitch, ortho, osize, None
HL_COLOR = (1.0, 0.62, 0.1)


from ..core.xform import compose, decompose, hpb_matrix, matrix_hpb  # noqa: E402,F401  (kept importable from here)


class GLView(QOpenGLWidget):
    eye = property(lambda s: s.cams[s.act].eye, lambda s, v: setattr(s.cams[s.act], "eye", QVector3D(v)))
    yaw = property(lambda s: s.cams[s.act].yaw, lambda s, v: setattr(s.cams[s.act], "yaw", v))
    pitch = property(lambda s: s.cams[s.act].pitch, lambda s, v: setattr(s.cams[s.act], "pitch", v))
    overlayRequested = pyqtSignal(str, bool)   # "ai" / "cform": the view wants (True) or drops (False) that layer
    selectionChanged = pyqtSignal(object)     # the selected instance dict, or None
    sceneEdited = pyqtSignal()                 # an instance moved, turned or scaled
    exportRequested = pyqtSignal()
    recomputeRequested = pyqtSignal(str)       # "collision", "ai", "graph", "light", "all"
    decompileRequested = pyqtSignal()
    placeRequested = pyqtSignal(str, object)
    placedChanged = pyqtSignal()
    gameExportRequested = pyqtSignal()         # an SDK scene -> its compiled level               # an object placed by the spawner / library was removed   # a row of the spawner or the library dropped here: (payload, point)

    def __init__(self):
        super().__init__()
        self.ok = True          # False after a failed GL start: the caller falls back to the software view
        self.error = ""
        self.f = None
        self.prog = None
        self._scene = None      # scene.build() result: arrays (until uploaded), batches, cells, instances
        self._gpu = []          # batches on the card (all in one VBO + IBO)
        self._vbo = self._ibo = None
        self._up = None         # upload in progress: [array, buffer, offset] pairs
        self._loc = {}          # uniform locations
        self._mde = self._de = None   # glMultiDrawElements / glDrawElements through ctypes (byte offsets into the IBO)
        self.stats = {"draws": 0, "cells": 0}
        self._dirty = False
        self._tex = {}          # name -> QOpenGLTexture | None
        self._pending = []
        self.resolver = None
        self.mode = "orbit"
        self.center = QVector3D()
        self.radius = 1.0
        self.cams = [Camera() for _ in range(4)]
        self.act = 0              # the active view (keys and the inspector act on its camera)
        self.views_n = 1
        self.split = [0.5, 0.5]   # where the views divide: a share of the width and of the height (dragged)
        self._split_drag = None
        self.gizmo_mode = "move"
        self.overlays = {}        # "ai" / "cform" -> CPU data + GPU buffers
        self.show_overlay = {"ai": False, "cform": False}
        self._cube_hits, self._label_hits, self._gizmo_hits = {}, {}, {}
        self.dist = 3.0
        self.yaw, self.pitch = 0.6, 0.3
        self.speed = 10.0
        self.wire = False
        self.textured = True
        self.lighting = True
        self.detail = True
        self.grass = True
        self.bright = 1.0
        self._keys = set()
        self._last = None
        self._t = time.time()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(200, 200)
        self._move = QTimer(self)
        self._move.setInterval(16)
        self._move.timeout.connect(self._fly_step)
        # particles of the level, played around the camera (see set_particles)
        self.ps_lib, self.ps_on, self.ps_live, self.ps_prog, self.ps_vbo, self.ps_tex = None, True, {}, None, None, {}
        self.ps_time = time.monotonic()
        self._ps_timer = QTimer(self)
        self._ps_timer.setInterval(33)
        self._ps_timer.timeout.connect(self._ps_tick)
        self._pool = ThreadPoolExecutor(max_workers=max(2, min(6, (os.cpu_count() or 4) - 1)))
        self._futures = []
        self._names, self._up_total, self._tex_total = [], 0, 0
        self._gen = 0
        self._last_paint = 0.0
        self._loader = QTimer(self)
        self._loader.setInterval(30)
        self._loader.timeout.connect(self._load_textures)
        lay = QVBoxLayout(self)
        bar = QHBoxLayout()
        bar.setSpacing(4)
        style = "QToolButton, QPushButton { color:#e8ecf0; background:rgba(20,24,28,170); padding:2px 8px; border-radius:3px; border: none; }" \
                "QToolButton:checked, QPushButton:checked { background:rgba(60,120,200,210); }" \
                "QToolButton::menu-indicator { subcontrol-position: right center; }"
        # what is drawn: one menu of switches
        self.view_btn = QToolButton()
        self.view_btn.setText(tr("view.menu") + " ▾")
        self.view_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        vm = QMenu(self)
        self.view_actions = {}

        def switch(key, label, value, fn):
            a = QAction(label, self)
            a.setCheckable(True)
            a.setChecked(value)
            a.toggled.connect(fn)
            vm.addAction(a)
            self.view_actions[key] = a
            return a
        switch("wire", tr("view.wire"), False, self._set_wire)
        switch("tex", tr("view.textures"), True, self._set_tex)
        for key, label, attr in (("light", tr("view.lighting"), "lighting"), ("detail", tr("view.detail"), "detail"),
                                 ("grass", tr("view.grass"), "grass")):
            switch(key, label, True, lambda v, a=attr: (setattr(self, a, v), self.update()))
        vm.addSeparator()
        switch("ai", tr("view.ai"), False, lambda v: self._toggle_overlay("ai", v))
        switch("cform", tr("view.cform"), False, lambda v: self._toggle_overlay("cform", v))
        switch("particles", tr("view.particles"), True, self._set_particles_on)
        self.view_btn.setMenu(vm)
        self.level_actions = [self.view_actions[k] for k in ("light", "detail", "grass", "ai", "cform", "particles")]
        # 1 - 4 views
        self.layout_btn = QToolButton()
        self.layout_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        lm = QMenu(self)
        grp = QActionGroup(self)
        for n in (1, 2, 3, 4):
            a = QAction(tr("view.layout", n=n), self)
            a.setCheckable(True)
            a.setChecked(n == 1)
            a.triggered.connect(lambda _c=False, n=n: self.set_views(n))
            grp.addAction(a)
            lm.addAction(a)
        self.layout_btn.setMenu(lm)
        self.layout_btn.setText(tr("view.layout", n=1) + " ▾")
        # gizmo: move / rotate / scale
        self.gizmo_btns = {}
        ggrp = QActionGroup(self)
        for key, sym in (("move", "✥"), ("rotate", "⟳"), ("scale", "⤢")):
            b = QToolButton()
            a = QAction(sym, self)
            a.setCheckable(True)
            a.setChecked(key == "move")
            a.setToolTip(tr("giz." + key))
            a.triggered.connect(lambda _c=False, k=key: self._set_gizmo(k))
            ggrp.addAction(a)
            b.setDefaultAction(a)
            self.gizmo_btns[key] = b
        # recompute: the button does everything, its menu one step
        self.rc_btn = QToolButton()
        self.rc_btn.setText(tr("rc.button"))
        self.rc_btn.setToolTip(tr("rc.all_tip"))
        self.rc_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.rc_btn.clicked.connect(lambda: self.recomputeRequested.emit("all"))
        rm = QMenu(self)
        self.rc_actions = {}
        for key in ("all", "collision", "ai", "graph", "light"):
            a = rm.addAction(tr("rc." + key))
            a.setToolTip(tr("rc." + key + "_tip"))
            a.triggered.connect(lambda _c=False, k=key: self.recomputeRequested.emit(k))
            self.rc_actions[key] = a
            if key == "all":
                rm.addSeparator()
        rm.setToolTipsVisible(True)
        self.rc_btn.setMenu(rm)
        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#e8ecf0; background:rgba(20,24,28,150); padding:2px 6px; border-radius:3px;")
        self.hint.hide()   # only short messages (the flight speed); the controls are in Docs -> Controls
        # compiled level or its decompiled SDK scene
        self.source_btn = QToolButton()
        self.source_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.source_btn.hide()
        self._source_switch = None
        # the sky: a weather hour or a cube map of the game's textures/sky
        self.sky_btn = QToolButton()
        self.sky_btn.setText(tr("sky.menu") + " ▾")
        self.sky_btn.setToolTip(tr("sky.tip"))
        self.sky_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.sky_btn.hide()
        self.sky_entries, self.sky_sel, self.sky_tex, self.sky_prog, self.sky_vbo = [], None, None, None, None
        self._sky_pending = None                 # (size, faces) decoded in a worker, uploaded in paintGL
        # what was moved goes out: the compiled level's export, or the SDK scene's save (also in the right-click menu)
        self.export_btn = QToolButton()
        self.export_btn.clicked.connect(self.exportRequested.emit)
        self.export_btn.hide()
        self.game_btn = QToolButton()          # SDK scene: straight into the compiled level
        self.game_btn.clicked.connect(self.gameExportRequested.emit)
        self.game_btn.hide()
        self._source_current = "compiled"
        self.edit_widgets = [self.layout_btn, self.rc_btn] + list(self.gizmo_btns.values())
        for w in [self.view_btn, self.sky_btn, self.source_btn] + self.edit_widgets + [self.export_btn, self.game_btn]:
            w.setStyleSheet(style)
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            bar.addWidget(w)
        bar.addStretch(1)
        lay.addLayout(bar)
        lay.addStretch(1)
        self.busy_box = QWidget()
        bl = QHBoxLayout(self.busy_box)
        bl.setContentsMargins(0, 0, 0, 0)
        self.busy_label = QLabel("")
        self.busy_bar = QProgressBar()
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setMaximumWidth(260)
        self.busy_bar.setMaximumHeight(10)
        bl.addWidget(self.busy_label)
        bl.addWidget(self.busy_bar)
        bl.addStretch(1)
        self.busy_label.setStyleSheet("color:#e8ecf0; background:rgba(20,24,28,150); padding:2px 6px; border-radius:3px;")
        self.busy_box.hide()
        lay.addWidget(self.busy_box)
        lay.addWidget(self.hint)
        # selection: the picked instance, its highlight, the edit in progress, undo
        self.sel = None
        self._hl = None             # (IBO, element count) of the selected instance's triangles
        self._hl_dirty = False
        self._tris = {}             # instance -> its triangles (global ids)
        self._upd = set()           # instances whose vertices must go to the card
        self._appends = []          # ("v" / "i", first, end): ranges of placed objects still to send to the card
        self._cap = (0, 0)          # room in the vertex and index buffers (records)
        self.setAcceptDrops(True)
        self._op = None             # {"mode": move/rotate/scale, "axis", "m0", "x0", "hit0"}
        self.undo = []
        self.edited = set()         # instances changed since the scene was loaded
        self._press = None
        self.inspector = self._make_inspector()
        lay.insertWidget(1, self.inspector, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)

    # ------------------------------------------------------------------ selection panel
    def _make_inspector(self):
        w = QWidget()
        w.setObjectName("inspector")
        w.setStyleSheet("#inspector { background: rgba(20,24,28,200); border-radius: 4px; } "
                        "QLabel { color: #e8ecf0; } QDoubleSpinBox { min-width: 74px; } QPushButton { padding: 2px 8px; }")
        g = QGridLayout(w)
        g.setContentsMargins(8, 6, 8, 6)
        g.setHorizontalSpacing(4)
        w.setFixedWidth(INSPECTOR_W)
        self.ins_title = QLabel("")
        self.ins_sub = QLabel("")
        self.ins_sub.setStyleSheet("color: #aab4be;")
        g.addWidget(self.ins_title, 0, 0, 1, 4)
        g.addWidget(self.ins_sub, 1, 0, 1, 4)
        self.ins_spin = {}
        rows = (("pos", tr("sel.pos"), -100000, 100000, 0.05, 3), ("rot", tr("sel.rot"), -360, 360, 1.0, 2),
                ("scale", tr("sel.scale"), 0.001, 1000, 0.01, 3))
        for r, (key, label, lo, hi, step, dec) in enumerate(rows, 2):
            g.addWidget(QLabel(label), r, 0)
            for c in range(3):
                sb = QDoubleSpinBox()
                sb.setRange(lo, hi)
                sb.setSingleStep(step)
                sb.setDecimals(dec)
                sb.setKeyboardTracking(False)
                sb.valueChanged.connect(self._spin_edit)
                g.addWidget(sb, r, c + 1)
                self.ins_spin[key, c] = sb
        bar = QHBoxLayout()
        self.ins_reset = QPushButton(tr("sel.reset"))
        self.ins_reset.clicked.connect(self.reset_selected)
        self.ins_undo = QPushButton(tr("sel.undo"))
        self.ins_undo.clicked.connect(self.undo_last)
        bar.addWidget(self.ins_reset)
        bar.addWidget(self.ins_undo)
        bar.addStretch(1)
        g.addLayout(bar, 5, 0, 1, 4)
        self.ins_help = QLabel(tr("sel.keys"))
        self.ins_help.setWordWrap(True)
        self.ins_help.setStyleSheet("color: #aab4be;")
        g.addWidget(self.ins_help, 6, 0, 1, 4)
        for x in w.findChildren(QWidget):
            if not isinstance(x, QDoubleSpinBox):
                x.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        w.hide()
        self._filling = False
        return w

    def _fill_inspector(self):
        I = self.instance()
        if I is None:
            self.inspector.hide()
            return
        self._filling = True
        pos, hpb, sc_ = decompose(I["matrix"])
        for c in range(3):
            self.ins_spin["pos", c].setValue(float(pos[c]))
            self.ins_spin["rot", c].setValue(math.degrees(hpb[c]))
            self.ins_spin["scale", c].setValue(float(sc_[c]))
            self.ins_spin["scale", c].setEnabled(I.get("kind") != "spawn" and not I.get("marker"))
        self._filling = False
        title, sub = self.describe(I)
        fm = self.ins_title.fontMetrics()
        room = (max(self.inspector.width(), 200) if getattr(self, "_docked", False) else INSPECTOR_W) - 20
        self.ins_title.setText(fm.elidedText(title, Qt.TextElideMode.ElideRight, room))
        self.ins_sub.setText(fm.elidedText(sub, Qt.TextElideMode.ElideMiddle, room))
        self.ins_sub.setVisible(bool(sub))
        self.inspector.setToolTip(f"{title}\n{sub}".strip())
        hf = self.ins_help.fontMetrics()
        self.ins_help.setMinimumHeight(hf.boundingRect(0, 0, (max(self.inspector.width(), 200) if getattr(self, "_docked", False)
                                                              else INSPECTOR_W) - 28, 2000, int(Qt.TextFlag.TextWordWrap),
                                                       self.ins_help.text()).height() + 4)
        self.inspector.show()
        lay = self.inspector.layout()
        wid = max(self.inspector.width(), 200) if getattr(self, "_docked", False) else INSPECTOR_W
        h = lay.totalHeightForWidth(wid) if hasattr(lay, "totalHeightForWidth") else lay.heightForWidth(wid)
        self.inspector.setFixedHeight(max(h, self.inspector.sizeHint().height()))

    @staticmethod
    def describe(I):
        """-> (title, second line) of an instance."""
        if I.get("kind") == "sdk":
            return I.get("name", ""), (I.get("visual") or "").replace("\\", "/")
        if I.get("kind") == "spawn":
            return f"{I.get('name', '')} · {I.get('section', '')}", (I.get("visual") or "").replace("\\", "/")
        tex = ", ".join(t.replace("\\", "/") for t in I.get("textures", [])[:3])
        return tr("sel.prop", n=I["id"], m=I.get("model", 0), c=I.get("copies", 1)), tex

    def _spin_edit(self, _v=None):
        I = self.instance()
        if I is None or self._filling:
            return
        pos = [self.ins_spin["pos", c].value() for c in range(3)]
        hpb = [math.radians(self.ins_spin["rot", c].value()) for c in range(3)]
        scl = [self.ins_spin["scale", c].value() for c in range(3)]
        self.undo.append((self.sel, I["matrix"].copy()))
        self.set_matrix(self.sel, compose(pos, hpb, scl))

    def _set_wire(self, v):
        self.wire = v
        self.update()

    def _set_tex(self, v):
        self.textured = v
        self.update()

    # ------------------------------------------------------------------ scene
    @staticmethod
    def prepare_scene(meshes, instances=None):
        """Any thread: meshes -> one vertex and one index array, batches sorted for drawing, the cell grid
        (see scene.build)."""
        return sc.build(meshes, instances)

    def set_scene(self, meshes, resolver=None, mode="orbit"):
        self.set_prepared(self.prepare_scene(meshes), resolver, mode)

    def set_prepared(self, prep, resolver=None, mode="orbit"):
        """GUI thread: a scene from prepare_scene. Buffers go to the card over several frames (see _upload)."""
        self.resolver = resolver
        self.mode = mode
        self._scene = prep
        self.ps_live, self.ps_tex, self.ps_lib = {}, {}, None
        self._ps_timer.stop()
        self.sky_btn.setVisible(mode == "fly" and bool(self.sky_entries))
        lo, hi = prep["lo"], prep["hi"]
        c = (lo + hi) / 2
        self.center = QVector3D(float(c[0]), float(c[1]), float(-c[2]))   # GL space: Z is flipped
        self.radius = float(np.linalg.norm(hi - lo) / 2) or 1.0
        self.act = 0
        if mode == "orbit":
            self.cams[0] = Camera()
            self.yaw, self.pitch, self.dist = 0.6, 0.25, self.radius * 2.6
        else:
            # overview from outside, looking down at the middle of the level; the other views: top, front, side
            r = self.radius
            self.cams = [Camera(yaw=0.6, pitch=-0.6), Camera(yaw=0.0, pitch=-1.5697, ortho=True, osize=r * 0.6),
                         Camera(yaw=0.0, pitch=0.0, ortho=True, osize=r * 0.4), Camera(yaw=-math.pi / 2, pitch=0.0, ortho=True, osize=r * 0.4)]
            self.cams[1].face, self.cams[2].face, self.cams[3].face = "cube.top", "cube.front", "cube.right"
            for k, cam in enumerate(self.cams):
                cp = math.cos(cam.pitch)
                d = QVector3D(math.sin(cam.yaw) * cp, math.sin(cam.pitch), -math.cos(cam.yaw) * cp)
                cam.eye = self.center - d * (r * (1.1 if k == 0 else 1.5))
            self.speed = max(self.radius / 12, 3.0)
        self.hint.hide()
        for a in self.level_actions:
            a.setVisible(mode == "fly")
        for w in self.edit_widgets:
            w.setVisible(mode == "fly")
        self.source_btn.hide()
        self.rc_btn.setVisible(mode == "fly" and bool(prep.get("instances")))
        for k in list(self.overlays):
            self._drop_overlay(k)
        self.overlays = {}
        for k in ("ai", "cform"):
            self.view_actions[k].blockSignals(True)
            self.view_actions[k].setChecked(False)
            self.view_actions[k].blockSignals(False)
            self.show_overlay[k] = False
        self.sel, self._op, self.undo, self.edited, self._tris, self._upd = None, None, [], set(), {}, set()
        self._appends = []
        self._source_current = "compiled"
        self._has_twin = False
        self.update_export_btn()
        self._hl_dirty = True
        self.inspector.hide()
        self.set_recompute_state({})
        self._dirty = True
        self.update()

    def clear(self):
        self.set_scene([])

    # ------------------------------------------------------------------ GL
    def initializeGL(self):
        try:
            prof = QOpenGLVersionProfile()
            prof.setVersion(2, 1)
            self.f = QOpenGLVersionFunctionsFactory.get(prof, self.context())
            if self.f is None:
                raise RuntimeError("OpenGL 2.1 functions are not available")
            p = QOpenGLShaderProgram(self)
            if not p.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, VS) or \
               not p.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, FS):
                raise RuntimeError(p.log())
            for i, n in enumerate(("a_pos", "a_nor", "a_uv", "a_uv2", "a_light")):
                p.bindAttributeLocation(n, i)
            if not p.link():
                raise RuntimeError(p.log())
            self.prog = p
            self.context().aboutToBeDestroyed.connect(self._release)
        except Exception as e:  # noqa: BLE001
            self.ok = False
            self.error = str(e)

    def _release(self):
        self.makeCurrent()
        self._drop_buffers()
        for t in self._tex.values():
            if t:
                t.destroy()
        self._gpu, self._tex = [], {}
        self.doneCurrent()

    def _drop_buffers(self):
        for b in (self._vbo, self._ibo):
            if b is not None:
                b.destroy()
        self._vbo = self._ibo = None

    def view_state(self):
        """What a save keeps of this view: cameras, windows, zoom, speed, sky, switches (JSON-friendly)."""
        v3 = lambda q: [round(q.x(), 4), round(q.y(), 4), round(q.z(), 4)]  # noqa: E731
        st = {"mode": self.mode, "views_n": self.views_n, "split": list(self.split), "act": self.act, "speed": self.speed,
              "dist": self.dist, "center": v3(self.center), "gizmo": self.gizmo_mode,
              "cams": [{"eye": v3(c.eye), "yaw": c.yaw, "pitch": c.pitch, "ortho": c.ortho, "osize": c.osize,
                        "face": c.face} for c in self.cams],
              "flags": {k: a.isChecked() for k, a in self.view_actions.items() if k not in ("ai", "cform")}}
        if self.mode == "orbit":
            st["yaw"], st["pitch"] = self.yaw, self.pitch
        if self.sky_sel is not None:
            st["sky"] = {k: self.sky_sel[k] for k in ("group", "label", "texture")}
        return st

    def apply_view_state(self, st, cameras_only=False):
        """Put a saved view back (after set_prepared); a missing part keeps what the new scene set."""
        if not st or st.get("mode") != self.mode:
            return
        try:
            cams = []
            for c in st.get("cams") or []:
                cam = Camera(QVector3D(*c["eye"]), c["yaw"], c["pitch"], bool(c.get("ortho")), float(c.get("osize", 50.0)))
                cam.face = c.get("face")
                cams.append(cam)
            if self.mode == "fly" and cams:
                while len(cams) < len(self.cams):
                    cams.append(self.cams[len(cams)])
                self.cams = cams[:max(4, len(cams))]
                self.speed = float(st.get("speed", self.speed))
                sp = st.get("split")
                if isinstance(sp, list) and len(sp) == 2:
                    self.split = [max(0.1, min(0.9, float(v))) for v in sp]
                self.set_views(int(st.get("views_n", self.views_n)))
                self.act = min(int(st.get("act", 0)), self.views_n - 1)
            elif self.mode == "orbit":
                self.dist = float(st.get("dist", self.dist))
                self.yaw, self.pitch = float(st.get("yaw", self.yaw)), float(st.get("pitch", self.pitch))
            if cameras_only:
                self.update()
                return
            if st.get("gizmo") in getattr(self, "gizmo_btns", {}):
                self.gizmo_btns[st["gizmo"]].click()
            for k, on in (st.get("flags") or {}).items():
                a = self.view_actions.get(k)
                if a is not None and a.isVisible() and a.isChecked() != bool(on):
                    a.setChecked(bool(on))
            sky = st.get("sky")
            if sky and self.mode == "fly":
                pick = [e for e in self.sky_entries if e["texture"] == sky["texture"] and e["label"] == sky["label"]] or \
                       [e for e in self.sky_entries if e["texture"] == sky["texture"]]
                if pick:
                    self.set_sky(pick[0])
                    self.set_sky_catalog(self.sky_entries)      # the menu marks it
        except (KeyError, TypeError, ValueError):
            pass
        self.update()

    def keep_camera(self):
        """Camera state, to restore after the scene is rebuilt (grass added later)."""
        return (self.mode, QVector3D(self.eye), self.yaw, self.pitch, self.dist, QVector3D(self.center), self.speed)

    def restore_camera(self, st):
        self.mode, self.eye, self.yaw, self.pitch, self.dist, self.center, self.speed = st
        self.update()

    def _gl_draw_funcs(self):
        """glDrawElements / glMultiDrawElements with byte offsets into the bound IBO (PyQt's own wrappers only take
        client arrays), called through ctypes at the addresses the context gives."""
        if self._de is not None:
            return
        F = ctypes.WINFUNCTYPE if sys.platform == "win32" else ctypes.CFUNCTYPE
        ctx = self.context()
        a = ctx.getProcAddress(b"glDrawElements")
        self._de = F(None, ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p)(int(a)) if a else None
        m = ctx.getProcAddress(b"glMultiDrawElements")
        self._mde = F(None, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_int)(int(m)) if m else None

    def _upload(self):
        """Called from paintGL. A new scene: the old buffers and textures go away; the vertex and index arrays go to
        the card a slice per frame (~25 ms), so a level of millions of triangles does not freeze the window."""
        if self._dirty:
            self._drop_buffers()
            for t in self._tex.values():   # textures of the previous scene (lightmap names repeat between levels)
                if t:
                    t.destroy()
            self._gpu, self._tex, self._futures, self._pending = [], {}, [], []
            self._gen += 1
            self._names = []
            self._dirty = False
            sc_ = self._scene
            self._up = None
            if sc_ is not None and len(sc_["i"]):
                self._vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                self._ibo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
                jobs = []
                spare = self.mode == "fly"          # a level: room for objects placed later
                self._cap = (len(sc_["v"]) + (SPARE_V if spare else 0), len(sc_["i"]) + (SPARE_I if spare else 0))
                for buf, arr, cap in ((self._vbo, sc_["v"], self._cap[0] * 36), (self._ibo, sc_["i"], self._cap[1] * 4)):
                    buf.create()
                    buf.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
                    buf.bind()
                    buf.allocate(cap)
                    jobs.append([memoryview(arr.view(np.uint8).reshape(-1)), buf, 0])
                self._up = jobs
                self._up_total = sum(len(j[0]) for j in jobs)
        end = time.time() + 0.025
        while self._up and time.time() < end:
            data, buf, off = self._up[0]
            n = min(UPLOAD_SLICE, len(data) - off)
            buf.bind()
            buf.write(off, data[off:off + n].tobytes(), n)
            self._up[0][2] += n
            if self._up[0][2] >= len(data):
                self._up.pop(0)
        if self._up:
            done = self._up_total - sum(len(j[0]) - j[2] for j in self._up)
            self._busy(tr("load.gpu"), done >> 20, self._up_total >> 20)
            QTimer.singleShot(0, self.update)
            return
        if self._scene is not None and not self._gpu and self._vbo is not None:
            self._gpu = self._scene["batches"]
            if self.mode != "fly":   # models: the arrays are not needed after the upload (levels keep them for picking)
                self._scene["v"] = self._scene["v"][:0]
            names = []
            for b in self._gpu:
                for t in b["tex"]:
                    if t and t not in names:
                        names.append(t)
            if names and self.resolver:
                self._start_loading(names)
            else:
                self._busy(None)
        elif not self._futures:
            self._busy(None)

    def _busy(self, text, done=0, total=0):
        """The progress line at the bottom of the view: sending to the card, loading textures."""
        if text is None:
            self.busy_box.hide()
            return
        self.busy_label.setText(f"{text}: {done} / {total}")
        self.busy_bar.setRange(0, max(total, 1))
        self.busy_bar.setValue(done)
        self.busy_box.show()

    @staticmethod
    def prepare_texture(data):
        """Worker thread: bytes of a texture file -> ("dxt", data, info) for compressed DDS, which goes to the card as
        is, or ("rgba", w, h, pixels) for everything else (DDS of other formats, TGA, BMP, PNG...)."""
        if data[:4] == b"DDS ":
            i = dds.info(data)
            if i["format"] in DXT and not i["cube"] and i["width"] % 4 == 0 and i["height"] % 4 == 0:
                return ("dxt", data, i)
            w, h, px, _ = dds.decode(data)
            return ("rgba", w, h, px)
        try:
            w, h, px = tga.decode(data)
            return ("rgba", w, h, px)
        except tga.TgaError:
            img = QImage.fromData(data)
            if img.isNull():
                return None
            img = img.convertToFormat(QImage.Format.Format_RGBA8888)
            return ("rgba", img.width(), img.height(), bytes(img.constBits().asstring(img.sizeInBytes())))

    @staticmethod
    def _make_texture(prep):
        """GL thread: a prepared texture -> QOpenGLTexture."""
        if prep[0] == "dxt":
            _, data, i = prep
            w, h = i["width"], i["height"]
            qfmt, bs = DXT[i["format"]]
            sizes, off = [], i["offset"]
            for lv in range(i["mips"]):
                mw, mh = max(1, w >> lv), max(1, h >> lv)
                sz = ((mw + 3) // 4) * ((mh + 3) // 4) * bs
                if off + sz > len(data):
                    break
                sizes.append((off, sz))
                off += sz
            if not sizes:
                return None
            t = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
            t.setFormat(qfmt)
            t.setSize(w, h)
            t.setMipLevels(len(sizes))
            t.allocateStorage()
            for lv, (o, sz) in enumerate(sizes):
                t.setCompressedData(lv, sz, data[o:o + sz])
            t.setMinMagFilters(QOpenGLTexture.Filter.LinearMipMapLinear if len(sizes) > 1 else QOpenGLTexture.Filter.Linear,
                               QOpenGLTexture.Filter.Linear)
        else:
            _, w, h, px = prep
            img = QImage(px, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
            t = QOpenGLTexture(img, QOpenGLTexture.MipMapGeneration.GenerateMipMaps)
            t.setMinMagFilters(QOpenGLTexture.Filter.LinearMipMapLinear, QOpenGLTexture.Filter.Linear)
        t.setWrapMode(QOpenGLTexture.WrapMode.Repeat)
        t.setMaximumAnisotropy(8.0)
        return t

    def _start_loading(self, names):
        """Read and decode textures in worker threads (archive reads and LZHUF/LZO run there); GL upload stays here."""
        self._gen += 1
        gen, res = self._gen, self.resolver

        def job(name):
            try:
                data = res(name)
                return name, gen, (self.prepare_texture(data) if data else None)
            except Exception:  # noqa: BLE001 - a broken texture leaves the surface untextured
                return name, gen, None
        pre = getattr(res, "prefetch", None)
        if pre:
            try:
                pre(names)
            except Exception:  # noqa: BLE001 - only a speed-up
                pass
        self._futures = [self._pool.submit(job, n) for n in names]
        self._pending = list(names)
        self._tex_total = len(names)
        self._busy(tr("load.textures"), 0, self._tex_total)
        self._loader.start()

    def _load_textures(self):
        if not self.isValid():
            return
        done = [f for f in self._futures if f.done()]
        if done:
            self.makeCurrent()
            end = time.time() + 0.015
            for f in done:
                self._futures.remove(f)
                name, gen, prep = f.result()
                if gen != self._gen:
                    continue
                tex = None
                if prep is not None:
                    try:
                        tex = self._make_texture(prep)
                    except Exception:  # noqa: BLE001
                        tex = None
                self._tex[name] = tex
                if name in self._pending:
                    self._pending.remove(name)
                if time.time() > end:
                    break
            self.doneCurrent()
            self._busy(tr("load.textures"), self._tex_total - len(self._futures), self._tex_total)
            now = time.time()
            if now - self._last_paint > 0.15 or not self._futures:
                self._last_paint = now
                self.update()
        if not self._futures:
            self._loader.stop()
            self._busy(None)

    # ---- views and cameras
    def _rects(self):
        """Views in widget coordinates: 1 whole, 2 side by side, 3 one left + two right, 4 a 2 x 2 grid."""
        w, h = max(2, self.width()), max(2, self.height())
        n = self.views_n if self.mode == "fly" else 1
        hw, hh = int(w * self.split[0]), int(h * self.split[1])
        if n == 1:
            return [(0, 0, w, h)]
        if n == 2:
            return [(0, 0, hw, h), (hw, 0, w - hw, h)]
        if n == 3:
            return [(0, 0, hw, h), (hw, 0, w - hw, hh), (hw, hh, w - hw, h - hh)]
        return [(0, 0, hw, hh), (hw, 0, w - hw, hh), (0, hh, hw, h - hh), (hw, hh, w - hw, h - hh)]

    def _divider_at(self, x, y):
        """The view border under the mouse: "x" (between left and right), "y" (between top and bottom), "xy" or None."""
        n = self.views_n if self.mode == "fly" else 1
        if n < 2:
            return None
        sx, sy = self.width() * self.split[0], self.height() * self.split[1]
        k = ""
        if abs(x - sx) <= 4:
            k += "x"
        if (n == 4 or (n == 3 and x > sx)) and abs(y - sy) <= 4:
            k += "y"
        return k or None

    def _split_cursor(self, kind):
        if kind is None:
            self.unsetCursor()
        else:
            self.setCursor({"x": Qt.CursorShape.SplitHCursor, "y": Qt.CursorShape.SplitVCursor,
                            "xy": Qt.CursorShape.SizeAllCursor}[kind])

    def _view_at(self, x, y):
        for i, (rx, ry, rw, rh) in enumerate(self._rects()):
            if rx <= x < rx + rw and ry <= y < ry + rh:
                return i
        return self.act

    def set_views(self, n):
        self.views_n = max(1, min(4, int(n)))
        self.act = min(self.act, self.views_n - 1)
        self.layout_btn.setText(tr("view.layout", n=self.views_n) + " ▾")
        self.setMouseTracking(self.views_n > 1)    # the cursor changes over the view borders
        self.update()

    def _set_gizmo(self, key):
        self.gizmo_mode = key
        self.update()

    def _cam_up(self, cam):
        """Up of a camera; straight down or up the world's up is undefined, so the heading gives it."""
        if abs(cam.pitch) > 1.5:
            return QVector3D(math.sin(cam.yaw), 0, -math.cos(cam.yaw)) * (1 if cam.pitch < 0 else -1)
        return QVector3D(0, 1, 0)

    def _matrices(self, i=None):
        i = self.act if i is None else i
        rects = self._rects()
        rx, ry, w, h = rects[min(i, len(rects) - 1)]
        w, h = max(1, w), max(1, h)
        cam = self.cams[i]
        proj, view = QMatrix4x4(), QMatrix4x4()
        if self.mode == "orbit":
            cp = math.cos(cam.pitch)
            eye = self.center + QVector3D(math.sin(cam.yaw) * cp, math.sin(cam.pitch), math.cos(cam.yaw) * cp) * self.dist
            proj.perspective(40.0, w / h, max(self.dist * 0.01, self.radius * 0.002), self.dist + self.radius * 20)
            view.lookAt(eye, self.center, QVector3D(0, 1, 0))
        else:
            far = max(self.radius * 6, 3000.0)
            if cam.ortho:
                a = w / h
                proj.ortho(-cam.osize * a, cam.osize * a, -cam.osize, cam.osize, -far, far)
            else:
                proj.perspective(60.0, w / h, 0.1, far)
            view.lookAt(cam.eye, cam.eye + self._dir(cam), self._cam_up(cam))
        model = QMatrix4x4()
        model.scale(1, 1, -1)   # X-Ray is left-handed
        return proj * view * model

    def _dir(self, cam=None):
        cam = cam or self.cams[self.act]
        cp = math.cos(cam.pitch)
        return QVector3D(math.sin(cam.yaw) * cp, math.sin(cam.pitch), -math.cos(cam.yaw) * cp)

    def view_face(self, i, face):
        """A view looks at the scene from a side of the navigation cube (orthographic), at what it looked at."""
        cam = self.cams[i]
        for key, (label, yaw, pitch) in CUBE_FACES.items():
            if label == face:
                dist = cam.osize / math.tan(math.radians(30)) if cam.ortho else 30.0
                target = cam.eye + self._dir(cam) * dist
                cam.yaw, cam.pitch, cam.ortho, cam.face = yaw, pitch, True, face
                cam.osize = dist * math.tan(math.radians(30))
                cam.eye = target - self._dir(cam) * max(dist, self.radius * 1.5)
                self.update()
                return

    def toggle_ortho(self, i):
        cam = self.cams[i]
        if cam.ortho:
            dist = cam.osize / math.tan(math.radians(30))
            target = cam.eye + self._dir(cam) * max(dist, self.radius * 1.5)
            cam.ortho, cam.face = False, None
            cam.eye = target - self._dir(cam) * dist
        else:
            cam.ortho, cam.osize = True, 30.0 * math.tan(math.radians(30))
        self.update()

    def project(self, P, i):
        """X-Ray point -> widget coordinates in view i, or None behind the camera."""
        rx, ry, w, h = self._rects()[i]
        m = self._matrices(i)
        c = np.array(m.data(), np.float64).reshape(4, 4).T @ np.array([P[0], P[1], P[2], 1.0])
        if c[3] <= 1e-6:
            return None
        return QPointF(rx + (c[0] / c[3] * 0.5 + 0.5) * w, ry + (0.5 - c[1] / c[3] * 0.5) * h)

    def _u(self, name, value):
        """A uniform by its cached location, set only when it changes (hundreds of batches per frame)."""
        last = self._uval.get(name)
        if last is not None and last == value:
            return
        self._uval[name] = value
        self.prog.setUniformValue(self._loc[name], value)

    def _visible(self, mvp, cam=None, sc_=None):
        """Cells in view (and near enough for grass); None draws everything (a model: one cell)."""
        sc_ = self._scene if sc_ is None else sc_
        if sc_ is None or len(sc_["boxes"]) <= 1:
            return None, None
        m = np.array(mvp.data(), np.float64).reshape(4, 4).T     # Qt keeps it column-major
        vis = sc.visible_cells(sc.frustum_planes(m), sc_["boxes"]) & ~sc_["empty"]
        cam = cam or self.cams[self.act]
        eye = np.array([cam.eye.x(), cam.eye.y(), -cam.eye.z()]) if self.mode == "fly" and not cam.ortho else None
        near = sc.near_cells(eye, sc_["boxes"], GRASS_DIST) & vis if eye is not None else vis
        return vis, near

    def paintGL(self):
        f = self.f
        if not self.ok or f is None:
            return
        if self._dirty or self._up or (self._scene is not None and not self._gpu and self._vbo is not None):
            self._upload()
        bg = QColor(theme.palette()["bg"])
        if self.mode == "fly" and self.lighting and not self.wire and self._gpu:
            bg = QColor(138, 158, 178)   # daylight sky behind a lit level
        dpr = self.devicePixelRatioF()
        f.glViewport(0, 0, int(self.width() * dpr), int(self.height() * dpr))
        f.glClearColor(bg.redF(), bg.greenF(), bg.blueF(), 1.0)
        f.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        if not self._gpu or self._up:
            return   # the scene is drawn once it is all on the card: slices go faster without redrawing a half scene
        self._gl_draw_funcs()
        self._flush_edits()
        self._upload_overlays()
        rects = self._rects()
        H = self.height()
        f.glEnable(GL_SCISSOR_TEST)
        for i, (rx, ry, rw, rh) in enumerate(rects):
            vp = (int(rx * dpr), int((H - ry - rh) * dpr), int(rw * dpr), int(rh * dpr))
            f.glViewport(*vp)
            f.glScissor(*vp)
            f.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            self._draw_view(f, i, stats=(i == 0))
        f.glDisable(GL_SCISSOR_TEST)
        f.glViewport(0, 0, int(self.width() * dpr), int(H * dpr))
        if self.mode == "fly":
            # hand the context to QPainter clean: no depth test, no buffers or attribute arrays of ours
            f.glDisable(GL_DEPTH_TEST)
            f.glDepthMask(True)
            for loc in range(5):
                self.prog.disableAttributeArray(loc)
            QOpenGLBuffer.release(QOpenGLBuffer.Type.VertexBuffer)
            QOpenGLBuffer.release(QOpenGLBuffer.Type.IndexBuffer)
            self._paint_overlay(rects)

    def _draw_view(self, f, vi, stats=False):
        cam = self.cams[vi]
        self._draw_sky(f, vi, cam)
        f.glEnable(GL_DEPTH_TEST)
        f.glDepthMask(True)
        f.glDisable(GL_BLEND)
        f.glDisable(GL_CULL_FACE)
        f.glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if self.wire else GL_FILL)
        p = self.prog
        p.bind()
        if not self._loc:
            self._loc = {n: p.uniformLocation(n) for n in UNIFORMS}
        self._uval = {}
        mvp = self._matrices(vi)
        p.setUniformValue(self._loc["u_mvp"], mvp)
        for i, n in enumerate(SAMPLERS):
            p.setUniformValue(self._loc[n], i)
        grey = (0.62, 0.66, 0.72) if not self.wire else (0.35, 0.6, 0.9)
        p.setUniformValue(self._loc["u_color"], QVector3D(*grey))
        p.setUniformValue(self._loc["u_bright"], float(self.bright))
        self._bind_attribs(self._vbo)
        self._ibo.bind()
        vis, near = self._visible(mvp, cam)
        draws = 0
        blending = False
        plain = not self.textured or self.wire
        bound = [None] * 7
        for b in self._gpu:
            if b["grass"] and (not self.grass or (b["tex"][0] in self._tex and self._tex[b["tex"][0]] is None)):
                continue   # grass whose texture is missing would be white blobs
            if vis is not None:
                sel = (near if b["grass"] else vis)[b["cells"]]
                if not sel.any():
                    continue
                starts, counts = b["starts"][sel], b["counts"][sel]
            else:
                starts, counts = None, None
            tx = [None if plain else self._tex.get(n) for n in b["tex"]]
            tex = tx[0]
            if b["kind"] == 2 and not blending:
                f.glEnable(GL_BLEND)
                f.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                f.glDepthMask(False)
                blending = True
            dmode = b["dmode"] if (tex and self.detail) else 0
            if dmode == 2 and not all(tx[k] for k in (2, 3, 4, 5, 6)):
                dmode = 1 if tx[2] else 0
            if dmode == 1 and not tx[2]:
                dmode = 0
            self._u("u_has_tex", 1.0 if tex else 0.0)
            self._u("u_aref", 0.5 if (b["kind"] == 1 and tex) else 0.0)
            self._u("u_alpha", 1.0 if (b["kind"] == 2 and tex) else (0.35 if b["kind"] == 2 else 0.0))
            self._u("u_lit", 1.0 if (b["lit"] and self.lighting and not self.wire) else 0.0)
            self._u("u_dmode", float(dmode))
            self._u("u_dscale", b["dscale"])
            lm = self._tex.get(b["tex"][1]) if not self.wire else None   # lightmaps stay on with textures off
            self._u("u_has_lm", 1.0 if lm else 0.0)
            self._u("u_lm_sun", b["lm_sun"])
            for unit, t in ((0, tex), (1, lm)) + tuple((u, tx[u] if dmode else None) for u in (2, 3, 4, 5, 6)):
                if t is not None and bound[unit] is not t:
                    t.bind(unit)
                    bound[unit] = t
            if starts is None:
                self._de(GL_TRIANGLES, b["count"], GL_UNSIGNED_INT, b["first"] * 4)
                draws += 1
            elif len(starts) == 1 or self._mde is None:
                for st, cn in zip(starts.tolist(), counts.tolist()):
                    self._de(GL_TRIANGLES, cn, GL_UNSIGNED_INT, st * 4)
                    draws += 1
            else:
                cnt = np.ascontiguousarray(counts, np.int32)
                offs = np.ascontiguousarray(starts * 4, np.uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else np.uint32)
                self._mde(GL_TRIANGLES, cnt.ctypes.data, GL_UNSIGNED_INT, offs.ctypes.data, len(cnt))
                draws += 1
        if blending:
            f.glDepthMask(True)
            f.glDisable(GL_BLEND)
        f.glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        self._draw_highlight(f, p)
        self._draw_overlays(f, p, mvp, cam)
        p.release()
        self._draw_particles(f, mvp, cam)
        p.bind()
        if stats:
            self.stats = {"draws": draws, "cells": int(vis.sum()) if vis is not None else 1}

    # ------------------------------------------------------------------ sky
    SKY_VS = """#version 120
attribute vec2 a_pos; varying vec2 v_ndc;
void main() { v_ndc = a_pos; gl_Position = vec4(a_pos, 0.99999, 1.0); }
"""
    SKY_FS = """#version 120
uniform mat4 u_inv; uniform samplerCube u_sky; uniform vec3 u_tint; uniform float u_rot;
varying vec2 v_ndc;
void main() {
  vec4 a = u_inv * vec4(v_ndc, -1.0, 1.0);
  vec4 b = u_inv * vec4(v_ndc, 1.0, 1.0);
  vec3 d = normalize(b.xyz / b.w - a.xyz / a.w);     // X-Ray world space (the view's Z flip is in u_inv)
  float c = cos(u_rot), s = sin(u_rot);
  d = vec3(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
  gl_FragColor = vec4(textureCube(u_sky, d).rgb * u_tint, 1.0);
}
"""

    def set_sky_catalog(self, entries):
        """entries from core.sky.catalog(): weather hours and cube maps. The sky chosen before stays when the new
        level's game has the same texture."""
        self.sky_entries = list(entries or [])
        m = QMenu(self)
        a = m.addAction(tr("sky.none"), lambda: self.set_sky(None))
        a.setCheckable(True)
        group = QActionGroup(m)
        group.addAction(a)
        a.setChecked(self.sky_sel is None)
        subs = {}
        for e in self.sky_entries:
            g = e["group"] or tr("sky.textures")
            if g not in subs:
                if not e["group"] and subs:
                    m.addSeparator()
                subs[g] = m.addMenu(g)
            label = e["label"] if e["group"] else e["label"]
            act = subs[g].addAction(f"{label}   ·   {e['texture'].split(chr(92))[-1]}" if e["group"] else label,
                                    lambda e=e: self.set_sky(e))
            act.setCheckable(True)
            group.addAction(act)
            if self.sky_sel is not None and e["texture"] == self.sky_sel["texture"] and e["label"] == self.sky_sel["label"]:
                act.setChecked(True)
        self.sky_btn.setMenu(m)
        self.sky_btn.setVisible(self.mode == "fly" and bool(self.sky_entries))
        keep = self.sky_sel
        if keep is not None:
            same = [e for e in self.sky_entries if e["texture"].lower() == keep["texture"].lower()]
            self.set_sky(same[0] if same else None)

    def set_sky(self, entry):
        self.sky_sel = entry
        self._sky_drop = self.sky_tex
        self.sky_tex = None
        self._sky_pending = None
        if entry is None or self.resolver is None:
            self.update()
            return
        res = self.resolver
        gen = object()
        self._sky_gen = gen

        def job():
            from ..core import dds
            data = res(entry["texture"])
            if not data:
                return None
            return dds.decode_cube(data)

        def done(fut):
            if getattr(self, "_sky_gen", None) is not gen:
                return
            try:
                r = fut.result()
            except Exception:  # noqa: BLE001 - not a cube map: no sky
                r = None
            self._sky_pending = r if r else "missing"
            QTimer.singleShot(0, self.update)
        fut = self._pool.submit(job)
        fut.add_done_callback(done)

    def _draw_sky(self, f, vi, cam):
        if self.mode != "fly" or self.sky_sel is None or cam.ortho:
            return
        if self._sky_pending is not None:
            pend, self._sky_pending = self._sky_pending, None
            if pend != "missing":
                size, faces = pend
                t = QOpenGLTexture(QOpenGLTexture.Target.TargetCubeMap)
                t.setSize(size, size)
                t.setFormat(QOpenGLTexture.TextureFormat.RGBA8_UNorm)
                t.allocateStorage(QOpenGLTexture.PixelFormat.RGBA, QOpenGLTexture.PixelType.UInt8)
                F = QOpenGLTexture.CubeMapFace
                for face, px in zip((F.CubeMapPositiveX, F.CubeMapNegativeX, F.CubeMapPositiveY, F.CubeMapNegativeY,
                                     F.CubeMapPositiveZ, F.CubeMapNegativeZ), faces):
                    t.setData(0, 0, face, QOpenGLTexture.PixelFormat.RGBA, QOpenGLTexture.PixelType.UInt8, px)
                t.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)
                t.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
                self.sky_tex = t
        old = getattr(self, "_sky_drop", None)
        if old is not None:
            old.destroy()
            self._sky_drop = None
        if self.sky_tex is None:
            return
        if self.sky_prog is None:
            pr = QOpenGLShaderProgram(self)
            pr.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, self.SKY_VS)
            pr.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, self.SKY_FS)
            pr.bindAttributeLocation("a_pos", 0)
            if not pr.link():
                self.sky_sel = None
                return
            self.sky_prog = pr
            self.sky_vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            self.sky_vbo.create()
            self.sky_vbo.bind()
            tri = np.array([-1, -1, 3, -1, -1, 3], np.float32)
            self.sky_vbo.allocate(tri.tobytes(), tri.nbytes)
        pr = self.sky_prog
        pr.bind()
        inv, _ok = self._matrices(vi).inverted()
        pr.setUniformValue("u_inv", inv)
        pr.setUniformValue("u_sky", 0)
        c = self.sky_sel["color"]
        pr.setUniformValue("u_tint", QVector3D(*[min(4.0, max(0.0, x)) for x in c]))
        pr.setUniformValue("u_rot", float(math.radians(self.sky_sel.get("rotation", 0.0))))
        self.sky_tex.bind(0)
        f.glDisable(GL_DEPTH_TEST)
        f.glDepthMask(False)
        self.sky_vbo.bind()
        pr.enableAttributeArray(0)
        pr.setAttributeBuffer(0, GL_FLOAT, 0, 2, 8)
        f.glDrawArrays(GL_TRIANGLES, 0, 3)
        pr.disableAttributeArray(0)
        QOpenGLBuffer.release(QOpenGLBuffer.Type.VertexBuffer)
        self.sky_tex.release(0)
        f.glDepthMask(True)
        f.glEnable(GL_DEPTH_TEST)
        pr.release()

    # ------------------------------------------------------------------ particles of the level
    PS_DIST, PS_MAX = 150.0, 48

    def set_particles(self, lib):
        """lib: parsed particles.xr (core.particles) or None. Instances with "ps_ref" (a library name) play their
        effect or group where they stand; the nearest ones around the camera run (PS_MAX within PS_DIST)."""
        self.ps_lib = lib
        self.ps_live = {}
        if lib is not None and any(I.get("ps_ref") for I in self.instances()):
            self.ps_time = time.monotonic()
            self._ps_timer.start()
        else:
            self._ps_timer.stop()

    def _set_particles_on(self, v):
        self.ps_on = v
        if not v:
            self.ps_live = {}
        self.update()

    def _cam_world(self, cam):
        """Camera position and axes in X-Ray world space (Z not flipped)."""
        d = self._dir(cam)
        up = self._cam_up(cam)
        r = QVector3D.crossProduct(d, up).normalized()
        u = QVector3D.crossProduct(r, d).normalized()
        w = lambda v: np.array([v.x(), v.y(), -v.z()])  # noqa: E731
        return w(cam.eye), w(r), w(u), w(d)

    def _ps_tick(self):
        if not self.ps_on or self.ps_lib is None or not self.isVisible() or self.mode != "fly":
            return
        from ..core import particles_sim as S
        now = time.monotonic()
        dt, self.ps_time = min(now - self.ps_time, 0.1), now
        eye = self._cam_world(self.cams[self.act])[0]
        cand = [(k, I) for k, I in enumerate(self.instances()) if I.get("ps_ref") and not I.get("hidden")]
        if not cand:
            return
        pos = np.array([I["matrix"][3, :3] for _, I in cand])
        d = np.linalg.norm(pos - eye, axis=1)
        order = np.argsort(d)[:self.PS_MAX]
        want = {cand[i][0] for i in order if d[i] < self.PS_DIST}
        for k in list(self.ps_live):
            if k not in want:
                del self.ps_live[k]
        for k in want:
            if k not in self.ps_live:
                ref = self.instances()[k]["ps_ref"]
                lib = self.ps_lib
                if ref in lib["groups"]:
                    self.ps_live[k] = S.Group(lib["groups"][ref], lib, seed=k)
                elif ref in lib["effects"]:
                    self.ps_live[k] = S.make_effect(lib["effects"][ref], seed=k)
                else:
                    self.ps_live[k] = None
                    continue
                for _ in range(30):                         # already burning when it comes into view
                    self.ps_live[k].advance(S.STEP)
            sim = self.ps_live[k]
            if sim is None:
                continue
            sim.advance(dt)
            if not sim.alive():                              # static particles loop
                sim.reset() if isinstance(sim, S.Group) else self.ps_live.__setitem__(k, S.make_effect(sim.pe, seed=k))
        if self.ps_live:
            self.update()

    def _ps_texture(self, name):
        name = re.sub(r"\.(bmp|tga|dds)$", "", name or "", flags=re.I)   # some effects name the source image
        if name in self.ps_tex:
            return self.ps_tex[name]
        t = None
        data = self.resolver(name) if (self.resolver and name) else None
        if data:
            try:
                from .previews import ImageView
                img, _ = ImageView.decode(data, name + (".dds" if data[:4] == b"DDS " else ".tga"))
                t = QOpenGLTexture(img.convertToFormat(QImage.Format.Format_RGBA8888), QOpenGLTexture.MipMapGeneration.GenerateMipMaps)
                t.setMinMagFilters(QOpenGLTexture.Filter.LinearMipMapLinear, QOpenGLTexture.Filter.Linear)
                t.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
            except Exception:  # noqa: BLE001
                t = None
        self.ps_tex[name] = t
        return t

    def _draw_particles(self, f, mvp, cam):
        if not self.ps_on or not self.ps_live or self.wire:
            return
        from ..core import particles_sim as S
        from .particles_view import FS as PFS, VS as PVS, blend_of
        if self.ps_prog is None:
            pr = QOpenGLShaderProgram(self)
            pr.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, PVS)
            pr.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, PFS)
            for i, n in enumerate(("a_pos", "a_uv", "a_col")):
                pr.bindAttributeLocation(n, i)
            if not pr.link():
                self.ps_on = False
                return
            self.ps_prog = pr
            self.ps_vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            self.ps_vbo.create()
            self.ps_vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            r = np.linspace(-1, 1, 64)
            a = np.exp(-(r[None, :] ** 2 + r[:, None] ** 2) * 3.0)
            px = np.dstack([np.full((64, 64, 3), 255, np.uint8), (a * 255).astype(np.uint8)]).copy()
            self._ps_spot = QOpenGLTexture(QImage(px.data, 64, 64, 256, QImage.Format.Format_RGBA8888).copy())
        eye, right, up, fwd = self._cam_world(cam)
        pr = self.ps_prog
        pr.bind()
        pr.setUniformValue("u_mvp", mvp)
        pr.setUniformValue("u_tex", 0)
        f.glEnable(GL_DEPTH_TEST)
        f.glEnable(GL_BLEND)
        f.glDepthMask(False)
        insts = self.instances()
        for k, sim in self.ps_live.items():
            if sim is None or k >= len(insts):
                continue
            M = insts[k]["matrix"]
            effects = sim.effects() if isinstance(sim, S.Group) else [(sim, sim.pe)]
            for fx, pe in effects:
                if not fx.n:
                    continue
                bl = blend_of(pe["shader"])
                if bl is None:
                    continue                                   # distortion: nothing to see without the scene's copy
                src, dst, premul = bl
                t = self._ps_texture(pe["texture"]) if pe["flags"] & S.D_SPRITE else None
                tri = fx.triangles(right, up, fwd, M, eye if dst == GL_ONE_MINUS_SRC_ALPHA else None, t is None)
                if not len(tri):
                    continue
                if t is None:
                    t = self._ps_spot
                t.bind(0)
                pr.setUniformValue("u_use_tex", 1.0)
                pr.setUniformValue("u_premul", 1.0 if premul else 0.0)
                f.glBlendFunc(src, dst)
                self.ps_vbo.bind()
                self.ps_vbo.allocate(tri.tobytes(), tri.nbytes)
                for loc_, off, cnt in ((0, 0, 3), (1, 12, 2), (2, 20, 4)):
                    pr.enableAttributeArray(loc_)
                    pr.setAttributeBuffer(loc_, GL_FLOAT, off, cnt, 36)
                f.glDrawArrays(GL_TRIANGLES, 0, len(tri))
        for loc_ in range(3):
            pr.disableAttributeArray(loc_)
        QOpenGLBuffer.release(QOpenGLBuffer.Type.VertexBuffer)
        f.glDepthMask(True)
        f.glDisable(GL_BLEND)
        f.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        pr.release()
        self._bind_attribs(self._vbo)
        self._ibo.bind()

    def _bind_attribs(self, vbo):
        p = self.prog
        vbo.bind()
        for loc, typ, off, n in ((0, GL_FLOAT, 0, 3), (1, GL_UNSIGNED_BYTE, 12, 4), (2, GL_FLOAT, 16, 2), (3, GL_FLOAT, 24, 2), (4, GL_UNSIGNED_BYTE, 32, 4)):
            p.enableAttributeArray(loc)
            p.setAttributeBuffer(loc, typ, off, n, 36)

    # ------------------------------------------------------------------ instances: select, move, turn, scale
    def instances(self):
        return self._scene["instances"] if self._scene is not None else []

    def instance(self, k=None):
        k = self.sel if k is None else k
        inst = self.instances()
        return inst[k] if k is not None and 0 <= k < len(inst) else None

    def select(self, k):
        if k is not None and self.instance(k) is None:
            k = None
        if k == self.sel:
            return
        self.sel = k
        self._hl_dirty = True
        self._fill_inspector()
        self.selectionChanged.emit(self.instance())
        self.update()

    def _tris_of(self, k):
        t = self._tris.get(k)
        if t is None:
            t = self._tris[k] = np.nonzero(self._scene["tri_inst"] == k)[0]
        return t

    def set_matrix(self, k, M, record=True):
        """Place instance k with the matrix M (4x4, row vectors); the card gets the new vertices on the next frame."""
        I = self.instance(k)
        if I is None:
            return
        I["matrix"] = np.array(M, np.float64)
        sc_ = self._scene
        V = sc_["v"]
        R, t = I["matrix"][:3, :3].astype(np.float32), I["matrix"][3, :3].astype(np.float32)
        lo, hi = np.full(3, np.inf, np.float32), np.full(3, -np.inf, np.float32)
        for part in I["parts"]:
            a, n = part["v0"], part["count"]
            pos = part["pos0"] @ R + t
            nor = part["nor0"] @ R
            nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
            V["p"][a:a + n] = pos
            V["n"][a:a + n, :3] = np.clip(nor * 127.5 + 127.5, 0, 255)
            lo, hi = np.minimum(lo, pos.min(0)), np.maximum(hi, pos.max(0))
        I["bbox"] = (lo, hi)
        if I.get("hidden"):
            self._collapse(I)
        # the cells holding its triangles must keep covering it, or it would be culled where it stands now
        tris = self._tris_of(k)
        if len(tris) and "tri_cell" in sc_:
            for c in np.unique(sc_["tri_cell"][tris]):
                sc_["boxes"][c, :3] = np.minimum(sc_["boxes"][c, :3], lo)
                sc_["boxes"][c, 3:] = np.maximum(sc_["boxes"][c, 3:], hi)
                sc_["empty"][c] = False
        self._upd.add(k)
        if record:
            self.edited.add(k)
            self.sceneEdited.emit()
            self.update_export_btn()
        if k == self.sel and not self._filling:
            self._fill_inspector()
        self.update()

    # ---- objects placed into a loaded level (the spawner, the library of static objects)
    def add_instances(self, items):
        """items: [(instance dict without parts, meshes in its own space [{pos, nor, uv, idx, texture, shader}])].
        The instances get the next ids, their triangles go to the end of the arrays (new batches) and to the card
        into the room kept there; when the room runs out, the buffers are sent again. -> their ids."""
        sc_ = self._scene
        if sc_ is None or not items:
            return []
        V0, I0 = len(sc_["v"]), len(sc_["i"])
        gx, gz, cell, nx, nz = sc_["grid"]
        recs, idxs, cells, insts, batches = [], [], [], [], []
        vbase, ebase = V0, I0
        ids = []
        for I, meshes in items:
            k = len(sc_["instances"])
            I["id"], I["parts"] = k, []
            I.setdefault("matrix0", np.array(I["matrix"], np.float64))
            M = np.asarray(I["matrix"], np.float64)
            R, t = M[:3, :3].astype(np.float32), M[3, :3].astype(np.float32)
            for m in meshes:
                pos0 = np.asarray(m["pos"], np.float32)
                nor0 = np.asarray(m["nor"], np.float32)
                idx = np.asarray(m["idx"], np.int64).reshape(-1, 3)
                if not len(pos0) or not len(idx):
                    continue
                pos = pos0 @ R + t
                rec = sc.records({"pos": pos, "nor": nor0 @ R, "uv": np.asarray(m["uv"], np.float32)})
                c = pos[idx].mean(1)
                cx = np.clip(((c[:, 0] - gx) / cell).astype(np.int64), 0, nx - 1)
                cz = np.clip(((c[:, 2] - gz) / cell).astype(np.int64), 0, nz - 1)
                tc = (cz * nx + cx).astype(np.int32)
                order = np.argsort(tc, kind="stable")
                tc, idx = tc[order], idx[order]
                u, st, cnt = np.unique(tc, return_index=True, return_counts=True)
                tri = pos[idx]
                lo, hi = tri.min(1), tri.max(1)
                np.minimum.at(sc_["boxes"][:, :3], u, np.minimum.reduceat(lo, st, 0))
                np.maximum.at(sc_["boxes"][:, 3:], u, np.maximum.reduceat(hi, st, 0))
                sc_["empty"][u] = False
                tag = (m.get("shader") or "") + " " + (m.get("texture") or "")
                if sc.HIDE_RE.search(tag):
                    continue
                kind = 2 if sc.BLEND_RE.search(tag) else 1 if sc.AREF_RE.search(tag) else 0
                batches.append({"tex": [sc._fix(m.get("texture")), "", "", "", "", "", ""], "kind": kind, "lit": False,
                                "grass": False, "lm_sun": 1.0, "dscale": 1.0, "dmode": 0, "first": ebase,
                                "count": len(idx) * 3, "vfirst": vbase, "vcount": len(pos), "cells": u.astype(np.int32),
                                "starts": (ebase + st * 3).astype(np.int64), "counts": (cnt * 3).astype(np.int32)})
                I["parts"].append({"v0": vbase, "count": len(pos0), "pos0": pos0, "nor0": nor0, "idx": idx,
                                   "first": 0, "mesh": -1})
                recs.append(rec)
                idxs.append((idx + vbase).astype(np.uint32).reshape(-1))
                cells.append(tc)
                insts.append(np.full(len(idx), k, np.int32))
                vbase += len(pos)
                ebase += len(idx) * 3
            sc_["instances"].append(I)
            ids.append(k)
        if recs:
            sc_["v"] = np.concatenate([sc_["v"]] + recs)
            sc_["i"] = np.concatenate([sc_["i"]] + idxs)
            sc_["tri_cell"] = np.concatenate([sc_["tri_cell"]] + cells)
            sc_["tri_inst"] = np.concatenate([sc_["tri_inst"]] + insts)
            pickable = np.nonzero(sc_["tri_inst"] != sc.GRASS)[0].astype(np.int32)
            sc_["pick_order"] = pickable[np.argsort(sc_["tri_cell"][pickable], kind="stable")]
            sc_["cell_start"] = np.searchsorted(sc_["tri_cell"][sc_["pick_order"]], np.arange(nx * nz + 1)).astype(np.int32)
            bl = sc_["batches"]
            for b in batches:                     # opaque and alpha-tested before the blended ones
                at = next((i for i, x in enumerate(bl) if x["kind"] > b["kind"]), len(bl))
                bl.insert(at, b)
            if self._vbo is not None and len(sc_["v"]) <= self._cap[0] and len(sc_["i"]) <= self._cap[1]:
                self._appends += [("v", V0, len(sc_["v"])), ("i", I0, len(sc_["i"]))]
            elif self._vbo is not None:
                self._regrow()
            new = sorted({b["tex"][0] for b in batches if b["tex"][0] and b["tex"][0] not in self._tex})
            if new and self.resolver:
                self._load_more(new)
        self.update()
        return ids

    def _regrow(self):
        """The room on the card ran out: bigger buffers, everything sent again (over a few frames)."""
        sc_ = self._scene
        self.makeCurrent()
        self._drop_buffers()
        self._cap = (int(len(sc_["v"]) * 1.25) + SPARE_V, int(len(sc_["i"]) * 1.25) + SPARE_I)
        self._vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        self._ibo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
        jobs = []
        for buf, arr, cap in ((self._vbo, sc_["v"], self._cap[0] * 36), (self._ibo, sc_["i"], self._cap[1] * 4)):
            buf.create()
            buf.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            buf.bind()
            buf.allocate(cap)
            jobs.append([memoryview(arr.view(np.uint8).reshape(-1)), buf, 0])
        self.doneCurrent()
        self._appends = []
        self._up = jobs
        self._up_total = sum(len(j[0]) for j in jobs)
        self._hl_dirty = True

    def _load_more(self, names):
        """Textures of placed objects: loaded like the scene's, without dropping the ones still loading."""
        gen, res = self._gen, self.resolver

        def job(name):
            try:
                data = res(name)
                return name, gen, (self.prepare_texture(data) if data else None)
            except Exception:  # noqa: BLE001
                return name, gen, None
        for n in names:
            self._tex.setdefault(n, None)
            self._futures.append(self._pool.submit(job, n))
            self._pending.append(n)
        self._tex_total = getattr(self, "_tex_total", 0) + len(names)
        self._loader.start()

    def remove_placed(self, k):
        """An object placed in this session goes away (hidden, left out of the export and the save)."""
        I = self.instance(k)
        if I is None or not I.get("placed"):
            return
        I["deleted"] = True
        self.set_hidden([k], True)
        self.edited.discard(k)
        self.update_export_btn()
        self.sceneEdited.emit()
        self.placedChanged.emit()

    def drop_point(self, x, y):
        """The point of the scene under (x, y) in the widget, or 8 m in front of the camera there."""
        hit = self.pick_at(x, y)
        if hit is not None:
            return np.asarray(hit[1], np.float64)
        o, d = self.ray(x, y)
        return np.asarray(o + d / max(np.linalg.norm(d), 1e-9) * 8.0, np.float64)

    def dragEnterEvent(self, e):
        if e.mimeData().hasFormat(PLACE_MIME) and self.mode == "fly":
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        if e.mimeData().hasFormat(PLACE_MIME):
            e.acceptProposedAction()

    def dropEvent(self, e):
        if not e.mimeData().hasFormat(PLACE_MIME):
            return
        payload = bytes(e.mimeData().data(PLACE_MIME)).decode("utf-8")
        p = e.position()
        self.act = self._view_at(p.x(), p.y())
        self.placeRequested.emit(payload, self.drop_point(p.x(), p.y()))
        e.acceptProposedAction()

    # ---- hiding and focusing (the scene list in the sidebar)
    def _collapse(self, I):
        """Hidden: every triangle of the instance shrunk to a point (not drawn, not picked)."""
        V = self._scene["v"]
        for part in I["parts"]:
            a, n = part["v0"], part["count"]
            V["p"][a:a + n] = V["p"][a]

    def set_hidden(self, ks, hidden):
        if self._scene is None:
            return
        for k in ks:
            I = self.instance(k)
            if I is None or bool(I.get("hidden")) == bool(hidden):
                continue
            I["hidden"] = bool(hidden)
            if hidden:
                self._collapse(I)
                self._upd.add(k)
                if k == self.sel:
                    self.select(None)
            else:
                self.set_matrix(k, I["matrix"], record=False)
        self.update()

    def focus(self, k):
        """The camera to look at instance k from where it looks now, at a distance that frames it."""
        I = self.instance(k)
        if I is None or self.mode != "fly":
            return
        lo, hi = I.get("bbox", (I["matrix"][3, :3], I["matrix"][3, :3]))
        c = (np.asarray(lo, np.float64) + np.asarray(hi, np.float64)) / 2
        r = max(float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) / 2, 0.5)
        target = QVector3D(float(c[0]), float(c[1]), float(-c[2]))
        self.eye = target - self._dir() * max(3.0, r * 2.8)
        self.update()

    def dock_inspector(self, layout):
        """The transform panel moves out of the 3D view into a sidebar layout (plain theme colours there)."""
        self.inspector.setStyleSheet("QDoubleSpinBox { min-width: 60px; } QPushButton { padding: 2px 8px; }")
        self.ins_sub.setStyleSheet("")
        self.ins_help.setStyleSheet("")
        self.inspector.setMinimumWidth(0)
        self.inspector.setMaximumWidth(16777215)
        self._docked = True
        layout.addWidget(self.inspector)

    def reset_selected(self):
        I = self.instance()
        if I is not None:
            self.undo.append((self.sel, I["matrix"].copy()))
            self.set_matrix(self.sel, I["matrix0"])
            if np.allclose(I["matrix"], I["matrix0"]):
                self.edited.discard(self.sel)
                self.update_export_btn()

    def undo_last(self):
        if self.undo:
            k, M = self.undo.pop()
            self.set_matrix(k, M)
            self.select(k)

    def _flush_edits(self):
        """GL thread: vertex ranges of moved instances to the card; the highlight of the selection."""
        if self._appends and self._vbo is not None:
            for kind, a, b in self._appends:
                arr = self._scene["v"] if kind == "v" else self._scene["i"]
                size = 36 if kind == "v" else 4
                buf = self._vbo if kind == "v" else self._ibo
                buf.bind()
                buf.write(a * size, arr[a:b].tobytes(), (b - a) * size)
            self._appends = []
        if self._upd and self._vbo is not None:
            V = self._scene["v"]
            self._vbo.bind()
            for k in self._upd:
                for part in self.instance(k)["parts"] if self.instance(k) else []:
                    a, n = part["v0"], part["count"]
                    self._vbo.write(a * 36, V[a:a + n].tobytes(), n * 36)
            self._upd.clear()
        if self._hl_dirty:
            self._hl_dirty = False
            if self._hl is not None:
                self._hl[0].destroy()
                self._hl = None
            if self.sel is not None and self._scene is not None:
                tris = self._tris_of(self.sel)
                if len(tris):
                    idx = self._scene["i"].reshape(-1, 3)[tris].reshape(-1).astype(np.uint32)
                    b = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
                    b.create()
                    b.bind()
                    b.allocate(idx.tobytes(), idx.nbytes)
                    self._hl = (b, len(idx))

    def _draw_highlight(self, f, p):
        if self._hl is None:
            return
        self._hl[0].bind()
        f.glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
        f.glDepthFunc(GL_ALWAYS)
        p.setUniformValue(self._loc["u_has_tex"], 0.0)
        p.setUniformValue(self._loc["u_lit"], 0.0)
        p.setUniformValue(self._loc["u_dmode"], 0.0)
        p.setUniformValue(self._loc["u_aref"], 0.0)
        p.setUniformValue(self._loc["u_alpha"], 0.0)
        p.setUniformValue(self._loc["u_has_lm"], 0.0)
        p.setUniformValue(self._loc["u_color"], QVector3D(*HL_COLOR))
        self._de(GL_TRIANGLES, self._hl[1], GL_UNSIGNED_INT, 0)
        f.glDepthFunc(GL_LEQUAL)
        f.glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

    # ---- layers over the level: the AI grid (points) and the collision mesh (wireframe)
    def _toggle_overlay(self, key, on):
        self.show_overlay[key] = bool(on)
        if on and key not in self.overlays:
            self.overlayRequested.emit(key, True)
        self.update()

    def set_overlay(self, key, data):
        """GUI thread. cform: (verts (N, 3), triangles (M, 3)); ai: (positions (N, 3), colours (N, 3) 0..1).
        None drops the layer."""
        old = self.overlays.pop(key, None)
        if old is not None:
            self._pending_drop = getattr(self, "_pending_drop", []) + [old]
        if data is None:
            self.update()
            return
        if key == "cform":
            v, t = data
            n = len(v)
            mesh = {"pos": np.asarray(v, np.float32), "nor": np.tile(np.float32([0, 1, 0]), (n, 1)),
                    "uv": np.zeros((n, 2), np.float32), "idx": np.asarray(t, np.int64).reshape(-1, 3),
                    "texture": "", "shader": "overlay_cform"}
            prep = sc.build([mesh])
            self.overlays[key] = {"kind": "tris", "prep": prep, "vbo": None, "ibo": None}
        else:
            pos, col = data
            pos = np.asarray(pos, np.float32)
            cell = 32.0
            lo = pos.min(0)
            cx = ((pos[:, 0] - lo[0]) // cell).astype(np.int64)
            cz = ((pos[:, 2] - lo[2]) // cell).astype(np.int64)
            nx = int(cx.max()) + 1
            key_ = cz * nx + cx
            order = np.argsort(key_, kind="stable")
            key_ = key_[order]
            V = np.zeros(len(pos), VERTEX)
            V["p"] = pos[order] + np.float32([0, 0.08, 0])
            V["n"][:, 1] = 255
            V["n"][:, 0] = V["n"][:, 2] = 128
            V["l"][:, :3] = np.clip(np.asarray(col, np.float32)[order] * 127.5, 0, 255)
            u, st, cnt = np.unique(key_, return_index=True, return_counts=True)
            P = V["p"]
            boxes = np.hstack([np.minimum.reduceat(P, st, 0), np.maximum.reduceat(P, st, 0)])
            self.overlays[key] = {"kind": "points", "v": V, "starts": st, "counts": cnt, "boxes": boxes, "vbo": None}
        self.update()

    def _drop_overlay(self, key):
        o = self.overlays.pop(key, None)
        if o is not None:
            self._pending_drop = getattr(self, "_pending_drop", []) + [o]

    def _upload_overlays(self):
        for o in getattr(self, "_pending_drop", []):
            for k in ("vbo", "ibo"):
                if o.get(k) is not None:
                    o[k].destroy()
        self._pending_drop = []
        for o in self.overlays.values():
            if o["vbo"] is not None:
                continue
            arrs = [("vbo", o["prep"]["v"] if o["kind"] == "tris" else o["v"], QOpenGLBuffer.Type.VertexBuffer)]
            if o["kind"] == "tris":
                arrs.append(("ibo", o["prep"]["i"], QOpenGLBuffer.Type.IndexBuffer))
            for name, arr, typ in arrs:
                b = QOpenGLBuffer(typ)
                b.create()
                b.bind()
                b.allocate(arr.tobytes(), arr.nbytes)
                o[name] = b
            if o["kind"] == "tris":
                o["prep"]["v"] = o["prep"]["v"][:0]      # on the card now
            else:
                o["v"] = o["v"][:0]

    def _draw_overlays(self, f, p, mvp, cam):
        drawn = False
        for key in ("cform", "ai"):
            o = self.overlays.get(key)
            if not self.show_overlay.get(key) or o is None or o["vbo"] is None:
                continue
            drawn = True
            for name, val in (("u_has_tex", 0.0), ("u_dmode", 0.0), ("u_aref", 0.0), ("u_alpha", 0.0), ("u_has_lm", 0.0),
                              ("u_bright", 1.0)):
                p.setUniformValue(self._loc[name], val)
            self._bind_attribs(o["vbo"])
            m = np.array(mvp.data(), np.float64).reshape(4, 4).T
            planes = sc.frustum_planes(m)
            if o["kind"] == "tris":
                p.setUniformValue(self._loc["u_lit"], 0.0)
                p.setUniformValue(self._loc["u_color"], QVector3D(0.25, 1.0, 0.45))
                o["ibo"].bind()
                prep = o["prep"]
                vis = sc.visible_cells(planes, prep["boxes"]) & ~prep["empty"] if len(prep["boxes"]) > 1 else None
                f.glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
                f.glEnable(GL_POLYGON_OFFSET_LINE)
                f.glPolygonOffset(-1.0, -2.0)
                for b in prep["batches"]:
                    if vis is None:
                        self._de(GL_TRIANGLES, b["count"], GL_UNSIGNED_INT, b["first"] * 4)
                        continue
                    sel = vis[b["cells"]]
                    for st, cn in zip(b["starts"][sel].tolist(), b["counts"][sel].tolist()):
                        self._de(GL_TRIANGLES, cn, GL_UNSIGNED_INT, st * 4)
                f.glDisable(GL_POLYGON_OFFSET_LINE)
                f.glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
            else:
                p.setUniformValue(self._loc["u_lit"], 1.0)
                p.setUniformValue(self._loc["u_color"], QVector3D(1.0, 1.0, 1.0))
                vis = sc.visible_cells(planes, o["boxes"])
                if not cam.ortho:
                    eye = np.array([cam.eye.x(), cam.eye.y(), -cam.eye.z()])
                    vis &= sc.near_cells(eye, o["boxes"], AI_DIST)
                f.glPointSize(3.0 if not cam.ortho else 2.0)
                for st, cn in zip(o["starts"][vis].tolist(), o["counts"][vis].tolist()):
                    f.glDrawArrays(GL_POINTS, st, cn)
        if drawn:
            self._uval = {}
            self._bind_attribs(self._vbo)
            self._ibo.bind()

    # ---- what is drawn over the views with QPainter: frames, names, navigation cubes, the gizmo
    def _paint_overlay(self, rects):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        f = QFont(self.font())
        f.setPointSizeF(max(7.5, f.pointSizeF() * 0.85))
        qp.setFont(f)
        self._cube_hits, self._label_hits, self._gizmo_hits = {}, {}, {}
        multi = len(rects) > 1
        for i, (rx, ry, rw, rh) in enumerate(rects):
            cam = self.cams[i]
            if multi:
                qp.setPen(QPen(QColor(255, 170, 40) if i == self.act else QColor(20, 24, 28), 2 if i == self.act else 1))
                qp.setBrush(Qt.BrushStyle.NoBrush)
                qp.drawRect(QRectF(rx + 0.5, ry + 0.5, rw - 1, rh - 1))
            # the view's name: click switches perspective / orthographic
            name = (tr(cam.face) + " · " if cam.face else "") + (tr("view.ortho") if cam.ortho else tr("view.persp"))
            top = ry + (36 if i in (0, 1) or not multi else 6)
            tr_ = QRectF(rx + 8, top, qp.fontMetrics().horizontalAdvance(name) + 12, qp.fontMetrics().height() + 4)
            qp.setPen(Qt.PenStyle.NoPen)
            qp.setBrush(QColor(20, 24, 28, 150))
            qp.drawRoundedRect(tr_, 3, 3)
            qp.setPen(QColor(232, 236, 240))
            qp.drawText(tr_, Qt.AlignmentFlag.AlignCenter, name)
            self._label_hits[i] = tr_
            self._paint_cube(qp, i, rx + rw - CUBE_PX - 14, top + CUBE_PX + 6)
            self._paint_gizmo(qp, i)
        qp.end()

    def _cam_rot(self, cam):
        """Rows: the camera's right, up and backward axes in X-Ray coordinates."""
        d = self._dir(cam)
        u = self._cam_up(cam)
        fwd = np.array([d.x(), d.y(), d.z()])              # GL space first (lookAt's own axes)
        right = np.cross(fwd, [u.x(), u.y(), u.z()])
        right /= np.linalg.norm(right) or 1
        up = np.cross(right, fwd)
        flip = np.array([1.0, 1.0, -1.0])                  # then to X-Ray: Z flipped
        return right * flip, up * flip, fwd * flip

    def _paint_cube(self, qp, i, cx, cy):
        right, up, fwd = self._cam_rot(self.cams[i])
        faces = []
        for n, (label, _y, _p) in CUBE_FACES.items():
            n = np.array(n, np.float64)
            if np.dot(n, fwd) >= -1e-3:
                continue                            # facing away
            a = np.array([1, 0, 0]) if abs(n[0]) < 0.5 else np.array([0, 1, 0])
            u = np.cross(n, a)
            v = np.cross(n, u)
            corners = [n + u * su + v * sv for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            poly = QPolygonF([QPointF(cx + float(np.dot(c, right)) * CUBE_PX * 0.62, cy - float(np.dot(c, up)) * CUBE_PX * 0.62)
                              for c in corners])
            faces.append((float(np.dot(n, fwd)), poly, label, n))
        faces.sort(key=lambda x: -x[0])              # far first
        # the whole cube's edges, faint, so a face-on view still reads as a cube
        qp.setPen(QPen(QColor(230, 235, 240, 90), 1))
        qp.setBrush(Qt.BrushStyle.NoBrush)
        corner = lambda c: QPointF(cx + float(np.dot(c, right)) * CUBE_PX * 0.62, cy - float(np.dot(c, up)) * CUBE_PX * 0.62)  # noqa: E731
        for a_ in (-1, 1):
            for b_ in (-1, 1):
                for axis in range(3):
                    p0, p1 = np.zeros(3), np.zeros(3)
                    o = [k for k in range(3) if k != axis]
                    p0[o[0]] = p1[o[0]] = a_
                    p0[o[1]] = p1[o[1]] = b_
                    p0[axis], p1[axis] = -1, 1
                    qp.drawLine(corner(p0), corner(p1))
        hits = []
        for depth, poly, label, n in faces:
            shade = int(90 + 120 * min(1.0, -depth))
            qp.setPen(QPen(QColor(30, 34, 40), 1))
            qp.setBrush(QColor(shade, shade + 8, shade + 18, 230))
            qp.drawPolygon(poly)
            if -depth > 0.35:
                qp.setPen(QColor(20, 24, 28))
                qp.drawText(poly.boundingRect(), Qt.AlignmentFlag.AlignCenter, tr(label))
            hits.append((poly, label))
        self._cube_hits[i] = hits[::-1]              # nearest first for clicks

    def _paint_gizmo(self, qp, i):
        I = self.instance()
        if I is None or I.get("hidden"):
            return
        piv = np.asarray(I["matrix"][3, :3], np.float64)
        c = self.project(piv, i)
        if c is None:
            return
        rx, ry, rw, rh = self._rects()[i]
        cam = self.cams[i]
        if cam.ortho:
            wpp = 2 * cam.osize / max(rh, 1)
        else:
            e = np.array([cam.eye.x(), cam.eye.y(), -cam.eye.z()])
            _r, _u, fwd = self._cam_rot(cam)
            depth = max(float(np.dot(piv - e, fwd)), 0.1)
            wpp = 2 * depth * math.tan(math.radians(30)) / max(rh, 1)
        size = GIZMO_PX * wpp
        hits = []
        mode = self.gizmo_mode
        if mode == "scale" and I.get("kind") == "spawn":
            mode = "move"
        AX = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}
        hot = (self._op or {}).get("axis") if self._op and self._op.get("drag") else None
        if mode == "rotate":
            for ax, a in AX.items():
                u = np.cross(a, [0, 1, 0] if ax != "y" else [1, 0, 0])
                u /= np.linalg.norm(u)
                v = np.cross(a, u)
                pts = [self.project(piv + (u * math.cos(t) + v * math.sin(t)) * size * 0.9, i) for t in np.linspace(0, 2 * math.pi, 49)]
                if any(p is None for p in pts):
                    continue
                qp.setPen(QPen(AXIS_COLORS[ax].lighter(140) if hot == ax else AXIS_COLORS[ax], 3 if hot == ax else 2))
                qp.setBrush(Qt.BrushStyle.NoBrush)
                qp.drawPolyline(QPolygonF(pts))
                hits.append(("ring", ax, pts))
        else:
            for ax, a in AX.items():
                e = self.project(piv + a * size, i)
                if e is None:
                    continue
                col = AXIS_COLORS[ax].lighter(140) if hot == ax else AXIS_COLORS[ax]
                qp.setPen(QPen(col, 3 if hot == ax else 2))
                qp.drawLine(c, e)
                qp.setBrush(col)
                if mode == "move":
                    d = e - c
                    ln = math.hypot(d.x(), d.y()) or 1
                    dx, dy = d.x() / ln, d.y() / ln
                    tip = QPolygonF([e + QPointF(dx * 10, dy * 10), e + QPointF(-dy * 5, dx * 5), e + QPointF(dy * 5, -dx * 5)])
                    qp.drawPolygon(tip)
                else:
                    qp.drawRect(QRectF(e.x() - 5, e.y() - 5, 10, 10))
                qp.setPen(col)
                qp.drawText(e + QPointF(8, -6), ax.upper())
                hits.append(("line", ax, [c, e]))
            qp.setPen(QPen(QColor(240, 240, 240), 2))
            qp.setBrush(QColor(240, 240, 240, 60))
            if mode == "move":
                qp.drawRect(QRectF(c.x() - 7, c.y() - 7, 14, 14))
            else:
                qp.drawEllipse(c, 8, 8)
            hits.append(("center", None, [c]))
        self._gizmo_hits[i] = hits

    def _gizmo_at(self, i, pos):
        """-> (axis or None, True) when pos is on the gizmo of view i, else None."""
        best = None
        for kind, ax, pts in self._gizmo_hits.get(i, []):
            if kind == "center":
                d = math.hypot(pos.x() - pts[0].x(), pos.y() - pts[0].y())
                if d <= 10 and (best is None or d < best[0]):
                    best = (d, None)
                continue
            for a, b in zip(pts[:-1], pts[1:]):
                ab = b - a
                L2 = ab.x() ** 2 + ab.y() ** 2
                t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((pos.x() - a.x()) * ab.x() + (pos.y() - a.y()) * ab.y()) / L2))
                q = a + ab * t
                d = math.hypot(pos.x() - q.x(), pos.y() - q.y())
                if d <= 8 and (best is None or d < best[0]):
                    best = (d, ax)
        return None if best is None else (best[1], True)

    def set_source_choice(self, current, other_exists, switch):
        """current: 'compiled' / 'sdk'; the button offers the other form when the game has it."""
        m = QMenu(self)
        for key in ("compiled", "sdk"):
            a = m.addAction(tr("src." + key))
            a.setCheckable(True)
            a.setChecked(key == current)
            a.setEnabled(key == current or other_exists)
            if key != current:
                a.triggered.connect(lambda _c=False: switch())
        if current == "compiled":
            m.addSeparator()
            m.addAction(tr("dc.menu"), self.decompileRequested.emit)
        self.source_btn.setMenu(m)
        self._source_current = current
        self._has_twin = bool(other_exists)
        self.update_export_btn()
        self.source_btn.setText(tr("src." + current) + " ▾")
        self.source_btn.setVisible(self.mode == "fly")
        self.rc_btn.setVisible(self.mode == "fly" and current == "compiled" and bool(self.instances()))

    def update_export_btn(self):
        """The export / save button: shown over a level or SDK scene, active once something was moved."""
        n = len(self.edited)
        sdk_ = self._source_current == "sdk"
        self.export_btn.setText(("💾 " + tr("sdk.save") if sdk_ else "⇪ " + tr("exp.button")) + (f" ({n})" if n else ""))
        self.export_btn.setToolTip(tr("exp.button_tip_sdk") if sdk_ else tr("exp.button_tip"))
        self.export_btn.setEnabled(n > 0)
        self.export_btn.setVisible(self.mode == "fly" and bool(self.instances()))
        self.game_btn.setText("⇪ " + tr("ge.button"))
        self.game_btn.setToolTip(tr("ge.tip"))
        self.game_btn.setVisible(self.mode == "fly" and sdk_ and getattr(self, "_has_twin", False))

    def set_recompute_state(self, pending):
        """pending: key -> True (stale) / False (done); a done step gets a check mark, a stale one is enabled."""
        for key, a in self.rc_actions.items():
            st = pending.get(key)
            a.setText(tr("rc." + key) + (" ✓" if st is False else ""))
            a.setEnabled(key == "all" or st is not False)
        stale = any(v for k, v in pending.items()) or not pending
        self.rc_btn.setText(tr("rc.button") + ("" if stale else " ✓"))

    def set_light(self, k, cs, cb):
        """Vertex light of instance k from its light line (factor * c_scale + c_bias), as the level would draw it."""
        I = self.instance(k)
        if I is None or self._scene is None:
            return
        V = self._scene["v"]
        cs, cb = np.asarray(cs, np.float32), np.asarray(cb, np.float32)
        for part in I["parts"]:
            if "factor" not in part:
                continue
            a, n = part["v0"], part["count"]
            lv = np.clip(part["factor"][:, None] * cs + cb, 0, 1) * 255
            V["l"][a:a + n, :3] = lv[:, :3]
            V["l"][a:a + n, 3] = lv[:, 3]
            V["n"][a:a + n, 3] = lv[:, 4]
        self._upd.add(k)
        self.update()

    def ray(self, x, y, vi=None):
        """Mouse position (widget) -> ray (origin, direction) in X-Ray coordinates, through the view under it."""
        vi = self._view_at(x, y) if vi is None else vi
        rx, ry, rw, rh = self._rects()[vi]
        m = np.array(self._matrices(vi).data(), np.float64).reshape(4, 4).T
        inv = np.linalg.inv(m)
        nx, ny = 2.0 * (x - rx) / max(1, rw) - 1.0, 1.0 - 2.0 * (y - ry) / max(1, rh)
        a = inv @ np.array([nx, ny, -1.0, 1.0])
        b = inv @ np.array([nx, ny, 1.0, 1.0])
        a, b = a[:3] / a[3], b[:3] / b[3]
        return a, b - a

    def pick_at(self, x, y):
        """-> (instance or -1 for the level itself, hit point) or None for nothing."""
        if self._scene is None or not len(self._scene["i"]) or not len(self._scene["v"]):
            return None
        o, d = self.ray(x, y)
        r = sc.pick(self._scene, o, d, max_t=float(np.linalg.norm(d)))
        if r is None:
            return None
        t, _tri, inst = r
        dn = d / np.linalg.norm(d)
        return inst, o + dn * t

    # ---- G / R / T: Blender-style editing with the mouse
    def _start_op(self, mode, axis=None, pos=None, drag=False):
        """G / R / T from the keyboard (follows the mouse until a click), or a drag of a gizmo handle (until the
        button is released)."""
        I = self.instance()
        if I is None or self.mode != "fly" or (mode == "scale" and I.get("kind") == "spawn"):   # spawn: no scale
            return
        self._keys.clear()
        pos = QPointF(pos) if pos is not None else QPointF(self.mapFromGlobal(self.cursor().pos()))
        vi = self._view_at(pos.x(), pos.y())
        self._op = {"mode": mode, "axis": axis, "m0": I["matrix"].copy(), "x0": QPointF(pos), "hit0": None,
                    "drag": drag, "view": vi}
        if not drag:
            self.setMouseTracking(True)
        self._op_update(QPointF(pos))

    def _plane_hit(self, x, y, point, normal, vi=None):
        o, d = self.ray(x, y, vi)
        den = float(np.dot(d, normal))
        if abs(den) < 1e-9:
            return None
        t = float(np.dot(point - o, normal)) / den
        return o + d * t

    def _op_update(self, pos):
        op = self._op
        I = self.instance()
        if op is None or I is None:
            return
        m0 = op["m0"]
        pivot = m0[3, :3]
        axis = op["axis"]
        AX = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}
        vi = op.get("view")
        if op["mode"] == "move":
            o, d = self.ray(pos.x(), pos.y(), vi)
            view = d / np.linalg.norm(d)
            if axis:
                a = AX[axis]
                n = np.cross(a, np.cross(view, a))
                if np.linalg.norm(n) < 1e-6:
                    return
                hit = self._plane_hit(pos.x(), pos.y(), pivot, n / np.linalg.norm(n), vi)
            else:
                hit = self._plane_hit(pos.x(), pos.y(), pivot, view, vi)
            if hit is None:
                return
            if op["hit0"] is None or op.get("hit_axis", "") != axis:
                op["hit0"], op["hit_axis"] = hit, axis      # (re)anchored: a new axis starts from the original place
            delta = hit - op["hit0"]
            if axis:
                delta = AX[axis] * float(np.dot(delta, AX[axis]))
            M = m0.copy()
            M[3, :3] = pivot + delta
        elif op["mode"] == "rotate":
            ang = ((pos.x() - op["x0"].x()) - (pos.y() - op["x0"].y())) * 0.01
            a = AX[axis or "y"]
            c, s_ = math.cos(ang), math.sin(ang)
            x, y, z = a
            K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            Rax = np.eye(3) * c + s_ * K + (1 - c) * np.outer(a, a)     # Rodrigues; row vectors rotate by its transpose
            M = m0.copy()
            M[:3, :3] = m0[:3, :3] @ Rax.T
        else:
            k = math.exp((pos.x() - op["x0"].x()) * 0.005)
            S = np.ones(3)
            if axis:
                S[{"x": 0, "y": 1, "z": 2}[axis]] = k
            else:
                S[:] = k
            M = m0.copy()
            M[:3, :3] = S[:, None] * m0[:3, :3]
        self.set_matrix(self.sel, M, record=False)

    def _end_op(self, apply):
        op, self._op = self._op, None
        self.setMouseTracking(self.views_n > 1)
        if op is None:
            return
        self.update()
        if apply:
            self.undo.append((self.sel, op["m0"]))
            self.edited.add(self.sel)
            self.set_matrix(self.sel, self.instance()["matrix"])
        else:
            self.set_matrix(self.sel, op["m0"], record=False)

    def contextMenuEvent(self, e):
        if self._op is not None or self.mode != "fly" or self._scene is None:
            return
        menu = QMenu(self)
        I = self.instance()
        if I is not None:
            if I.get("placed"):
                menu.addAction(tr("sel.remove_placed"), lambda: self.remove_placed(self.sel))
            menu.addAction(tr("sel.reset"), self.reset_selected)
            menu.addAction(tr("sel.deselect"), lambda: self.select(None))
            menu.addSeparator()
        a = menu.addAction(tr("sel.export", n=len(self.edited)), self.exportRequested.emit)
        a.setEnabled(bool(self.edited))
        menu.exec(e.globalPos())

    # ------------------------------------------------------------------ input
    def mousePressEvent(self, e):
        if self._op is not None and not self._op.get("drag"):
            self._end_op(e.button() == Qt.MouseButton.LeftButton)
            return
        pos = e.position()
        self.setFocus()
        if self.mode == "fly" and e.button() == Qt.MouseButton.LeftButton:
            kind = self._divider_at(pos.x(), pos.y())
            if kind:                                   # a border between views: drag it
                self._split_drag = kind
                return
        if self.mode == "fly":
            vi = self._view_at(pos.x(), pos.y())
            if vi != self.act:
                self.act = vi
                self.update()
            if e.button() == Qt.MouseButton.LeftButton:
                for poly, face in self._cube_hits.get(vi, []):
                    if poly.containsPoint(pos, Qt.FillRule.OddEvenFill):
                        self.view_face(vi, face)
                        return
                lab = self._label_hits.get(vi)
                if lab is not None and lab.contains(pos):
                    self.toggle_ortho(vi)
                    return
                g = self._gizmo_at(vi, pos)
                if g is not None:
                    mode = self.gizmo_mode
                    if mode == "scale" and (self.instance() or {}).get("kind") == "spawn":
                        mode = "move"
                    self._start_op(mode, g[0], pos, drag=True)
                    return
        self._last = pos
        self._press = pos

    def mouseReleaseEvent(self, e):
        if self._split_drag:
            self._split_drag = None
            self._split_cursor(self._divider_at(e.position().x(), e.position().y()))
            return
        if self._op is not None and self._op.get("drag"):
            self._end_op(True)
            return
        press, self._press = self._press, None
        self._last = None
        if press is not None and e.button() == Qt.MouseButton.LeftButton and self.mode == "fly" and \
                (e.position() - press).manhattanLength() < 4:
            hit = self.pick_at(e.position().x(), e.position().y())     # a click, not a drag: select
            self.select(hit[0] if hit and hit[0] >= 0 else None)

    def mouseMoveEvent(self, e):
        if self._split_drag:
            p = e.position()
            if "x" in self._split_drag:
                self.split[0] = max(0.1, min(0.9, p.x() / max(1, self.width())))
            if "y" in self._split_drag:
                self.split[1] = max(0.1, min(0.9, p.y() / max(1, self.height())))
            self.update()
            return
        if self._op is None and self._last is None:
            self._split_cursor(self._divider_at(e.position().x(), e.position().y()))
        if self._op is not None:
            self._op_update(e.position())
            return
        if self._last is None:
            return
        d = e.position() - self._last
        self._last = e.position()
        if self.mode == "orbit":
            if e.buttons() & Qt.MouseButton.LeftButton:
                self.yaw -= d.x() * 0.01
                self.pitch = max(-1.55, min(1.55, self.pitch + d.y() * 0.01))
            else:
                k = self.dist * 0.0015
                right = QVector3D(math.cos(self.yaw), 0, -math.sin(self.yaw))
                self.center += right * (-d.x() * k) + QVector3D(0, 1, 0) * (d.y() * k)
        else:
            cam = self.cams[self.act]
            pan = cam.ortho and not (e.modifiers() & Qt.KeyboardModifier.AltModifier)
            if e.buttons() & Qt.MouseButton.MiddleButton or (pan and e.buttons() & Qt.MouseButton.LeftButton):
                # orthographic views pan with the left button (Alt + drag turns them back to perspective)
                rx, ry, rw, rh = self._rects()[self.act]
                k = (2 * cam.osize / max(rh, 1)) if cam.ortho else self.speed * 0.01
                fwd = self._dir(cam)
                right = QVector3D.crossProduct(fwd, self._cam_up(cam)).normalized()
                up = QVector3D.crossProduct(right, fwd).normalized()
                cam.eye += right * (-d.x() * k) + up * (d.y() * k)
            elif e.buttons() & Qt.MouseButton.LeftButton:
                if cam.ortho:
                    self.toggle_ortho(self.act)
                self.yaw += d.x() * 0.005
                self.pitch = max(-1.55, min(1.55, self.pitch - d.y() * 0.005))
                cam.face = None
        self.update()

    def wheelEvent(self, e):
        up = e.angleDelta().y() > 0
        if self.mode == "orbit":
            self.dist = max(self.radius * 0.05, min(self.radius * 40, self.dist * (0.9 if up else 1.1)))
        else:
            self.act = self._view_at(e.position().x(), e.position().y())
            cam = self.cams[self.act]
            if cam.ortho:
                cam.osize = max(0.5, min(self.radius * 4, cam.osize * (0.87 if up else 1.15)))
            elif e.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.set_speed(self.speed * (1.25 if up else 0.8))     # Ctrl + wheel: flight speed
            else:
                self.eye += self._dir() * (self.speed * (0.6 if up else -0.6))
        self.update()

    def set_speed(self, v):
        """The flight speed (m/s), shown for a moment at the bottom of the view."""
        self.speed = max(0.2, min(1000.0, v))
        self.hint.setText(tr("view.speed", v=f"{self.speed:.3g}"))
        self.hint.show()
        t = getattr(self, "_hint_back", None)
        if t is None:
            t = self._hint_back = QTimer(self)
            t.setSingleShot(True)
            t.timeout.connect(self.hint.hide)
        t.start(1800)

    @staticmethod
    def fly_key(e):
        """The flight keys by their place on the keyboard, not by the letter they type: W A S D Q E C work the same
        with the Russian, Ukrainian or any other layout. Other keys (arrows, Space, Shift, Ctrl) as they are."""
        K = Qt.Key
        if sys.platform == "win32":
            code, table = e.nativeScanCode() & 0xFF, FLY_SCAN_WIN
        elif sys.platform == "darwin":
            code, table = e.nativeVirtualKey(), FLY_VK_MAC
        else:   # X11 and Wayland: evdev code + 8
            code, table = e.nativeScanCode(), FLY_SCAN_XKB
        if code and code in table:
            return table[code]
        return FLY_CYRILLIC.get(e.key(), e.key())   # no scan code (offscreen, remote desktop): the ЙЦУКЕН places

    def keyPressEvent(self, e):
        K = Qt.Key
        k = self.fly_key(e)
        if self._op is not None:   # editing: axes, apply, cancel; flight is paused
            if k in (K.Key_X, K.Key_Y, K.Key_Z):
                ax = {K.Key_X: "x", K.Key_Y: "y", K.Key_Z: "z"}[k]
                self._op["axis"] = None if self._op["axis"] == ax else ax
                self._op_update(QPointF(self.mapFromGlobal(self.cursor().pos())))
            elif k in (K.Key_Return, K.Key_Enter):
                self._end_op(True)
            elif k == K.Key_Escape:
                self._end_op(False)
            return
        if self.sel is not None and not e.isAutoRepeat():
            if k in (K.Key_G, K.Key_R, K.Key_T):
                self._start_op({K.Key_G: "move", K.Key_R: "rotate", K.Key_T: "scale"}[k])
                return
            if k == K.Key_Escape:
                self.select(None)
                return
            if k == K.Key_Delete and (self.instance() or {}).get("placed"):
                self.remove_placed(self.sel)
                return
        if k == K.Key_Z and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.undo_last()
            return
        if k in (K.Key_BracketLeft, K.Key_BracketRight):
            self.set_speed(self.speed * (1.25 if k == K.Key_BracketRight else 0.8))
            return
        if e.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus):
            self.bright = max(0.3, min(4.0, self.bright * (0.87 if e.key() == Qt.Key.Key_Minus else 1.15)))
            self.update()
        if self.mode == "fly" and not e.isAutoRepeat():
            self._keys.add(self.fly_key(e))
            self._t = time.time()
            self._move.start()
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if not e.isAutoRepeat():
            self._keys.discard(self.fly_key(e))
        super().keyReleaseEvent(e)

    def focusOutEvent(self, e):
        self._keys.clear()
        super().focusOutEvent(e)

    def _fly_step(self):
        K = Qt.Key
        if not self._keys:
            self._move.stop()
            return
        now = time.time()
        dt, self._t = min(now - self._t, 0.1), now
        cam = self.cams[self.act]
        fwd = self._dir()
        right = QVector3D.crossProduct(fwd, self._cam_up(cam)).normalized()
        if cam.ortho:            # flat views: W / S go up and down the screen
            fwd = QVector3D.crossProduct(right, fwd).normalized()
        v = QVector3D()
        for keys, vec in (((K.Key_W, K.Key_Up), fwd), ((K.Key_S, K.Key_Down), -fwd), ((K.Key_D, K.Key_Right), right),
                          ((K.Key_A, K.Key_Left), -right), ((K.Key_E, K.Key_Space), QVector3D(0, 1, 0)), ((K.Key_Q, K.Key_C), QVector3D(0, -1, 0))):
            if any(k in self._keys for k in keys):
                v += vec
        if v.lengthSquared() > 0:
            # Shift 4x faster, Ctrl 6x slower (basements, doorways); [ ] and Ctrl + wheel change the speed itself
            mul = 4.0 if K.Key_Shift in self._keys else 1.0
            if K.Key_Control in self._keys:
                mul /= 6.0
            sp = self.speed if not cam.ortho else max(cam.osize, 1.0)
            self.eye += v.normalized() * (sp * mul * dt)
            self.update()
