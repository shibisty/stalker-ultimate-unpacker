"""OpenGL view for models and levels (OpenGL 2.1, GLSL 1.20): textured batches, orbit and fly cameras.
Textures are taken through a resolver (name -> DDS bytes) and uploaded a few per frame, DXT without decoding."""
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QMatrix4x4, QVector3D
from PyQt6.QtOpenGL import (QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram, QOpenGLTexture, QOpenGLVersionFunctionsFactory,
                            QOpenGLVersionProfile)
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from ..core import dds, tga
from . import theme
from .i18n import tr

GL_TRIANGLES, GL_UNSIGNED_INT, GL_FLOAT = 0x0004, 0x1405, 0x1406
GL_DEPTH_TEST, GL_BLEND, GL_CULL_FACE = 0x0B71, 0x0BE2, 0x0B44
GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT = 0x4000, 0x0100
GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA = 0x0302, 0x0303
GL_FRONT_AND_BACK, GL_LINE, GL_FILL = 0x0408, 0x1B01, 0x1B02

GL_UNSIGNED_BYTE = 0x1401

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
VERTEX = np.dtype([("p", "<f4", 3), ("n", "u1", 4), ("uv", "<f4", 2), ("uv2", "<f4", 2), ("l", "u1", 4)])   # 36 bytes
SAMPLERS = ("u_tex", "u_lm", "u_det", "u_mask", "u_dt1", "u_dt2", "u_dt3")
AREF_RE = re.compile(r"aref|leaf|flora|tree|fence|setka|grate|grid|wire|details|hair|lod", re.I)
BLEND_RE = re.compile(r"glass|window|water|glow|flare|selflight_t|trans(?!f)|puddle|decal|wallmark", re.I)
HIDE_RE = re.compile(r"(^|[\\/])(prop_fake|fake|sun_|nosun|black$|pfx_)|\$null|\$shadow", re.I)
DXT = {"DXT1": (QOpenGLTexture.TextureFormat.RGBA_DXT1, 8), "DXT3": (QOpenGLTexture.TextureFormat.RGBA_DXT3, 16),
       "DXT5": (QOpenGLTexture.TextureFormat.RGBA_DXT5, 16)}



_K = Qt.Key
# physical keys of the flight controls: W A S D Q E C
FLY_SCAN_WIN = {0x11: _K.Key_W, 0x1E: _K.Key_A, 0x1F: _K.Key_S, 0x20: _K.Key_D, 0x10: _K.Key_Q, 0x12: _K.Key_E, 0x2E: _K.Key_C}
FLY_SCAN_XKB = {25: _K.Key_W, 38: _K.Key_A, 39: _K.Key_S, 40: _K.Key_D, 24: _K.Key_Q, 26: _K.Key_E, 54: _K.Key_C}
FLY_VK_MAC = {13: _K.Key_W, 0: _K.Key_A, 1: _K.Key_S, 2: _K.Key_D, 12: _K.Key_Q, 14: _K.Key_E, 8: _K.Key_C}
# Qt has no key codes for Cyrillic letters: key() is the upper-case letter's code point (ЙЦУКЕН places of QWE.. ; Ukrainian І is on S)
FLY_CYRILLIC = {ord(c): k for c, k in (("Ц", _K.Key_W), ("Ф", _K.Key_A), ("Ы", _K.Key_S), ("І", _K.Key_S), ("В", _K.Key_D),
                                       ("Й", _K.Key_Q), ("У", _K.Key_E), ("С", _K.Key_C))}

class GLView(QOpenGLWidget):
    def __init__(self):
        super().__init__()
        self.ok = True          # False after a failed GL start: the caller falls back to the software view
        self.error = ""
        self.f = None
        self.prog = None
        self._cpu = []          # batches waiting for upload
        self._gpu = []          # uploaded batches
        self._dirty = False
        self._tex = {}          # name -> QOpenGLTexture | None
        self._pending = []
        self.resolver = None
        self.mode = "orbit"
        self.center = QVector3D()
        self.radius = 1.0
        self.yaw, self.pitch, self.dist = 0.6, 0.3, 3.0
        self.eye = QVector3D()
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
        self._pool = ThreadPoolExecutor(max_workers=max(2, min(6, (os.cpu_count() or 4) - 1)))
        self._futures = []
        self._upq, self._names, self._up_total, self._tex_total = [], [], 0, 0
        self._gen = 0
        self._last_paint = 0.0
        self._loader = QTimer(self)
        self._loader.setInterval(30)
        self._loader.timeout.connect(self._load_textures)
        lay = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.cb_wire = QCheckBox(tr("view.wire"))
        self.cb_wire.toggled.connect(self._set_wire)
        self.cb_tex = QCheckBox(tr("view.textures"))
        self.cb_tex.setChecked(True)
        self.cb_tex.toggled.connect(self._set_tex)
        self.cb_light = QCheckBox(tr("view.lighting"))
        self.cb_det = QCheckBox(tr("view.detail"))
        self.cb_grass = QCheckBox(tr("view.grass"))
        for cb, attr in ((self.cb_light, "lighting"), (self.cb_det, "detail"), (self.cb_grass, "grass")):
            cb.setChecked(True)
            cb.toggled.connect(lambda v, a=attr: (setattr(self, a, v), self.update()))
        self.level_boxes = (self.cb_light, self.cb_det, self.cb_grass)
        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        for w in (self.cb_wire, self.cb_tex, self.cb_light, self.cb_det, self.cb_grass, self.hint):
            w.setStyleSheet("color:#e8ecf0; background:rgba(20,24,28,150); padding:2px 6px; border-radius:3px;")
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        bar.addWidget(self.cb_wire)
        bar.addWidget(self.cb_tex)
        for cb in self.level_boxes:
            bar.addWidget(cb)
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

    def _set_wire(self, v):
        self.wire = v
        self.update()

    def _set_tex(self, v):
        self.textured = v
        self.update()

    # ------------------------------------------------------------------ scene
    @staticmethod
    def prepare_scene(meshes):
        """Any thread: meshes -> vertex and index arrays ready for the card, sorted for drawing (opaque, alpha-tested,
        blended). meshes: [{pos (N,3), nor (N,3), uv (N,2), idx (M,3), texture, shader, ...}]"""
        cpu = []
        lo = np.array([np.inf] * 3)
        hi = -lo
        fix = lambda t: (t or "").replace("\\", "/").lower()  # noqa: E731
        for m in meshes:
            if not len(m["idx"]) or not len(m["pos"]):
                continue
            if HIDE_RE.search(m.get("texture", "")) or HIDE_RE.search(m.get("shader", "")):
                continue
            n = len(m["pos"])
            v = np.zeros(n, VERTEX)
            v["p"], v["uv"] = m["pos"], m["uv"]
            v["n"][:, :3] = np.clip(m["nor"] * 127.5 + 127.5, 0, 255)
            v["n"][:, 3] = m["sun"] if "sun" in m else 255
            v["uv2"] = m["uv2"] if m.get("uv2") is not None else m["uv"]
            if "light" in m:
                v["l"] = m["light"]
            else:
                v["l"][:, 3] = 255
            idx = np.ascontiguousarray(m["idx"], np.uint32).reshape(-1)
            idx = idx[: len(idx) // 3 * 3]
            tag = m.get("shader", "") + " " + m.get("texture", "")
            kind = 2 if BLEND_RE.search(tag) else 1 if AREF_RE.search(tag) else 0
            layers = [fix(t) for t in m.get("layers") or []]
            tex = [fix(m.get("texture")), fix(m.get("lmap")), fix(m.get("detail")) or (layers[0] if layers else ""), fix(m.get("mask"))] + \
                  (layers[1:4] if len(layers) == 4 else ["", "", ""])
            if layers:
                tex[2] = layers[0]
            cpu.append({"v": v.tobytes(), "i": idx.tobytes(), "count": len(idx), "tex": tex, "kind": kind, "lit": "light" in m,
                        "grass": bool(m.get("grass")), "lm_sun": 1.0 if m.get("lm_sun", True) else 0.0,
                        "dscale": float(m.get("dscale") or 1.0), "dmode": 2 if (len(layers) == 4 and tex[3]) else 1 if tex[2] else 0})
            lo = np.minimum(lo, m["pos"].min(0))
            hi = np.maximum(hi, m["pos"].max(0))
        cpu.sort(key=lambda c: c["kind"])
        if not cpu:
            lo, hi = np.zeros(3), np.ones(3)
        return {"cpu": cpu, "lo": lo, "hi": hi}

    def set_scene(self, meshes, resolver=None, mode="orbit"):
        self.set_prepared(self.prepare_scene(meshes), resolver, mode)

    def set_prepared(self, prep, resolver=None, mode="orbit"):
        """GUI thread: a scene from prepare_scene. Buffers go to the card over several frames (see _upload)."""
        self.resolver = resolver
        self.mode = mode
        self._cpu = prep["cpu"]
        lo, hi = prep["lo"], prep["hi"]
        c = (lo + hi) / 2
        self.center = QVector3D(float(c[0]), float(c[1]), float(-c[2]))   # GL space: Z is flipped
        self.radius = float(np.linalg.norm(hi - lo) / 2) or 1.0
        if mode == "orbit":
            self.yaw, self.pitch, self.dist = 0.6, 0.25, self.radius * 2.6
        else:
            # overview from outside, looking down at the middle of the level
            self.yaw, self.pitch = 0.6, -0.6
            cp = math.cos(self.pitch)
            self.eye = self.center - QVector3D(math.sin(self.yaw) * cp, math.sin(self.pitch), -math.cos(self.yaw) * cp) * (self.radius * 1.1)
            self.speed = max(self.radius / 12, 3.0)
        self.hint.setText(tr("view.model_hint") if mode == "orbit" else tr("view.fly_hint"))
        for cb in self.level_boxes:
            cb.setVisible(mode == "fly")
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
        for b in self._gpu:
            b["vbo"].destroy()
            b["ibo"].destroy()
        for t in self._tex.values():
            if t:
                t.destroy()
        self._gpu, self._tex = [], {}
        self.doneCurrent()

    def keep_camera(self):
        """Camera state, to restore after the scene is rebuilt (grass added later)."""
        return (self.mode, QVector3D(self.eye), self.yaw, self.pitch, self.dist, QVector3D(self.center), self.speed)

    def restore_camera(self, st):
        self.mode, self.eye, self.yaw, self.pitch, self.dist, self.center, self.speed = st
        self.update()

    def _upload(self):
        """Called from paintGL. A new scene: the old buffers and textures go away; then the batches are sent to the card
        a slice per frame (~25 ms), so a level of millions of triangles does not freeze the window."""
        if self._dirty:
            for b in self._gpu:
                b["vbo"].destroy()
                b["ibo"].destroy()
            for t in self._tex.values():   # textures of the previous scene (lightmap names repeat between levels)
                if t:
                    t.destroy()
            self._gpu, self._tex, self._futures, self._pending = [], {}, [], []
            self._gen += 1
            self._upq, self._names = self._cpu, []
            self._up_total = len(self._upq)
            self._cpu = []
            self._dirty = False
        end = time.time() + 0.025
        while self._upq and time.time() < end:
            c = self._upq.pop(0)
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.create()
            vbo.bind()
            vbo.allocate(c["v"], len(c["v"]))
            ibo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
            ibo.create()
            ibo.bind()
            ibo.allocate(c["i"], len(c["i"]))
            g = dict(c)
            del g["v"], g["i"]
            g.update(vbo=vbo, ibo=ibo)
            self._gpu.append(g)
            for t in c["tex"]:
                if t and t not in self._names:
                    self._names.append(t)
        if self._upq:
            self._busy(tr("load.gpu"), self._up_total - len(self._upq), self._up_total)
            QTimer.singleShot(0, self.update)
        else:
            names, self._names = self._names, []
            if names and self.resolver:
                self._start_loading(names)
            else:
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

    def _matrices(self):
        w, h = max(1, self.width()), max(1, self.height())
        proj, view = QMatrix4x4(), QMatrix4x4()
        if self.mode == "orbit":
            cp = math.cos(self.pitch)
            eye = self.center + QVector3D(math.sin(self.yaw) * cp, math.sin(self.pitch), math.cos(self.yaw) * cp) * self.dist
            proj.perspective(40.0, w / h, max(self.dist * 0.01, self.radius * 0.002), self.dist + self.radius * 20)
            view.lookAt(eye, self.center, QVector3D(0, 1, 0))
        else:
            proj.perspective(60.0, w / h, 0.1, max(self.radius * 6, 3000.0))
            view.lookAt(self.eye, self.eye + self._dir(), QVector3D(0, 1, 0))
        model = QMatrix4x4()
        model.scale(1, 1, -1)   # X-Ray is left-handed
        return proj * view * model

    def _dir(self):
        cp = math.cos(self.pitch)
        return QVector3D(math.sin(self.yaw) * cp, math.sin(self.pitch), -math.cos(self.yaw) * cp)

    def paintGL(self):
        f = self.f
        if not self.ok or f is None:
            return
        if self._dirty or self._upq:
            self._upload()
        bg = QColor(theme.palette()["bg"])
        if self.mode == "fly" and self.lighting and not self.wire and self._gpu:
            bg = QColor(138, 158, 178)   # daylight sky behind a lit level
        f.glClearColor(bg.redF(), bg.greenF(), bg.blueF(), 1.0)
        f.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        if not self._gpu or self._upq:
            return   # the scene is drawn once it is all on the card: slices go faster without redrawing a half scene
        f.glEnable(GL_DEPTH_TEST)
        f.glDisable(GL_CULL_FACE)
        f.glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if self.wire else GL_FILL)
        p = self.prog
        p.bind()
        p.setUniformValue("u_mvp", self._matrices())
        for i, n in enumerate(SAMPLERS):
            p.setUniformValue(n, i)
        grey = (0.62, 0.66, 0.72) if not self.wire else (0.35, 0.6, 0.9)
        p.setUniformValue("u_color", QVector3D(*grey))
        p.setUniformValue("u_bright", float(self.bright))
        blending = False
        plain = not self.textured or self.wire
        for b in self._gpu:
            if b["grass"] and (not self.grass or (b["tex"][0] in self._tex and self._tex[b["tex"][0]] is None)):
                continue   # grass whose texture is missing would be white blobs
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
            p.setUniformValue("u_has_tex", 1.0 if tex else 0.0)
            p.setUniformValue("u_aref", 0.5 if (b["kind"] == 1 and tex) else 0.0)
            p.setUniformValue("u_alpha", 1.0 if (b["kind"] == 2 and tex) else (0.35 if b["kind"] == 2 else 0.0))
            p.setUniformValue("u_lit", 1.0 if (b["lit"] and self.lighting and not self.wire) else 0.0)
            p.setUniformValue("u_dmode", float(dmode))
            p.setUniformValue("u_dscale", b["dscale"])
            lm = self._tex.get(b["tex"][1]) if not self.wire else None   # lightmaps stay on with textures off
            p.setUniformValue("u_has_lm", 1.0 if lm else 0.0)
            p.setUniformValue("u_lm_sun", b["lm_sun"])
            if lm:
                lm.bind(1)
            for unit in (2, 3, 4, 5, 6):
                if tx[unit] and dmode:
                    tx[unit].bind(unit)
            if tex:
                tex.bind(0)
            b["vbo"].bind()
            for loc, typ, off, n in ((0, GL_FLOAT, 0, 3), (1, GL_UNSIGNED_BYTE, 12, 4), (2, GL_FLOAT, 16, 2), (3, GL_FLOAT, 24, 2), (4, GL_UNSIGNED_BYTE, 32, 4)):
                p.enableAttributeArray(loc)
                p.setAttributeBuffer(loc, typ, off, n, 36)
            b["ibo"].bind()
            f.glDrawElements(GL_TRIANGLES, b["count"], GL_UNSIGNED_INT, None)
        if blending:
            f.glDepthMask(True)
            f.glDisable(GL_BLEND)
        f.glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        p.release()

    # ------------------------------------------------------------------ input
    def mousePressEvent(self, e):
        self._last = e.position()
        self.setFocus()

    def mouseReleaseEvent(self, _):
        self._last = None

    def mouseMoveEvent(self, e):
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
            self.yaw += d.x() * 0.005
            self.pitch = max(-1.55, min(1.55, self.pitch - d.y() * 0.005))
        self.update()

    def wheelEvent(self, e):
        up = e.angleDelta().y() > 0
        if self.mode == "orbit":
            self.dist = max(self.radius * 0.05, min(self.radius * 40, self.dist * (0.9 if up else 1.1)))
        else:
            self.eye += self._dir() * (self.speed * (0.6 if up else -0.6))
        self.update()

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
        fwd = self._dir()
        right = QVector3D.crossProduct(fwd, QVector3D(0, 1, 0)).normalized()
        v = QVector3D()
        for keys, vec in (((K.Key_W, K.Key_Up), fwd), ((K.Key_S, K.Key_Down), -fwd), ((K.Key_D, K.Key_Right), right),
                          ((K.Key_A, K.Key_Left), -right), ((K.Key_E, K.Key_Space), QVector3D(0, 1, 0)), ((K.Key_Q, K.Key_C), QVector3D(0, -1, 0))):
            if any(k in self._keys for k in keys):
                v += vec
        if v.lengthSquared() > 0:
            mul = 4.0 if K.Key_Shift in self._keys else 0.25 if K.Key_Control in self._keys else 1.0
            self.eye += v.normalized() * (self.speed * mul * dt)
            self.update()
