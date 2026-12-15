"""OpenGL view for models and levels (OpenGL 2.1, GLSL 1.20): textured batches, orbit and fly cameras.
Textures are taken through a resolver (name -> DDS bytes) and uploaded a few per frame, DXT without decoding."""
import math
import re
import time

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QMatrix4x4, QVector3D
from PyQt6.QtOpenGL import (QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram, QOpenGLTexture, QOpenGLVersionFunctionsFactory,
                            QOpenGLVersionProfile)
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QVBoxLayout

from ..core import dds
from . import theme
from .i18n import tr

GL_TRIANGLES, GL_UNSIGNED_INT, GL_FLOAT = 0x0004, 0x1405, 0x1406
GL_DEPTH_TEST, GL_BLEND, GL_CULL_FACE = 0x0B71, 0x0BE2, 0x0B44
GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT = 0x4000, 0x0100
GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA = 0x0302, 0x0303
GL_FRONT_AND_BACK, GL_LINE, GL_FILL = 0x0408, 0x1B01, 0x1B02

VS = """#version 120
attribute vec3 a_pos; attribute vec3 a_nor; attribute vec2 a_uv;
uniform mat4 u_mvp;
varying vec3 v_nor; varying vec2 v_uv;
void main() { v_nor = a_nor; v_uv = a_uv; gl_Position = u_mvp * vec4(a_pos, 1.0); }
"""
FS = """#version 120
uniform sampler2D u_tex; uniform float u_has_tex; uniform float u_aref; uniform float u_alpha; uniform vec3 u_color;
varying vec3 v_nor; varying vec2 v_uv;
void main() {
  vec4 c = mix(vec4(u_color, 1.0), texture2D(u_tex, v_uv), u_has_tex);
  if (u_aref > 0.0 && c.a < u_aref) discard;
  float l = dot(normalize(v_nor), normalize(vec3(0.35, 0.8, -0.45)));
  float light = 0.62 + 0.38 * l;
  gl_FragColor = vec4(c.rgb * light * (u_has_tex > 0.5 ? 1.25 : 1.0), u_alpha > 0.0 ? c.a * u_alpha : 1.0);
}
"""
AREF_RE = re.compile(r"aref|leaf|flora|tree|fence|setka|grate|grid|wire|details|hair|lod", re.I)
BLEND_RE = re.compile(r"glass|window|water|glow|flare|selflight_t|trans(?!f)|puddle|decal|wallmark", re.I)
HIDE_RE = re.compile(r"(^|[\\/])(prop_fake|fake|sun_|nosun|black$|pfx_)|\$null|\$shadow", re.I)
DXT = {"DXT1": (QOpenGLTexture.TextureFormat.RGBA_DXT1, 8), "DXT3": (QOpenGLTexture.TextureFormat.RGBA_DXT3, 16),
       "DXT5": (QOpenGLTexture.TextureFormat.RGBA_DXT5, 16)}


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
        self._keys = set()
        self._last = None
        self._t = time.time()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(200, 200)
        self._move = QTimer(self)
        self._move.setInterval(16)
        self._move.timeout.connect(self._fly_step)
        self._loader = QTimer(self)
        self._loader.setInterval(0)
        self._loader.timeout.connect(self._load_textures)
        lay = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.cb_wire = QCheckBox(tr("view.wire"))
        self.cb_wire.toggled.connect(self._set_wire)
        self.cb_tex = QCheckBox(tr("view.textures"))
        self.cb_tex.setChecked(True)
        self.cb_tex.toggled.connect(self._set_tex)
        self.hint = QLabel("")
        for w in (self.cb_wire, self.cb_tex, self.hint):
            w.setStyleSheet("color:#e8ecf0; background:rgba(20,24,28,150); padding:2px 6px; border-radius:3px;")
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        bar.addWidget(self.cb_wire)
        bar.addWidget(self.cb_tex)
        bar.addStretch(1)
        bar.addWidget(self.hint)
        lay.addLayout(bar)
        lay.addStretch(1)

    def _set_wire(self, v):
        self.wire = v
        self.update()

    def _set_tex(self, v):
        self.textured = v
        self.update()

    # ------------------------------------------------------------------ scene
    def set_scene(self, meshes, resolver=None, mode="orbit"):
        """meshes: [{pos (N,3), nor (N,3), uv (N,2), idx (M,3), texture, shader}]"""
        self.resolver = resolver
        self.mode = mode
        self._cpu = []
        lo = np.array([np.inf] * 3)
        hi = -lo
        for m in meshes:
            if not len(m["idx"]) or not len(m["pos"]):
                continue
            if HIDE_RE.search(m.get("texture", "")) or HIDE_RE.search(m.get("shader", "")):
                continue
            n = len(m["pos"])
            v = np.empty((n, 8), np.float32)
            v[:, 0:3], v[:, 3:6], v[:, 6:8] = m["pos"], m["nor"], m["uv"]
            idx = np.ascontiguousarray(m["idx"], np.uint32).reshape(-1)
            idx = idx[: len(idx) // 3 * 3]
            tag = m.get("shader", "") + " " + m.get("texture", "")
            kind = 2 if BLEND_RE.search(tag) else 1 if AREF_RE.search(tag) else 0
            self._cpu.append({"v": v, "i": idx, "texture": m.get("texture", "").replace("\\", "/").lower(), "kind": kind})
            lo = np.minimum(lo, m["pos"].min(0))
            hi = np.maximum(hi, m["pos"].max(0))
        if not self._cpu:
            lo, hi = np.zeros(3), np.ones(3)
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
            for i, n in enumerate(("a_pos", "a_nor", "a_uv")):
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

    def _upload(self):
        for b in self._gpu:
            b["vbo"].destroy()
            b["ibo"].destroy()
        self._gpu = []
        names = []
        for c in self._cpu:
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.create()
            vbo.bind()
            data = c["v"].tobytes()
            vbo.allocate(data, len(data))
            ibo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
            ibo.create()
            ibo.bind()
            data = c["i"].tobytes()
            ibo.allocate(data, len(data))
            self._gpu.append({"vbo": vbo, "ibo": ibo, "count": len(c["i"]), "texture": c["texture"], "kind": c["kind"]})
            if c["texture"] and c["texture"] not in self._tex and c["texture"] not in names:
                names.append(c["texture"])
        self._gpu.sort(key=lambda b: b["kind"])
        used = {b["texture"] for b in self._gpu}
        for name in [n for n in self._tex if n not in used]:   # textures of the previous scene
            t = self._tex.pop(name)
            if t:
                t.destroy()
        self._cpu = []
        self._dirty = False
        self._pending = names
        if names and self.resolver:
            self._loader.start()

    def _make_texture(self, data):
        i = dds.info(data)
        w, h, fmt = i["width"], i["height"], i["format"]
        if fmt in DXT and not i["cube"] and w % 4 == 0 and h % 4 == 0:
            qfmt, bs = DXT[fmt]
            sizes, off = [], i["offset"]
            for lv in range(i["mips"]):
                mw, mh = max(1, w >> lv), max(1, h >> lv)
                sz = ((mw + 3) // 4) * ((mh + 3) // 4) * bs
                if off + sz > len(data):
                    break
                sizes.append((off, sz))
                off += sz
            if sizes:
                t = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
                t.setFormat(qfmt)
                t.setSize(w, h)
                t.setMipLevels(len(sizes))
                t.allocateStorage()
                for lv, (o, sz) in enumerate(sizes):
                    t.setCompressedData(lv, sz, data[o:o + sz])
                t.setMinMagFilters(QOpenGLTexture.Filter.LinearMipMapLinear if len(sizes) > 1 else QOpenGLTexture.Filter.Linear,
                                   QOpenGLTexture.Filter.Linear)
                t.setWrapMode(QOpenGLTexture.WrapMode.Repeat)
                t.setMaximumAnisotropy(8.0)
                return t
        w, h, px, _ = dds.decode(data)
        img = QImage(px, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        t = QOpenGLTexture(img, QOpenGLTexture.MipMapGeneration.GenerateMipMaps)
        t.setMinMagFilters(QOpenGLTexture.Filter.LinearMipMapLinear, QOpenGLTexture.Filter.Linear)
        t.setWrapMode(QOpenGLTexture.WrapMode.Repeat)
        return t

    def _load_textures(self):
        if not self._pending or not self.resolver or not self.isValid():
            self._loader.stop()
            return
        self.makeCurrent()
        end = time.time() + 0.012
        while self._pending and time.time() < end:
            name = self._pending.pop(0)
            tex = None
            try:
                data = self.resolver(name)
                if data:
                    tex = self._make_texture(data)
            except Exception:  # noqa: BLE001 - a broken texture leaves the surface untextured
                tex = None
            self._tex[name] = tex
        self.doneCurrent()
        self.update()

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
        if self._dirty:
            self._upload()
        bg = QColor(theme.palette()["bg"])
        f.glClearColor(bg.redF(), bg.greenF(), bg.blueF(), 1.0)
        f.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        if not self._gpu:
            return
        f.glEnable(GL_DEPTH_TEST)
        f.glDisable(GL_CULL_FACE)
        f.glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if self.wire else GL_FILL)
        p = self.prog
        p.bind()
        p.setUniformValue("u_mvp", self._matrices())
        p.setUniformValue("u_tex", 0)
        grey = (0.62, 0.66, 0.72) if not self.wire else (0.35, 0.6, 0.9)
        p.setUniformValue("u_color", QVector3D(*grey))
        blending = False
        for b in self._gpu:
            tex = self._tex.get(b["texture"]) if self.textured and not self.wire else None
            if b["kind"] == 2 and not blending:
                f.glEnable(GL_BLEND)
                f.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                f.glDepthMask(False)
                blending = True
            p.setUniformValue("u_has_tex", 1.0 if tex else 0.0)
            p.setUniformValue("u_aref", 0.5 if (b["kind"] == 1 and tex) else 0.0)
            p.setUniformValue("u_alpha", 1.0 if (b["kind"] == 2 and tex) else (0.35 if b["kind"] == 2 else 0.0))
            if tex:
                tex.bind(0)
            b["vbo"].bind()
            for loc, off, n in ((0, 0, 3), (1, 12, 3), (2, 24, 2)):
                p.enableAttributeArray(loc)
                p.setAttributeBuffer(loc, GL_FLOAT, off, n, 32)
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

    def keyPressEvent(self, e):
        if self.mode == "fly" and not e.isAutoRepeat():
            self._keys.add(e.key())
            self._t = time.time()
            self._move.start()
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if not e.isAutoRepeat():
            self._keys.discard(e.key())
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
