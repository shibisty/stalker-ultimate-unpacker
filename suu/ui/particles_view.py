"""particles.xr: the library as a tree (effects and groups in their folders), the chosen one played in a small 3D
view (core.particles_sim runs it the engine's way) and its settings as text."""
import html
import math
import re
import time

import numpy as np
from PyQt6.QtCore import QPointF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QMatrix4x4, QVector3D
from PyQt6.QtOpenGL import (QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram, QOpenGLTexture,
                            QOpenGLVersionFunctionsFactory, QOpenGLVersionProfile)
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSplitter, QTextBrowser,
                             QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..core import particles as P
from ..core import particles_sim as S
from .i18n import tr

GL_TRIANGLES, GL_LINES, GL_FLOAT = 0x0004, 0x0001, 0x1406
GL_DEPTH_TEST, GL_BLEND = 0x0B71, 0x0BE2
GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT = 0x4000, 0x0100
GL_ZERO, GL_ONE, GL_SRC_COLOR, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA = 0, 1, 0x0300, 0x0302, 0x0303

VS = """#version 120
attribute vec3 a_pos; attribute vec2 a_uv; attribute vec4 a_col;
uniform mat4 u_mvp; varying vec2 v_uv; varying vec4 v_col;
void main() { v_uv = a_uv; v_col = a_col; gl_Position = u_mvp * vec4(a_pos, 1.0); }
"""
FS = """#version 120
uniform sampler2D u_tex; uniform float u_use_tex; uniform float u_premul;
varying vec2 v_uv; varying vec4 v_col;
void main() {
  vec4 t = mix(vec4(1.0), texture2D(u_tex, v_uv), u_use_tex);
  vec4 c = t * v_col;
  if (u_premul > 0.5) c.rgb *= c.a;
  gl_FragColor = c;
}
"""
NAME = Qt.ItemDataRole.UserRole


def blend_of(shader):
    """The shader name of an effect -> (src, dst, premultiply) - what the particle shaders of the game do."""
    s = (shader or "").lower().replace("/", "\\")
    if "distort" in s:
        return None
    if "mul" in s:
        return GL_ZERO, GL_SRC_COLOR, False
    if "blend" in s or "alpha" in s and "add" not in s:
        return GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, False
    return GL_ONE, GL_ONE, True                     # add, xadd, aadd, and the default


class ParticleGL(QOpenGLWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ok, self.f, self.prog, self.vbo = True, None, None, None
        self.tex, self.white = {}, None
        self.resolver = None
        self.run = None               # an Effect or a Group
        self.lib = None
        self.playing, self.loop, self.grid = True, True, True
        self.yaw, self.pitch, self.dist, self.target = 0.6, 0.35, 8.0, np.array([0.0, 1.0, 0.0])
        self._drag, self._last = None, time.monotonic()
        self._dead_since = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)
        self.countChanged = None

    def initializeGL(self):
        try:
            prof = QOpenGLVersionProfile()
            prof.setVersion(2, 1)
            self.f = QOpenGLVersionFunctionsFactory.get(prof, self.context())
            p = QOpenGLShaderProgram(self)
            if not p.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, VS) or \
               not p.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, FS):
                raise RuntimeError(p.log())
            for i, n in enumerate(("a_pos", "a_uv", "a_col")):
                p.bindAttributeLocation(n, i)
            if not p.link():
                raise RuntimeError(p.log())
            self.prog = p
            self.vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            self.vbo.create()
            self.vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            img = QImage(1, 1, QImage.Format.Format_RGBA8888)
            img.fill(QColor(255, 255, 255, 255))
            self.white = QOpenGLTexture(img)
            # a soft round spot for effects whose texture is not in the game data
            r = np.linspace(-1, 1, 64)
            a = np.exp(-(r[None, :] ** 2 + r[:, None] ** 2) * 3.0)
            px = np.dstack([np.full((64, 64, 3), 255, np.uint8), (a * 255).astype(np.uint8)]).copy()
            self._spot_px = px
            self.spot = QOpenGLTexture(QImage(px.data, 64, 64, 256, QImage.Format.Format_RGBA8888).copy())
            self.spot.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)
        except Exception:  # noqa: BLE001
            self.ok = False

    # ---- what plays
    def play(self, lib, item, resolver):
        self.lib, self.resolver = lib, resolver
        if item is None:
            self.run = None
        elif item["kind"] == "group":
            self.run = S.Group(item, lib)
        else:
            self.run = S.Effect(item)
        self._dead_since = None
        self._last = time.monotonic()
        self.update()

    def restart(self):
        if self.run is None:
            return
        if isinstance(self.run, S.Group):
            self.run.reset()
        else:
            self.run = S.Effect(self.run.pe)
        self._dead_since = None

    def _effects(self):
        if self.run is None:
            return []
        if isinstance(self.run, S.Group):
            return self.run.effects()
        return [(self.run, self.run.pe)]

    def _tick(self):
        now = time.monotonic()
        dt, self._last = min(now - self._last, 0.1), now
        if self.run is None or not self.playing or not self.isVisible():
            return
        self.run.advance(dt)
        if not self.run.alive():
            self._dead_since = self._dead_since or now
            if self.loop and now - self._dead_since > 0.6:
                self.restart()
        elif isinstance(self.run, S.Effect) and self.loop and not self.run.emitting and self.run.n == 0:
            self.restart()
        if self.countChanged:
            self.countChanged(sum(fx.n for fx, _ in self._effects()))
        self.update()

    # ---- camera
    def _eye(self):
        cp = math.cos(self.pitch)
        d = np.array([math.sin(self.yaw) * cp, math.sin(self.pitch), math.cos(self.yaw) * cp])
        return self.target + d * self.dist

    def mousePressEvent(self, e):
        self._drag = (e.position(), e.button())

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        p0, btn = self._drag
        d = e.position() - p0
        self._drag = (e.position(), btn)
        if btn == Qt.MouseButton.LeftButton:
            self.yaw -= d.x() * 0.01
            self.pitch = max(-1.5, min(1.5, self.pitch + d.y() * 0.01))
        else:
            eye = self._eye()
            fwd = self.target - eye
            fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, [0, 1, 0])
            right /= max(np.linalg.norm(right), 1e-6)
            up = np.cross(right, fwd)
            k = self.dist * 0.002
            self.target = self.target - right * d.x() * k + up * d.y() * k
        self.update()

    def mouseReleaseEvent(self, e):
        self._drag = None

    def wheelEvent(self, e):
        self.dist = max(0.3, min(500.0, self.dist * (0.87 if e.angleDelta().y() > 0 else 1.15)))
        self.update()

    def frame_all(self):
        pts = [fx.pos[:fx.n] for fx, _ in self._effects() if fx.n]
        if not pts:
            return
        p = np.concatenate(pts)
        lo, hi = np.percentile(p, 5, axis=0), np.percentile(p, 95, axis=0)
        self.target = (lo + hi) / 2
        self.dist = max(2.0, float(np.linalg.norm(hi - lo)) * 1.6)
        self.update()

    # ---- drawing
    def _texture(self, name):
        name = re.sub(r"\.(bmp|tga|dds)$", "", name or "", flags=re.I)   # some effects name the source image
        if name in self.tex:
            return self.tex[name]
        t = None
        data = self.resolver(name) if (self.resolver and name) else None
        if data:
            try:
                from .previews import ImageView
                img, _ = ImageView.decode(data, name + (".dds" if data[:4] == b"DDS " else ".tga"))
                t = QOpenGLTexture(img.convertToFormat(QImage.Format.Format_RGBA8888),
                                   QOpenGLTexture.MipMapGeneration.GenerateMipMaps)
                t.setMinMagFilters(QOpenGLTexture.Filter.LinearMipMapLinear, QOpenGLTexture.Filter.Linear)
                t.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
            except Exception:  # noqa: BLE001
                t = None
        self.tex[name] = t
        return t

    def _draw(self, verts, mode, count):
        self.vbo.bind()
        self.vbo.allocate(verts.tobytes(), verts.nbytes)
        p = self.prog
        for loc, off, n in ((0, 0, 3), (1, 12, 2), (2, 20, 4)):
            p.enableAttributeArray(loc)
            p.setAttributeBuffer(loc, GL_FLOAT, off, n, 36)
        self.f.glDrawArrays(mode, 0, count)

    def paintGL(self):
        if not self.ok or self.prog is None:
            return
        f = self.f
        f.glClearColor(0.13, 0.14, 0.15, 1.0)
        f.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        w, h = max(1, self.width()), max(1, self.height())
        eye = self._eye()
        proj = QMatrix4x4()
        proj.perspective(55.0, w / h, 0.05, 2000.0)
        view = QMatrix4x4()
        view.lookAt(QVector3D(*eye), QVector3D(*self.target), QVector3D(0, 1, 0))
        p = self.prog
        p.bind()
        p.setUniformValue("u_mvp", proj * view)
        p.setUniformValue("u_tex", 0)
        fwd = self.target - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= max(np.linalg.norm(right), 1e-6)
        up = np.cross(right, fwd)
        f.glEnable(GL_DEPTH_TEST)
        if self.grid:
            n, s = 10, 1.0
            lines = []
            for i in range(-n, n + 1):
                c = (0.3, 0.3, 0.3, 1.0) if i else (0.6, 0.25, 0.25, 1.0)
                lines += [(i * s, 0, -n * s, 0, 0, *c), (i * s, 0, n * s, 0, 0, *c)]
                c = (0.3, 0.3, 0.3, 1.0) if i else (0.25, 0.25, 0.6, 1.0)
                lines += [(-n * s, 0, i * s, 0, 0, *c), (n * s, 0, i * s, 0, 0, *c)]
            v = np.array(lines, np.float32)
            self.white.bind(0)
            p.setUniformValue("u_use_tex", 0.0)
            p.setUniformValue("u_premul", 0.0)
            self._draw(v, GL_LINES, len(v))
        f.glEnable(GL_BLEND)
        f.glDepthMask(False)
        for fx, pe in self._effects():
            q = fx.sprites(right, up, fwd)
            if q is None:
                continue
            pos, uv, col = q
            bl = blend_of(pe["shader"])
            if bl is None:                     # distortion: shown faintly
                bl = (GL_SRC_ALPHA, GL_ONE, False)
                col = col * np.float32([1, 1, 1, 0.15])
            src, dst, premul = bl
            n = len(pos) // 4
            t = self._texture(pe["texture"]) if pe["flags"] & S.D_SPRITE else None
            if t is None:                      # no texture: a soft spot over the whole quad
                t = self.spot
                uv = np.tile(np.float32([[0, 1], [0, 0], [1, 1], [1, 0]]), (n, 1))
            quad = np.concatenate([pos, uv, col], 1).reshape(n, 4, 9)
            if dst == GL_ONE_MINUS_SRC_ALPHA:  # back to front
                depth = (pos.reshape(n, 4, 3).mean(1) - eye) @ fwd
                quad = quad[np.argsort(-depth)]
            tri = quad[:, [0, 1, 2, 2, 1, 3]].reshape(-1, 9).astype(np.float32)
            t.bind(0)
            p.setUniformValue("u_use_tex", 1.0)
            p.setUniformValue("u_premul", 1.0 if premul else 0.0)
            f.glBlendFunc(src, dst)
            self._draw(tri, GL_TRIANGLES, len(tri))
        f.glDepthMask(True)
        f.glDisable(GL_BLEND)
        p.release()


class ParticlesView(QWidget):
    """The library browser."""

    def __init__(self):
        super().__init__()
        self.lib, self.resolver = None, None
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Orientation.Horizontal)
        lay.addWidget(split)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("ps.search"))
        self.search.textChanged.connect(self._filter)
        ll.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.currentItemChanged.connect(self._chosen)
        ll.addWidget(self.tree, 1)
        split.addWidget(left)
        right = QSplitter(Qt.Orientation.Vertical)
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        self.b_play = QPushButton(tr("ps.pause"))
        self.b_play.clicked.connect(self._toggle)
        b_restart = QPushButton(tr("ps.restart"))
        b_restart.clicked.connect(lambda: self.gl.restart())
        b_frame = QPushButton(tr("ps.frame"))
        b_frame.clicked.connect(lambda: self.gl.frame_all())
        self.c_loop = QCheckBox(tr("ps.loop"))
        self.c_loop.setChecked(True)
        self.c_loop.toggled.connect(lambda v: setattr(self.gl, "loop", v))
        self.c_grid = QCheckBox(tr("ps.grid"))
        self.c_grid.setChecked(True)
        self.c_grid.toggled.connect(lambda v: (setattr(self.gl, "grid", v), self.gl.update()))
        self.l_count = QLabel("")
        for wdg in (self.b_play, b_restart, b_frame, self.c_loop, self.c_grid):
            bar.addWidget(wdg)
        bar.addStretch(1)
        bar.addWidget(self.l_count)
        tl.addLayout(bar)
        self.gl = ParticleGL()
        self.gl.countChanged = lambda n: self.l_count.setText(tr("ps.count", n=n))
        tl.addWidget(self.gl, 1)
        right.addWidget(top)
        self.info = QTextBrowser()
        self.info.setOpenLinks(False)
        self.info.anchorClicked.connect(lambda u: self.select(u.toString()))
        right.addWidget(self.info)
        right.setSizes([520, 260])
        split.addWidget(right)
        split.setSizes([300, 800])

    def show_library(self, lib, resolver):
        self.lib, self.resolver = lib, resolver
        self.gl.tex.clear()
        self.tree.clear()
        roots = {}

        def folder(path):
            if path in roots:
                return roots[path]
            parent, _, leaf = path.rpartition("\\")
            it = QTreeWidgetItem([leaf])
            folder(parent).addChild(it)
            roots[path] = it
            return it
        top_e = QTreeWidgetItem([tr("ps.effects", n=len(lib["effects"]))])
        top_g = QTreeWidgetItem([tr("ps.groups", n=len(lib["groups"]))])
        self.tree.addTopLevelItem(top_g)
        self.tree.addTopLevelItem(top_e)
        for kind, top, items in (("g", top_g, lib["groups"]), ("e", top_e, lib["effects"])):
            roots.clear()
            roots[""] = top
            for name in sorted(items, key=str.lower):
                parent, _, leaf = name.rpartition("\\")
                it = QTreeWidgetItem([leaf])
                it.setData(0, NAME, (kind, name))
                it.setToolTip(0, name)
                (folder(parent) if parent else top).addChild(it)
        top_g.setExpanded(True)
        self.gl.play(lib, None, resolver)
        self.info.setHtml("")

    def _filter(self, text):
        t = text.strip().lower()

        def walk(it):
            data = it.data(0, NAME)
            if data:
                show = not t or t in data[1].lower()
            else:
                show = False
                for i in range(it.childCount()):
                    show = walk(it.child(i)) or show
                show = show or not t
            it.setHidden(not show)
            if t and show and not data:
                it.setExpanded(True)
            return show
        for i in range(self.tree.topLevelItemCount()):
            walk(self.tree.topLevelItem(i))

    def select(self, name):
        kind = "g" if name in self.lib["groups"] else "e"
        it = self._find(name, kind)
        if it is not None:
            self.tree.setCurrentItem(it)
            self.tree.scrollToItem(it)

    def _find(self, name, kind):
        def walk(it):
            if it.data(0, NAME) == (kind, name):
                return it
            for i in range(it.childCount()):
                r = walk(it.child(i))
                if r is not None:
                    return r
            return None
        for i in range(self.tree.topLevelItemCount()):
            r = walk(self.tree.topLevelItem(i))
            if r is not None:
                return r
        return None

    def _toggle(self):
        self.gl.playing = not self.gl.playing
        self.b_play.setText(tr("ps.pause") if self.gl.playing else tr("ps.play"))

    def _chosen(self, it, _prev=None):
        data = it.data(0, NAME) if it is not None else None
        if not data or self.lib is None:
            return
        kind, name = data
        item = self.lib["groups" if kind == "g" else "effects"][name]
        self.gl.play(self.lib, item, self.resolver)
        self.info.setHtml(describe(item, self.lib))

    def stop(self):
        self.gl.play(self.lib, None, self.resolver)


def _vec(v):
    return "(" + ", ".join(f"{x:.3g}" for x in v) + ")"


def describe(item, lib):
    e = html.escape
    rows = []
    if item["kind"] == "group":
        rows.append(f"<h3>{e(item['name'])}</h3><p>{tr('ps.group')} · {tr('ps.time_limit')}: {item['time_limit']:.2f} s</p>")
        rows.append("<table cellspacing=4><tr><th align=left>" + tr("ps.effect") + "</th><th>time0</th><th>time1</th><th align=left>"
                    + tr("ps.flags") + "</th></tr>")
        for x in item["effects"]:
            known = x["effect"] in lib["effects"]
            nm = f"<a href='{e(x['effect'])}'>{e(x['effect'])}</a>" if known else f"<s>{e(x['effect'])}</s>"
            extra = [f"{k}: <a href='{e(x[k])}'>{e(x[k])}</a>" for k in ("on_play", "on_birth", "on_dead") if x[k]]
            rows.append(f"<tr><td>{nm}{'<br>' + '<br>'.join(extra) if extra else ''}</td><td>{x['time0']:.2f}</td>"
                        f"<td>{x['time1']:.2f}</td><td>{', '.join(P.flag_names(x['flags'], P.PG_EFFECT_FLAGS))}</td></tr>")
        rows.append("</table>")
        return "".join(rows)
    rows.append(f"<h3>{e(item['name'])}</h3>")
    rows.append(f"<p>{tr('ps.effect')} · max {item['max_particles']} · {', '.join(P.flag_names(item['flags'], P.PE_FLAGS))}</p>")
    if item["shader"] or item["texture"]:
        rows.append(f"<p>shader <b>{e(item['shader'])}</b> · texture <b>{e(item['texture'])}</b></p>")
    if item["frame"]:
        fr = item["frame"]
        rows.append(f"<p>frames: {fr['count']} ({fr['dim_x']} {tr('ps.per_row')}), {fr['speed']:.3g}/s, "
                    f"tex {_vec(fr['tex_size'])}</p>")
    if item["time_limit"]:
        rows.append(f"<p>{tr('ps.time_limit')}: {item['time_limit']:.2f} s</p>")
    if item.get("velocity_scale"):
        rows.append(f"<p>velocity scale {_vec(item['velocity_scale'])}</p>")
    if item.get("collision"):
        rows.append(f"<p>collision: friction {item['collision'][0]:.3g}, resilience {item['collision'][1]:.3g}</p>")
    rows.append(f"<p><b>{tr('ps.actions')}</b>" + (f" ({tr('ps.soc_layout')})" if item.get("layout") == "soc" else "") + "</p><ol>")
    for a in item["actions"]:
        parts = []
        for k, v in a.items():
            if k in ("id", "name", "flags"):
                continue
            if isinstance(v, dict) and "type" in v:
                parts.append(f"{k}: {P.describe_domain(v)}")
            elif isinstance(v, tuple):
                parts.append(f"{k} {_vec(v)}")
            elif isinstance(v, float):
                parts.append(f"{k} {v:.4g}")
            else:
                parts.append(f"{k} {v}")
        rows.append(f"<li><b>{a['name']}</b> — {e('; '.join(parts))}</li>")
    rows.append("</ol>")
    if item.get("error"):
        rows.append(f"<p style='color:#c44'>{e(item['error'])}</p>")
    return "".join(rows)
