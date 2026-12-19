"""Preview widgets: text/code, textures, sound, models, hex."""
import math
import os
import tempfile

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl
from PyQt6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QSizePolicy, QSlider, QVBoxLayout,
                             QWidget)

from . import theme
from .i18n import tr

try:
    from PyQt6.Qsci import (QsciLexerCPP, QsciLexerLua, QsciLexerProperties, QsciLexerXML, QsciScintilla)
    HAVE_SCI = True
except Exception:  # noqa: BLE001
    HAVE_SCI = False

TEXT_EXT = {".ltx", ".xml", ".script", ".lua", ".txt", ".log", ".ini", ".cfg", ".ps", ".vs", ".gs", ".hs", ".ds", ".cs_", ".hlsl", ".hlsli", ".ps1", ".yaml", ".yml", ".init", ".puddles", ".pl",
            ".h", ".s", ".seq", ".bat", ".cmd", ".zmd", ".json", ".md", ".csv", ".sh", ".lst", ".vdf", ".url", ".thm_", ".ppe_",
            ".scop", ".sform", ".dlg", ".err", ".fx", ".fxh", ".glsl", ".vert", ".frag", ".cpp", ".hpp", ".c", ".inl", ".py", ".ui",
            ".material", ".options", ".skeleton", ".library", ".effect", ".particle", ".xprj", ".single_sound_options", ".raw_options"}
IMAGE_EXT = {".dds", ".tga", ".bmp", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".webp", ".tif", ".tiff", ".svg", ".ttf", ".otf"}
AUDIO_EXT = {".ogg", ".wav", ".mp3", ".flac", ".wma", ".m4a", ".opus"}
# videos: intro and dream films (.ogm in the games, .mp4 next to them in the Enhanced Edition), played by AudioView
VIDEO_EXT = {".mp4", ".ogm", ".ogv", ".webm", ".avi", ".mkv", ".mov", ".wmv", ".bik", ".m4v"}
MODEL_EXT = {".ogf", ".dm", ".model", ".skinned_model", ".terr", ".mesh"}


def human(n):
    if n is None or n < 0:
        return "?"
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024


def decode_text(data):
    if data[:3] == b"\xef\xbb\xbf":
        return data[3:].decode("utf-8", "replace"), "UTF-8 BOM"
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", "replace"), "UTF-16"
    try:
        return data.decode("utf-8"), "UTF-8"
    except UnicodeDecodeError:
        return data.decode("cp1251", "replace"), "Windows-1251"


def looks_text(head):
    if not head:
        return True
    if b"\0" in head:
        return False
    bad = sum(1 for b in head if b < 9 or 13 < b < 32)
    return bad * 50 < len(head)


def kind_of(name, head):
    ext = os.path.splitext(name)[1].lower()
    if ext in IMAGE_EXT:
        return "image"
    if ext in AUDIO_EXT or ext in VIDEO_EXT:
        return "audio"
    if ext in MODEL_EXT:
        return "model"
    if ext in TEXT_EXT:
        return "text"
    if head[:4] == b"DDS ":
        return "image"
    if head[:4] == b"OggS" or (head[:4] == b"RIFF" and head[8:12] == b"WAVE"):
        return "audio"
    return "text" if looks_text(head) else "hex"


# ------------------------------------------------------------------ text
class TextView(QWidget):
    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self._ext = ""
        if HAVE_SCI:
            self.ed = QsciScintilla()
            self.ed.setReadOnly(True)
            self.ed.setUtf8(True)
            self.ed.setMarginType(0, QsciScintilla.MarginType.NumberMargin)
            self.ed.setFolding(QsciScintilla.FoldStyle.BoxedTreeFoldStyle)
            self.ed.setBraceMatching(QsciScintilla.BraceMatch.SloppyBraceMatch)
            self.ed.setTabWidth(4)
            self.ed.setFrameShape(self.ed.Shape.NoFrame)
        else:
            self.ed = QPlainTextEdit()
            self.ed.setReadOnly(True)
            self.ed.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        lay.addWidget(self.ed)

    def _font(self):
        f = QFont("Consolas")
        f.setStyleHint(QFont.StyleHint.Monospace)
        f.setPointSize(10)
        return f

    def show_text(self, text, name):
        self._ext = os.path.splitext(name)[1].lower()
        if not HAVE_SCI:
            self.ed.setFont(self._font())
            self.ed.setPlainText(text)
            return text.count("\n") + 1
        self.ed.setText(text)
        self.restyle()
        return self.ed.lines()

    def restyle(self):
        if not HAVE_SCI:
            return
        p = theme.palette()
        ext = self._ext
        if ext in (".script", ".lua", ".material", ".options", ".skeleton", ".library", ".effect", ".particle", ".xprj",
                   ".single_sound_options", ".raw_options", ""):
            lexer = QsciLexerLua(self.ed)
        elif ext in (".xml", ".ui", ".dlg"):
            lexer = QsciLexerXML(self.ed)
        elif ext in (".ltx", ".ini", ".cfg", ".vdf", ".url", ".puddles", ".fog_vol"):
            lexer = QsciLexerProperties(self.ed)
        elif ext in (".ps", ".vs", ".gs", ".hs", ".ds", ".hlsl", ".hlsli", ".h", ".s", ".fx", ".fxh", ".glsl", ".cpp", ".hpp", ".c", ".inl"):
            lexer = QsciLexerCPP(self.ed)
        else:
            lexer = None
        font = self._font()
        bg, fg = QColor(p["bg"]), QColor(p["text"])
        self.ed.setFont(font)
        self.ed.setPaper(bg)
        self.ed.setColor(fg)
        if lexer:
            lexer.setDefaultFont(font)
            lexer.setDefaultPaper(bg)
            lexer.setDefaultColor(fg)
            for s in range(128):
                d = lexer.description(s).lower()
                if not d:
                    continue
                lexer.setPaper(bg, s)
                lexer.setFont(font, s)
                col = fg
                if "comment" in d:
                    col = QColor(p["code_comment"])
                elif "string" in d or "value" in d or "character" in d:
                    col = QColor(p["code_string"])
                elif "number" in d:
                    col = QColor(p["code_number"])
                elif "keyword" in d or "section" in d or "function" in d or "attribute" in d:
                    col = QColor(p["code_keyword"])
                elif "tag" in d or "key" in d or "preprocessor" in d:
                    col = QColor(p["code_tag"])
                lexer.setColor(col, s)
        self.ed.setLexer(lexer)
        self.ed.setMarginsBackgroundColor(QColor(p["panel"]))
        self.ed.setMarginsForegroundColor(QColor(p["muted"]))
        self.ed.setMarginsFont(font)
        self.ed.setMarginWidth(0, "000000")
        self.ed.setFoldMarginColors(QColor(p["panel"]), QColor(p["panel"]))
        self.ed.setCaretForegroundColor(fg)
        self.ed.setSelectionBackgroundColor(QColor(p["accent"]))
        self.ed.setSelectionForegroundColor(QColor(p["on_accent"]))
        self.ed.setMatchedBraceBackgroundColor(QColor(p["panel2"]))
        self.ed.setMatchedBraceForegroundColor(QColor(p["sel"]))


class HexView(QPlainTextEdit):
    LIMIT = 64 * 1024

    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        f = QFont("Consolas")
        f.setStyleHint(QFont.StyleHint.Monospace)
        f.setPointSize(10)
        self.setFont(f)

    def show_data(self, data):
        d = data[:self.LIMIT]
        tbl = bytes(c if 32 <= c < 127 else 46 for c in range(256))
        lines = []
        for o in range(0, len(d), 16):
            row = d[o:o + 16]
            hx = row.hex(" ")
            lines.append(f"{o:08X}  {hx[:23]:<23}  {hx[24:]:<23}  {row.translate(tbl).decode('ascii')}")
        if len(data) > self.LIMIT:
            lines.append("")
            lines.append(tr("view.hex_note", n=human(self.LIMIT), t=human(len(data))))
        self.setPlainText("\n".join(lines))


# ------------------------------------------------------------------ image
class ImageCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.pix = None
        self.zoom = 0.0  # 0 = fit
        self.off = QPointF(0, 0)
        self._drag = None
        self.setMinimumSize(100, 100)

    def set_image(self, img):
        self.pix = QPixmap.fromImage(img) if img is not None else None
        self.zoom = 0.0
        self.off = QPointF(0, 0)
        self.update()

    def _scale(self):
        if not self.pix:
            return 1.0
        if self.zoom:
            return self.zoom
        s = min(self.width() / self.pix.width(), self.height() / self.pix.height())
        return min(s, 8.0) if s > 1 else s

    def paintEvent(self, _):
        p = QPainter(self)
        pal = theme.palette()
        p.fillRect(self.rect(), QColor(pal["bg"]))
        if not self.pix:
            return
        s = self._scale()
        w, h = self.pix.width() * s, self.pix.height() * s
        r = QRectF((self.width() - w) / 2 + self.off.x(), (self.height() - h) / 2 + self.off.y(), w, h)
        a, b = (QColor("#3a3f46"), QColor("#2a2e34")) if theme.current == "dark" else (QColor("#ffffff"), QColor("#d9dde3"))
        tile = QPixmap(16, 16)
        tile.fill(a)
        tp = QPainter(tile)
        tp.fillRect(0, 0, 8, 8, b)
        tp.fillRect(8, 8, 8, 8, b)
        tp.end()
        p.fillRect(r, QBrush(tile))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, s < 1)
        p.drawPixmap(r, self.pix, QRectF(self.pix.rect()))

    def wheelEvent(self, e):
        if not self.pix:
            return
        s = self._scale() * (1.25 if e.angleDelta().y() > 0 else 0.8)
        self.zoom = max(0.02, min(32.0, s))
        self.update()

    def mouseDoubleClickEvent(self, _):
        self.zoom = 0.0
        self.off = QPointF(0, 0)
        self.update()

    def mousePressEvent(self, e):
        self._drag = e.position()

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            self.off += e.position() - self._drag
            self._drag = e.position()
            self.update()

    def mouseReleaseEvent(self, _):
        self._drag = None


class ImageView(QWidget):
    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        self.alpha = QCheckBox(tr("view.alpha"))
        self.alpha.setChecked(False)   # X-Ray keeps gloss in the alpha of most textures
        self.alpha.toggled.connect(self._apply)
        fit = QPushButton(tr("view.fit"))
        fit.clicked.connect(lambda: self.canvas.mouseDoubleClickEvent(None))
        bar.addWidget(self.alpha)
        bar.addWidget(fit)
        bar.addStretch(1)
        lay.addLayout(bar)
        self.canvas = ImageCanvas()
        lay.addWidget(self.canvas, 1)
        self._img = None

    @staticmethod
    def decode(data, name):
        """Any thread: file bytes -> (QImage, info dict for the properties panel)."""
        if data[:4] == b"DDS ":
            from ..core import dds
            w, h, px, i = dds.decode(data)
            img = QImage(px, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
            return img, {"format": "DDS " + i["format"], "dims": f"{w} × {h}", "mips": i["mips"], "cube": i["cube"], "cut": i.get("cut", 0)}
        if name.lower().endswith((".ttf", ".otf")):
            return ImageView.font_sample(data, name)
        if name.lower().endswith(".svg") or data.lstrip()[:5] in (b"<svg ", b"<?xml") and b"<svg" in data[:2048]:
            try:
                from PyQt6.QtSvg import QSvgRenderer
                r = QSvgRenderer(data)
                if r.isValid():
                    sz = r.defaultSize()
                    w0, h0 = max(sz.width(), 1), max(sz.height(), 1)
                    k = max(1.0, 512 / max(w0, h0))   # icons are 16-32 px: draw them big, vector stays sharp
                    img = QImage(int(w0 * k), int(h0 * k), QImage.Format.Format_ARGB32_Premultiplied)
                    img.fill(0)
                    pt = QPainter(img)
                    r.render(pt)
                    pt.end()
                    return img, {"format": "SVG", "dims": f"{w0} × {h0}"}
            except ImportError:
                pass
        img = QImage.fromData(data)
        if img.isNull() and name.lower().endswith(".tga"):   # Qt refuses TGA without the 2.0 footer
            from ..core import tga
            w, h, px = tga.decode(data)
            img = QImage(px, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        if img.isNull():
            raise ValueError("unknown image format")
        return img, {"format": os.path.splitext(name)[1][1:].upper(), "dims": f"{img.width()} × {img.height()}"}

    @staticmethod
    def font_sample(data, name):
        """A font file as a sample sheet: family, Latin, Cyrillic, digits at several sizes."""
        from PyQt6.QtGui import QFontDatabase
        fid = QFontDatabase.addApplicationFontFromData(data)
        fams = QFontDatabase.applicationFontFamilies(fid) if fid >= 0 else []
        if not fams:
            raise ValueError("unknown font format")
        try:
            fam = fams[0]
            lines = [(fam, 28), ("The quick brown fox jumps over the lazy dog", 22),
                     ("Съешь же ещё этих мягких французских булок, да выпей чаю", 22),
                     ("Ґанок, їжак, Євген — ІЇЄҐ іїєґ", 22), ("0123456789 !?.,:;()[]{}<>@#$%&*+-=/\\", 22)]
            lines += [(f"{s} — S.T.A.L.K.E.R. Зона отчуждения", s) for s in (12, 16, 36, 56)]
            w, pad = 1400, 24
            h = pad * 2 + sum(int(s * 1.6) for _, s in lines)
            img = QImage(w, h, QImage.Format.Format_ARGB32)
            img.fill(QColor("#ffffff"))
            pt = QPainter(img)
            pt.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            pt.setPen(QColor("#202020"))
            y = pad
            for text, s in lines:
                f = QFont(fam)
                f.setPixelSize(s)
                pt.setFont(f)
                y += int(s * 1.6)
                pt.drawText(pad, y - int(s * 0.45), text)
            pt.end()
        finally:
            QFontDatabase.removeApplicationFont(fid)
        kind = "OpenType" if name.lower().endswith(".otf") or data[:4] == b"OTTO" else "TrueType"
        return img, {"format": f"{kind} · {fam}", "dims": f"{w} × {h}"}

    def show_image(self, img, info):
        self._img = img
        self._apply()
        return info

    def show_data(self, data, name):
        return self.show_image(*self.decode(data, name))

    def _apply(self):
        if self._img is None:
            return
        img = self._img
        if not self.alpha.isChecked() and img.hasAlphaChannel():
            img = img.convertToFormat(QImage.Format.Format_RGBX8888)
        self.canvas.set_image(img)


# ------------------------------------------------------------------ audio
class AudioView(QWidget):
    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self._tmp = None
        self.player = None
        lay = QVBoxLayout(self)
        self.video = None          # a QVideoWidget, shown only while the file has a picture
        self._top = QWidget()
        self._top.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        lay.addWidget(self._top, 1)
        self.title = QLabel("")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title.setObjectName("fileTitle")
        lay.addWidget(self.title)
        row = QHBoxLayout()
        self.btn = QPushButton(tr("audio.play"))
        self.btn.setObjectName("primary")
        self.btn.clicked.connect(self.toggle)
        self.pos = QSlider(Qt.Orientation.Horizontal)
        self.pos.sliderMoved.connect(lambda v: self.player and self.player.setPosition(v))
        self.time = QLabel("0:00 / 0:00")
        row.addWidget(self.btn)
        row.addWidget(self.pos, 1)
        row.addWidget(self.time)
        lay.addLayout(row)
        row2 = QHBoxLayout()
        self.auto = QCheckBox(tr("audio.autoplay"))
        self.auto.setChecked(settings.value("autoplay", True, type=bool))
        self.auto.toggled.connect(lambda v: settings.setValue("autoplay", v))
        row2.addWidget(self.auto)
        row2.addStretch(1)
        row2.addWidget(QLabel(tr("audio.volume")))
        self.vol = QSlider(Qt.Orientation.Horizontal)
        self.vol.setRange(0, 100)
        self.vol.setFixedWidth(140)
        self.vol.setValue(int(settings.value("volume", 70)))
        self.vol.valueChanged.connect(self._volume)
        row2.addWidget(self.vol)
        lay.addLayout(row2)
        self.err = QLabel("")
        self.err.setProperty("muted", True)
        self.err.setWordWrap(True)
        lay.addWidget(self.err)
        self._bottom = QWidget()
        self._bottom.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        lay.addWidget(self._bottom, 2)
        try:
            from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
            self.player = QMediaPlayer(self)
            self.out = QAudioOutput(self)
            self.player.setAudioOutput(self.out)
            self.out.setVolume(self.vol.value() / 100)
            self.player.positionChanged.connect(self._pos)
            self.player.durationChanged.connect(lambda d: self.pos.setRange(0, d))
            self.player.playbackStateChanged.connect(self._state)
            self.player.errorOccurred.connect(lambda _e, s: self.err.setText(s))
        except Exception as e:  # noqa: BLE001
            self.err.setText(str(e))
        if self.player is not None:
            try:
                from PyQt6.QtMultimediaWidgets import QVideoWidget
                self.video = QVideoWidget(self)
                self.video.setMinimumHeight(240)
                self.video.hide()
                lay.insertWidget(1, self.video, 6)
                self.player.setVideoOutput(self.video)
                self.player.hasVideoChanged.connect(self._has_video)
            except Exception:  # noqa: BLE001 - no QtMultimediaWidgets: sound only
                self.video = None

    def _has_video(self, yes):
        """A film takes the page; for sound the controls stay in the middle."""
        if self.video is not None:
            self.video.setVisible(yes)
            self._top.setVisible(not yes)
            self._bottom.setVisible(not yes)

    @staticmethod
    def _fmt(ms):
        s = ms // 1000
        return f"{s // 60}:{s % 60:02d}"

    def _pos(self, p):
        if not self.pos.isSliderDown():
            self.pos.setValue(p)
        self.time.setText(f"{self._fmt(p)} / {self._fmt(self.player.duration())}")

    def _state(self, _s):
        from PyQt6.QtMultimedia import QMediaPlayer
        playing = self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        self.btn.setText(tr("audio.pause") if playing else tr("audio.play"))

    def _volume(self, v):
        self.settings.setValue("volume", v)
        if self.player:
            self.out.setVolume(v / 100)

    def toggle(self):
        if not self.player:
            return
        from PyQt6.QtMultimedia import QMediaPlayer
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def stop(self):
        if self.player:
            self.player.stop()
            self._has_video(False)
            self.player.setSource(QUrl())
        if self._tmp:
            try:
                os.remove(self._tmp)
            except OSError:
                pass
            self._tmp = None

    def show_data(self, data, name):
        self.stop()
        self.err.setText("")
        self.title.setText(name)
        info = {"format": os.path.splitext(name)[1][1:].upper()}
        if not self.player:
            return info
        fd, self._tmp = tempfile.mkstemp(suffix=os.path.splitext(name)[1] or ".ogg", prefix="suu_")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        self.player.setSource(QUrl.fromLocalFile(self._tmp))
        if self.auto.isChecked():
            self.player.play()
        return info


# ------------------------------------------------------------------ model
class ModelView(QWidget):
    """Software preview (no GPU needed): flat-shaded triangles, painter's algorithm."""
    MAX_TRIS = 40000
    MAX_TRIS_MOVING = 6000

    def __init__(self):
        super().__init__()
        self.pos = None
        self.tris = None
        self.yaw, self.pitch, self.dist = 0.6, 0.25, 3.0
        self.pan = np.zeros(2, np.float32)
        self.center = np.zeros(3, np.float32)
        self.radius = 1.0
        self.wire = False
        self._last = None
        self._moving = False
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(180)
        self._settle.timeout.connect(self._settled)
        self.setMinimumSize(200, 200)
        lay = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.cb = QCheckBox(tr("view.wire"))
        self.cb.toggled.connect(self._wire)
        self.cb.setAutoFillBackground(False)
        hint = QLabel(tr("view.model_hint"))
        hint.setProperty("muted", True)
        bar.addWidget(self.cb)
        bar.addStretch(1)
        bar.addWidget(hint)
        lay.addLayout(bar)
        lay.addStretch(1)

    def _wire(self, v):
        self.wire = v
        self.update()

    def _settled(self):
        self._moving = False
        self.update()

    def show_model(self, model):
        ps, ts, base = [], [], 0
        for m in model["meshes"]:
            ps.append(m["pos"])
            ts.append(m["idx"] + base)
            base += len(m["pos"])
        if not ps:
            self.pos = None
            self.update()
            return
        self.pos = np.concatenate(ps).astype(np.float32)
        self.tris = np.concatenate(ts)
        self.tris = self.tris[(self.tris < len(self.pos)).all(1)]
        lo, hi = self.pos.min(0), self.pos.max(0)
        self.center = (lo + hi) / 2
        self.radius = float(np.linalg.norm(hi - lo) / 2) or 1.0
        self.yaw, self.pitch, self.dist = 0.6, 0.25, 2.6
        self.pan[:] = 0
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        pal = theme.palette()
        p.fillRect(self.rect(), QColor(pal["bg"]))
        if self.pos is None or not len(self.tris):
            return
        w, h = self.width(), self.height()
        cy, sy, cp, sp = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        rot = np.array([[cy, 0, -sy], [-sy * sp, cp, -cy * sp], [sy * cp, sp, cy * cp]], np.float32)
        v = (self.pos - self.center) @ rot.T / self.radius
        z = v[:, 2] + self.dist
        f = 0.9 * min(w, h)
        zc = np.maximum(z, 0.05)
        sx = w / 2 + self.pan[0] + v[:, 0] / zc * f
        sy_ = h / 2 + self.pan[1] - v[:, 1] / zc * f
        tris = self.tris
        limit = self.MAX_TRIS_MOVING if self._moving else self.MAX_TRIS
        if len(tris) > limit:
            tris = tris[:: len(tris) // limit + 1]
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        vis = (z[a] > 0.05) & (z[b] > 0.05) & (z[c] > 0.05)
        tris, a, b, c = tris[vis], a[vis], b[vis], c[vis]
        depth = z[a] + z[b] + z[c]
        n = np.cross(v[b] - v[a], v[c] - v[a])
        ln = np.linalg.norm(n, axis=1)
        ln[ln == 0] = 1
        light = np.abs(n @ np.array([0.35, 0.5, -0.8], np.float32)) / ln
        order = np.argsort(-depth)
        shade = (70 + 170 * np.clip(light, 0, 1)).astype(np.int32)
        X = np.stack([sx[a], sx[b], sx[c]], 1)[order]
        Y = np.stack([sy_[a], sy_[b], sy_[c]], 1)[order]
        shade = shade[order]
        p.setRenderHint(QPainter.RenderHint.Antialiasing, not self._moving and len(tris) < 15000)
        base = QColor(pal["accent_border"]) if self.wire else None
        if self.wire:
            p.setPen(QPen(base, 0))
            p.setBrush(Qt.BrushStyle.NoBrush)
        else:
            p.setPen(Qt.PenStyle.NoPen)
        tint = (0.86, 0.9, 1.0) if theme.current == "dark" else (0.8, 0.84, 0.92)
        brushes = [QBrush(QColor(int(s * tint[0]), int(s * tint[1]), int(s * tint[2]))) for s in range(256)]
        for i in range(len(X)):
            poly = QPolygonF([QPointF(X[i, 0], Y[i, 0]), QPointF(X[i, 1], Y[i, 1]), QPointF(X[i, 2], Y[i, 2])])
            if not self.wire:
                p.setBrush(brushes[shade[i]])
            p.drawPolygon(poly)

    def _touch(self):
        self._moving = True
        self._settle.start()
        self.update()

    def mousePressEvent(self, e):
        self._last = e.position()

    def mouseMoveEvent(self, e):
        if self._last is None:
            return
        d = e.position() - self._last
        self._last = e.position()
        if e.buttons() & Qt.MouseButton.LeftButton:
            self.yaw += d.x() * 0.01
            self.pitch = max(-1.55, min(1.55, self.pitch + d.y() * 0.01))
        else:
            self.pan += (d.x(), d.y())
        self._touch()

    def mouseReleaseEvent(self, _):
        self._last = None

    def wheelEvent(self, e):
        self.dist = max(1.05, min(30.0, self.dist * (0.9 if e.angleDelta().y() > 0 else 1.1)))
        self._touch()
