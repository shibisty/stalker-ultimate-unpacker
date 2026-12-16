"""A label that always takes exactly N lines: longer text wraps and its last visible line ends with an ellipsis,
shorter text leaves the rest empty - start-page cards keep one height whatever their titles say."""
from PyQt6.QtCore import QEvent, QPointF, QSize, Qt
from PyQt6.QtGui import QFontMetricsF, QPainter, QTextLayout, QTextOption
from PyQt6.QtWidgets import QLabel, QSizePolicy

ELLIPSIS = "…"


class ClampLabel(QLabel):
    """Plain text in `lines` lines. Text with explicit line breaks keeps one line per row (a path in a row is cut in
    the middle, so the drive and the folder name both stay); other text wraps at words, or anywhere inside a word
    too long for a line. The stylesheet colour (muted) and the font (bold) apply as for any QLabel."""

    def __init__(self, text, lines=2, bold=False, rows=False, parent=None):
        super().__init__(parent)
        self._text = text
        self._rows = rows       # one row per line of the text, never wrapped (paths)
        self._lines = lines
        self.cut = False
        if bold:
            f = self.font()
            f.setBold(True)
            self.setFont(f)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._fix_height()

    def setText(self, text):  # noqa: N802 - Qt name
        self._text = text
        self.update()

    def text(self):
        return self._text

    def event(self, e):
        # the stylesheet font arrives with polishing, after __init__: the height follows it
        if e.type() in (QEvent.Type.Polish, QEvent.Type.FontChange, QEvent.Type.StyleChange):
            r = super().event(e)
            self._fix_height()
            return r
        return super().event(e)

    def _fix_height(self):
        h = int(QFontMetricsF(self.font()).lineSpacing() * self._lines + 1)
        if self.height() != h or self.minimumHeight() != h:
            self.setFixedHeight(h)

    def sizeHint(self):
        return QSize(120, self.height())

    def minimumSizeHint(self):
        return QSize(40, self.height())

    def rows(self, width):
        """The rows drawn at `width`, and whether something had to be cut."""
        fm = QFontMetricsF(self.font())
        n = self._lines
        if self._rows or "\n" in self._text:
            out, cut = [], False
            parts = self._text.split("\n")
            for i, p in enumerate(parts[:n]):
                mode = Qt.TextElideMode.ElideMiddle if ("\\" in p or "/" in p) else Qt.TextElideMode.ElideRight
                e = fm.elidedText(p, mode, width)
                cut |= e != p
                out.append(e)
            return out, cut or len(parts) > n
        lay = QTextLayout(self._text, self.font())
        opt = QTextOption()
        opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        lay.setTextOption(opt)
        lay.beginLayout()
        spans = []
        while True:
            line = lay.createLine()
            if not line.isValid():
                break
            line.setLineWidth(width)
            spans.append((line.textStart(), line.textLength()))
        lay.endLayout()
        if len(spans) <= n:
            return [self._text[a:a + k].rstrip() for a, k in spans], False
        out = [self._text[a:a + k].rstrip() for a, k in spans[:n - 1]]
        rest = self._text[spans[n - 1][0]:].replace("\n", " ")
        out.append(fm.elidedText(rest, Qt.TextElideMode.ElideRight, width))
        return out, True

    def paintEvent(self, e):
        p = QPainter(self)
        p.setFont(self.font())
        p.setPen(self.palette().color(self.foregroundRole()))
        fm = QFontMetricsF(self.font())
        rows, self.cut = self.rows(self.width())
        y = fm.ascent()
        for r in rows:
            p.drawText(QPointF(0, y), r)
            y += fm.lineSpacing()
        p.end()


class CardButton:
    """Mixin for a button that holds a layout: its size is the layout's (QPushButton's own hint ignores it)."""

    def sizeHint(self):  # noqa: N802
        lay = self.layout()
        return lay.sizeHint() if lay else super().sizeHint()

    def minimumSizeHint(self):  # noqa: N802
        lay = self.layout()
        return lay.minimumSize() if lay else super().minimumSizeHint()
