"""Dark and light themes (the palette of Game Model Viewer)."""
PALETTES = {
    "dark": dict(bg="#1e2227", panel="#262b32", panel2="#2c323a", border="#3a414a", text="#d8dde3", muted="#8a94a0",
                 btn="#3a424c", btn_hover="#46505c", btn_border="#4a535e", accent="#2f6fb5", accent_border="#3d84d0",
                 sel="#e09a35", badge_bg="#5a4a2a", badge_fg="#f0d090", err="#ff8080", ok="#7fd48a",
                 code_comment="#7f8c98", code_string="#e0a060", code_number="#8fc7ff", code_keyword="#6cb2f0", code_tag="#7fd48a"),
    "light": dict(bg="#f3f4f6", panel="#ffffff", panel2="#eef1f5", border="#cfd5dd", text="#1e2227", muted="#667080",
                  btn="#e7eaef", btn_hover="#dbe0e7", btn_border="#c3cad3", accent="#2f6fb5", accent_border="#2a62a0",
                  sel="#b86a00", badge_bg="#f3e3bd", badge_fg="#6b4d0c", err="#c62828", ok="#2e7d32",
                  code_comment="#7a8590", code_string="#a5500a", code_number="#0b62b5", code_keyword="#1d4fa8", code_tag="#2e7d32"),
}

QSS = """
* { font-family: "Segoe UI", system-ui, sans-serif; font-size: 13px; }
QMainWindow, QWidget#page, QDialog { background: %(bg)s; color: %(text)s; }
QWidget { color: %(text)s; }
QLabel#title { font-size: 20px; font-weight: 600; }
QLabel#muted, QLabel[muted="true"] { color: %(muted)s; }
QLabel#h2 { color: %(muted)s; font-size: 11px; font-weight: 600; letter-spacing: 1px; }
QLabel#badge { background: %(badge_bg)s; color: %(badge_fg)s; border-radius: 3px; padding: 0 5px; font-size: 10px; }
QLabel#fileTitle { font-weight: 600; padding: 2px 0; }
QPushButton, QToolButton { background: %(btn)s; border: 1px solid %(btn_border)s; border-radius: 4px; padding: 4px 10px; color: %(text)s; }
QPushButton:hover, QToolButton:hover { background: %(btn_hover)s; }
QPushButton:disabled { color: %(muted)s; }
QPushButton#primary { background: %(accent)s; border-color: %(accent_border)s; color: #ffffff; }
QPushButton#card { background: %(panel)s; border: 1px solid %(border)s; border-radius: 6px; text-align: left; padding: 10px 12px; }
QPushButton#card:hover, QPushButton#card:focus { background: %(panel2)s; border-color: %(accent_border)s; }
QPushButton#card[last="true"] { border-color: %(accent)s; }
QLineEdit, QComboBox, QPlainTextEdit, QTextBrowser, QTextEdit { background: %(bg)s; border: 1px solid %(border)s; border-radius: 3px; padding: 4px 6px; color: %(text)s; selection-background-color: %(accent)s; selection-color: #ffffff; }
QLineEdit:focus, QComboBox:focus { border-color: %(accent_border)s; }
QComboBox QAbstractItemView { background: %(panel)s; color: %(text)s; border: 1px solid %(border)s; selection-background-color: %(accent)s; }
QFrame#panel, QWidget#panel { background: %(panel)s; }
QFrame#topbar { background: %(panel)s; border-bottom: 1px solid %(border)s; }
QTreeWidget, QTreeView { background: %(panel)s; border: none; alternate-background-color: %(panel2)s; color: %(text)s; outline: 0; }
QTreeWidget::item { padding: 2px 0; }
QTreeWidget::item:selected { background: %(accent)s; color: #ffffff; }
QTreeWidget::item:hover:!selected { background: %(panel2)s; }
QHeaderView::section { background: %(panel2)s; color: %(muted)s; border: none; border-bottom: 1px solid %(border)s; padding: 3px 6px; }
QSplitter::handle { background: %(border)s; }
QSplitter::handle:horizontal { width: 1px; }
QScrollBar:vertical { background: %(bg)s; width: 12px; margin: 0; }
QScrollBar:horizontal { background: %(bg)s; height: 12px; margin: 0; }
QScrollBar::handle { background: %(btn_border)s; border-radius: 4px; min-height: 24px; min-width: 24px; margin: 2px; }
QScrollBar::handle:hover { background: %(muted)s; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: none; }
QStatusBar { background: %(panel)s; color: %(muted)s; border-top: 1px solid %(border)s; }
QMenu { background: %(panel)s; border: 1px solid %(border)s; color: %(text)s; }
QMenu::item { padding: 5px 22px; }
QMenu::item:selected { background: %(accent)s; color: #ffffff; }
QProgressBar { background: %(bg)s; border: 1px solid %(border)s; border-radius: 3px; text-align: center; color: %(text)s; }
QProgressBar::chunk { background: %(accent)s; }
QSlider::groove:horizontal { height: 4px; background: %(border)s; border-radius: 2px; }
QSlider::handle:horizontal { width: 12px; margin: -5px 0; border-radius: 6px; background: %(accent_border)s; }
QCheckBox { spacing: 6px; }
QToolTip { background: %(panel2)s; color: %(text)s; border: 1px solid %(border)s; }
QScrollArea { border: none; background: transparent; }
"""

current = "dark"


def palette(name=None):
    return PALETTES.get(name or current, PALETTES["dark"])


def qss(name):
    global current
    current = name if name in PALETTES else "dark"
    return QSS % PALETTES[current]
