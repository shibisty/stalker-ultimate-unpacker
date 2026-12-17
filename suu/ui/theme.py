"""Dark and light themes (the palette of Game Model Viewer)."""
PALETTES = {
    # the dark colours of X-Ray SDK (sdk-python: the start screen and its panels)
    "dark": dict(bg="#16161a", panel="#1c1c21", panel2="#26262c", border="#33333b", text="#d8d8de", muted="#9a9aa4",
                 btn="#26262c", btn_hover="#303038", btn_border="#3a3a44", accent="#7aa2f7", accent_border="#93b4f9",
                 on_accent="#16161a", sel="#ffb454", badge_bg="#3a3226", badge_fg="#ffb454", err="#ff7a85", ok="#8bd49c",
                 code_comment="#7f8796", code_string="#e0a060", code_number="#8fc7ff", code_keyword="#7aa2f7", code_tag="#8bd49c"),
    "light": dict(bg="#f3f4f6", panel="#ffffff", panel2="#eef1f5", border="#cfd5dd", text="#1e2227", muted="#667080",
                  btn="#e7eaef", btn_hover="#dbe0e7", btn_border="#c3cad3", accent="#2f6fb5", accent_border="#2a62a0",
                  on_accent="#ffffff", sel="#b86a00", badge_bg="#f3e3bd", badge_fg="#6b4d0c", err="#c62828", ok="#2e7d32",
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
QAbstractSpinBox { padding: 2px 4px; }
QAbstractSpinBox:disabled, QLineEdit:disabled { color: %(muted)s; }
QPushButton#primary { background: %(accent)s; border-color: %(accent_border)s; color: %(on_accent)s; }
QPushButton#card { background: %(panel)s; border: 1px solid %(border)s; border-radius: 6px; text-align: left; padding: 10px 12px; }
QPushButton#card:hover, QPushButton#card:focus { background: %(panel2)s; border-color: %(accent_border)s; }
QPushButton#card[last="true"] { border-color: %(accent)s; }
QLineEdit, QComboBox, QPlainTextEdit, QTextBrowser, QTextEdit, QAbstractSpinBox { background: %(bg)s; border: 1px solid %(border)s; border-radius: 3px; padding: 4px 6px; color: %(text)s; selection-background-color: %(accent)s; selection-color: %(on_accent)s; }
QLineEdit:focus, QComboBox:focus, QAbstractSpinBox:focus { border-color: %(accent_border)s; }
QComboBox QAbstractItemView { background: %(panel)s; color: %(text)s; border: 1px solid %(border)s; selection-background-color: %(accent)s; }
QFrame#panel, QWidget#panel { background: %(panel)s; }
QFrame#topbar { background: %(panel)s; border-bottom: 1px solid %(border)s; }
QTreeWidget, QTreeView { background: %(panel)s; border: none; alternate-background-color: %(panel2)s; color: %(text)s; outline: 0; }
QTreeWidget::item { padding: 2px 0; }
QTreeWidget::item:selected { background: %(accent)s; color: %(on_accent)s; }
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
QMenu::item:selected { background: %(accent)s; color: %(on_accent)s; }
QProgressBar { background: %(bg)s; border: 1px solid %(border)s; border-radius: 3px; text-align: center; color: %(text)s; }
QProgressBar::chunk { background: %(accent)s; }
QSlider::groove:horizontal { height: 4px; background: %(border)s; border-radius: 2px; }
QSlider::handle:horizontal { width: 12px; margin: -5px 0; border-radius: 6px; background: %(accent_border)s; }
QCheckBox { spacing: 6px; }
QToolTip { background: %(panel2)s; color: %(text)s; border: 1px solid %(border)s; }
QScrollArea { border: none; background: transparent; }
QMenuBar { background: %(panel)s; color: %(text)s; border-bottom: 1px solid %(border)s; }
QMenuBar::item { padding: 4px 10px; background: transparent; }
QMenuBar::item:selected { background: %(panel2)s; }
QMenu::item:checked { font-weight: 600; }
QMenu::separator { height: 1px; background: %(border)s; margin: 4px 8px; }
QToolBar { background: %(panel)s; border: none; border-bottom: 1px solid %(border)s; spacing: 4px; padding: 3px 6px; }
QToolBar QToolButton { padding: 3px 9px; }
QToolBar::separator { background: %(border)s; width: 1px; margin: 4px 6px; }
QToolButton:disabled { color: %(muted)s; background: %(panel)s; }
QDockWidget { color: %(muted)s; titlebar-close-icon: none; }
QDockWidget::title { background: %(panel2)s; padding: 4px 8px; text-align: left; }
QMainWindow::separator { background: %(border)s; width: 3px; height: 3px; }
QMainWindow::separator:hover { background: %(accent)s; }
QTabBar::tab { background: %(panel2)s; color: %(muted)s; padding: 4px 12px; border: 1px solid %(border)s; border-bottom: none; }
QTabBar::tab:selected { background: %(panel)s; color: %(text)s; border-top: 2px solid %(accent)s; }
QTabBar::tab:hover:!selected { color: %(text)s; }
QListWidget { background: %(panel)s; border: none; color: %(text)s; }
QListWidget::item:selected { background: %(accent)s; color: %(on_accent)s; }
QPlainTextEdit#log { font-family: Consolas, "DejaVu Sans Mono", monospace; font-size: 12px; background: %(panel)s; border: none; }
"""

current = "dark"


def palette(name=None):
    return PALETTES.get(name or current, PALETTES["dark"])


def qss(name):
    global current
    current = name if name in PALETTES else "dark"
    return QSS % PALETTES[current]
