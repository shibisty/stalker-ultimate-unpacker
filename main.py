"""S.T.A.L.K.E.R. Ultimate Unpacker — resource viewer and unpacker for X-Ray games, builds and mods.
Usage: python main.py [game folder | archive | file]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    from PyQt6.QtWidgets import QApplication
    from suu import APP_NAME
    from suu.ui.mainwindow import MainWindow
    from PyQt6.QtGui import QSurfaceFormat
    fmt = QSurfaceFormat.defaultFormat()
    fmt.setDepthBufferSize(24)          # a driver's default may be 16 bits: big levels' faces flicker (z-fighting)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    from PyQt6.QtGui import QIcon
    icon = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "icons", "app.png")
    if os.path.isfile(icon):
        app.setWindowIcon(QIcon(icon))
    win = MainWindow()
    win.show()
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        win.open_path(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
