"""S.T.A.L.K.E.R. Ultimate Unpacker — resource viewer and unpacker for X-Ray games, builds and mods.
Usage: python main.py [game folder | archive | file]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


CRASH_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crash.log")


def _crash_log():
    """pythonw has no console: a crash of the interpreter (faulthandler) and every unhandled Python error (a slot,
    paintGL) go to crash.log beside main.py. With a hook of its own PyQt6 does not abort on an error in a slot -
    the window stays and the error is in the log."""
    import faulthandler
    import time
    import traceback
    try:
        f = open(CRASH_LOG, "a", encoding="utf-8")
    except OSError:
        return
    f.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} start\n")
    f.flush()
    faulthandler.enable(file=f, all_threads=True)

    def hook(t, v, tb):
        f.write(f"---- {time.strftime('%H:%M:%S')} unhandled\n" + "".join(traceback.format_exception(t, v, tb)))
        f.flush()
        sys.__excepthook__(t, v, tb)
    sys.excepthook = hook
    import threading
    threading.excepthook = lambda a: hook(a.exc_type, a.exc_value, a.exc_traceback)


def main():
    _crash_log()
    from PyQt6.QtWidgets import QApplication
    from suu import APP_NAME
    from suu.ui.mainwindow import MainWindow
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
