# PyInstaller spec, shared by Windows, Linux and macOS:  pyinstaller packaging/stalker-unpacker.spec
# Output: dist/StalkerUltimateUnpacker/ (folder with the executable), on macOS also dist/S.T.A.L.K.E.R. Ultimate Unpacker.app
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
VERSION = re.search(r'APP_VERSION\s*=\s*"([^"]+)"', open(os.path.join(ROOT, "suu", "__init__.py"), encoding="utf-8").read()).group(1)
NAME = "StalkerUltimateUnpacker"
ICON = {"win32": "packaging/windows/app.ico", "darwin": "packaging/macos/app.icns"}.get(sys.platform)


def suu_modules():
    """every module of the program, the game plugins too. The plugins are loaded by name from their folder, so
    PyInstaller does not see them from main.py - nor what only they import (suu.core.transfer.textures: "No module
    named ..." in the built program while the sources ran fine). Named here, they and their imports are analysed"""
    out = []
    for d, dirs, files in os.walk(os.path.join(ROOT, "suu")):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        if "__init__.py" not in files:
            dirs[:] = []
            continue
        pkg = os.path.relpath(d, ROOT).replace(os.sep, ".")
        out.append(pkg)
        out += [pkg + "." + f[:-3] for f in files if f.endswith(".py") and f != "__init__.py"]
    return sorted(out)


a = Analysis(
    [os.path.join(ROOT, "main.py")],
    pathex=[ROOT],
    binaries=[(os.path.join(ROOT, "suu", "core", "native", f), "suu/core/native")
              for f in os.listdir(os.path.join(ROOT, "suu", "core", "native")) if f.endswith((".dll", ".so", ".dylib", ".pyd", ".ptx"))],
    datas=[(os.path.join(ROOT, "suu", "locales"), "suu/locales"),
           (os.path.join(ROOT, "resources", "icons", "app.png"), "resources/icons"),
           # game plugins as files: the plugin registry lists suu/plugins/ and imports from there; their data
           # (the S.T.A.L.K.E.R. 2 class schema...) comes along
           (os.path.join(ROOT, "suu", "plugins"), "suu/plugins")] +
          [(os.path.join(ROOT, "docs", f), "docs") for f in os.listdir(os.path.join(ROOT, "docs")) if f.endswith(".md")] +
          [(os.path.join(ROOT, f), ".") for f in ("README.md", "README.ru.md")],
    hiddenimports=suu_modules() + ["PyQt6.Qsci", "PyQt6.QtOpenGL", "PyQt6.QtOpenGLWidgets", "PyQt6.QtMultimedia", "lzallright", "py7zr", "rarfile", "lz4.block", "zstandard"],
    excludes=["tkinter", "matplotlib", "scipy", "pandas", "PIL", "IPython", "pytest",
              "PyQt6.QtWebEngineCore", "PyQt6.QtWebEngineWidgets", "PyQt6.QtQml", "PyQt6.QtQuick", "PyQt6.QtQuick3D",
              "PyQt6.QtBluetooth", "PyQt6.QtNfc", "PyQt6.QtSensors", "PyQt6.QtSerialPort", "PyQt6.QtPositioning",
              "PyQt6.QtPdf", "PyQt6.QtDesigner", "PyQt6.QtHelp", "PyQt6.QtSql", "PyQt6.QtTest", "PyQt6.QtCharts"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name=NAME,
    console=False,
    icon=os.path.join(ROOT, ICON) if ICON else None,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name=NAME, upx=False)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="S.T.A.L.K.E.R. Ultimate Unpacker.app",
        icon=os.path.join(ROOT, ICON),
        bundle_identifier="com.shibisty.stalkerultimateunpacker",
        version=VERSION,
        info_plist={
            "CFBundleDisplayName": "S.T.A.L.K.E.R. Ultimate Unpacker",
            "CFBundleShortVersionString": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
            "LSApplicationCategoryType": "public.app-category.developer-tools",
        },
    )
