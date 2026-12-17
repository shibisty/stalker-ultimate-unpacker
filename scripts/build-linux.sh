#!/usr/bin/env bash
# Builds S.T.A.L.K.E.R. Ultimate Unpacker for Linux:
#   dist/StalkerUltimateUnpacker/                      folder with the executable (no Python needed to run it)
#   dist/StalkerUltimateUnpacker-<version>-linux-<arch>.tar.gz
#   dist/StalkerUltimateUnpacker-<version>-<arch>.AppImage   when appimagetool is in PATH (or APPIMAGETOOL=/path)
# Usage: scripts/build-linux.sh [--no-build]
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
NAME=StalkerUltimateUnpacker
VERSION=$(sed -n 's/^APP_VERSION *= *"\(.*\)"/\1/p' suu/__init__.py)
ARCH=$(uname -m)
PY=${PYTHON:-python3}

if [[ "${1:-}" != "--no-build" ]]; then
  echo "==> Python environment (.venv-build)"
  [[ -x .venv-build/bin/python ]] || "$PY" -m venv .venv-build
  .venv-build/bin/python -m pip install --upgrade pip --quiet
  .venv-build/bin/python -m pip install -r requirements-build.txt --quiet
  echo "==> Native helpers (LZHUF)"
  .venv-build/bin/python scripts/build_native.py
  .venv-build/bin/python scripts/build_rust.py
  echo "==> PyInstaller ($VERSION)"
  rm -rf "dist/$NAME"
  .venv-build/bin/python -m PyInstaller --noconfirm --clean --distpath dist --workpath build/pyinstaller packaging/stalker-unpacker.spec
fi
[[ -x "dist/$NAME/$NAME" ]] || { echo "ERROR: dist/$NAME/$NAME not found" >&2; exit 1; }
cp README.md README.ru.md "dist/$NAME/"

echo "==> tar.gz"
tar -C dist -czf "dist/$NAME-$VERSION-linux-$ARCH.tar.gz" "$NAME"

TOOL=${APPIMAGETOOL:-$(command -v appimagetool || true)}
if [[ -n "$TOOL" ]]; then
  echo "==> AppImage"
  APPDIR=build/AppDir
  rm -rf "$APPDIR"
  mkdir -p "$APPDIR/usr/lib" "$APPDIR/usr/share/applications" "$APPDIR/usr/share/icons/hicolor/256x256/apps"
  cp -a "dist/$NAME" "$APPDIR/usr/lib/$NAME"
  cp packaging/linux/stalker-ultimate-unpacker.desktop "$APPDIR/usr/share/applications/"
  cp packaging/linux/stalker-ultimate-unpacker.desktop "$APPDIR/"
  cp resources/icons/app-256.png "$APPDIR/usr/share/icons/hicolor/256x256/apps/stalker-ultimate-unpacker.png"
  cp resources/icons/app-256.png "$APPDIR/stalker-ultimate-unpacker.png"
  cat > "$APPDIR/AppRun" <<'RUN'
#!/bin/sh
HERE=$(dirname "$(readlink -f "$0")")
exec "$HERE/usr/lib/StalkerUltimateUnpacker/StalkerUltimateUnpacker" "$@"
RUN
  chmod +x "$APPDIR/AppRun"
  ARCH=$ARCH "$TOOL" "$APPDIR" "dist/$NAME-$VERSION-$ARCH.AppImage"
else
  echo "appimagetool not found: AppImage skipped (https://github.com/AppImage/appimagetool)"
fi
echo
echo "Done:"
ls -1 dist | sed 's/^/  dist\//'
