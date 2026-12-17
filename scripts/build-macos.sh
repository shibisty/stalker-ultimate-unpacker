#!/usr/bin/env bash
# Builds S.T.A.L.K.E.R. Ultimate Unpacker for macOS:
#   dist/S.T.A.L.K.E.R. Ultimate Unpacker.app
#   dist/StalkerUltimateUnpacker-<version>-macos-<arch>.dmg
# The app is signed ad hoc by default. For distribution set SIGN_IDENTITY="Developer ID Application: Name (TEAMID)";
# to notarize also set NOTARY_PROFILE (a keychain profile made with `xcrun notarytool store-credentials`).
# Usage: scripts/build-macos.sh [--no-build]
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=StalkerUltimateUnpacker
APP="dist/S.T.A.L.K.E.R. Ultimate Unpacker.app"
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
  rm -rf "$APP" "dist/$NAME"
  .venv-build/bin/python -m PyInstaller --noconfirm --clean --distpath dist --workpath build/pyinstaller packaging/stalker-unpacker.spec
fi
[[ -d "$APP" ]] || { echo "ERROR: $APP not found" >&2; exit 1; }

echo "==> Signing (${SIGN_IDENTITY:-ad hoc})"
if [[ -n "${SIGN_IDENTITY:-}" ]]; then
  codesign --force --deep --options runtime --timestamp --sign "$SIGN_IDENTITY" "$APP"
else
  codesign --force --deep --sign - "$APP"
fi

echo "==> dmg"
DMG="dist/$NAME-$VERSION-macos-$ARCH.dmg"
STAGE=build/dmg
rm -rf "$STAGE" "$DMG"
mkdir -p "$STAGE"
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
hdiutil create -volname "S.T.A.L.K.E.R. Ultimate Unpacker" -srcfolder "$STAGE" -ov -format UDZO "$DMG"

if [[ -n "${SIGN_IDENTITY:-}" && -n "${NOTARY_PROFILE:-}" ]]; then
  echo "==> Notarization"
  codesign --force --sign "$SIGN_IDENTITY" "$DMG"
  xcrun notarytool submit "$DMG" --keychain-profile "$NOTARY_PROFILE" --wait
  xcrun stapler staple "$DMG"
fi
echo
echo "Done: $DMG"
