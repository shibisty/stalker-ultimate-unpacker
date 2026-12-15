# S.T.A.L.K.E.R. Ultimate Unpacker

**English** · [Русский](README.ru.md)

A resource viewer and unpacker for games on the X-Ray engine: one tool for everything, from the 2002 builds to
Shadow of Chernobyl, Clear Sky, Call of Pripyat and mods. Point it at a game folder (or drop the folder onto the
window) and browse models, textures, scripts, configs and sound straight from the archives, with no unpacking
first. Whatever you need is unpacked with a button or by dragging it from the tree into your file manager.

Written in Python and PyQt6. The interface follows [Game Model Viewer](https://github.com/shibisty/gmv): dark and
light themes, several languages. The formats are ported from the `@gmvjs/xray-v1` reader (TypeScript).

![Start page](docs/screenshots/start.png)

## Features

- **A game folder as one tree.** All archives are mounted in the engine's order: patches over the base archives,
  loose files from `gamedata` over the archives. The properties of a file show which archive it comes from and
  which file it overrides.
- **X-Ray archives:** `.db*` / `.xdb*` of the games and mods (including the encrypted file table of Shadow of
  Chernobyl), `.db` of the 2006–2007 builds, `.xp*` of the 2003–2005 builds, `.xrp` of the 2002–2003 builds.
- **General archives:** `.zip`, `.7z`, `.rar`. Any archive opens in the tree like a folder, nested ones too:
  a build in a `.7z` → `gamedata.xrp` → files.
- **Preview:**
  - scripts, LTX, XML, shaders with syntax highlighting (QScintilla), Windows-1251 and UTF-8;
  - DDS textures (DXT1/3/5, ATI1/ATI2, uncompressed), TGA, BMP, PNG, JPG;
  - OGG and WAV sound;
  - OGF v4 models with textures (OpenGL; rotate, zoom, wireframe; list of textures, bones, animation references);
  - levels (`level` + `level.geom`) with textures: free flight through the level (W A S D + mouse), wireframe;
  - everything else as hex.
- **Unpacking:** "Unpack selected", "Unpack all", the context menu, dragging files and folders from the tree into
  the file manager. A selected archive is unpacked into a folder with its name.
- **Drop onto the window:** a game folder, an archive or a single file opens at once; the game is detected
  automatically.
- **Search** across all files of the game (words separated by spaces).
- **Themes and languages:** dark and light; English, Russian, Ukrainian. A new language is a new file in
  `suu/locales`.

| Model | Texture |
|---|---|
| ![OGF model](docs/screenshots/model.png) | ![DDS texture](docs/screenshots/texture.png) |

| Script | Light theme |
|---|---|
| ![Script](docs/screenshots/script.png) | ![Light theme](docs/screenshots/light-theme.png) |

A level (`levels/mp_pool/level`, Call of Pripyat):

![Level](docs/screenshots/level.png)

Search in the archive of build 1230 (`gamedata.xrp`):

![Search in a build archive](docs/screenshots/build-search.png)

The screenshots were taken automatically in Qt on headless Linux with software OpenGL (Mesa), with the Russian
interface; on Windows the fonts and icons are the system ones.

## Installation and running

Python 3.10 or newer is required.

    run.bat

On the first run `run.bat` creates a `venv` and installs the dependencies. By hand:

    pip install -r requirements.txt
    python main.py [game folder | archive | file]

| Package | What for | Without it |
|---|---|---|
| `PyQt6` | interface | does not start |
| `numpy` | textures and models | does not start |
| `PyQt6-QScintilla` | syntax highlighting | plain text without highlighting |
| `lzallright` | fast LZO | LZO in pure Python — slow |
| `py7zr`, `rarfile` | `.7z`, `.rar` | an installed 7-Zip (`7z.exe`) is needed |

When 7-Zip is installed, `.7z` and `.rar` are opened through it, which is faster on large archives.

## Building

The built program does not need Python. The build uses PyInstaller with one shared file,
`packaging/stalker-unpacker.spec`; the scripts create the `.venv-build` environment and install
`requirements-build.txt` themselves.

| Platform | Command | Result |
|---|---|---|
| Windows | `.\scripts\build-windows.ps1` | `dist\StalkerUltimateUnpacker\` and `dist\StalkerUltimateUnpacker-<version>-win64.zip` |
| Microsoft Store | `.\scripts\build-store.ps1` | `dist-store\*.msix` and `*.msixupload` for Partner Center |
| Linux | `scripts/build-linux.sh` | `dist/*.tar.gz`; `*.AppImage` when `appimagetool` is in PATH |
| macOS | `scripts/build-macos.sh` | `dist/*.app` and `dist/*.dmg` |

- **Microsoft Store.** Needs the Windows SDK (makeappx, makepri, signtool). Before uploading, fill
  `identityName`, `publisher` and `publisherDisplayName` in `packaging/msix/store.config.json` from Partner Center.
  To test on your own PC: `.\scripts\build-store.ps1 -Sign -Install` (a test certificate is created automatically;
  run as administrator the first time); `-Wack` runs the App Certification Kit.
- **macOS.** Signed ad hoc by default. For distribution set `SIGN_IDENTITY="Developer ID Application: …"`, and
  for notarization also `NOTARY_PROFILE` (a profile made with `xcrun notarytool store-credentials`).
- **GitHub Actions.** The templates are in `packaging/github/`; copy both to `.github/workflows/`:
  - `build.yml` builds Windows, Linux and macOS on every push and pull request and attaches the packages to the run;
  - `release.yml` publishes a release from a tag (see below).

### Releasing

1. Set the version in `suu/__init__.py` (`APP_VERSION`) and in `packaging/msix/store.config.json`.
2. Commit and push a tag: `git tag v0.1.0 && git push origin v0.1.0`.

`release.yml` checks the tag against `APP_VERSION`, builds the three platforms and publishes a GitHub Release: a zip
for Windows, a `tar.gz` and an AppImage for Linux, a `dmg` for macOS (Apple Silicon), `SHA256SUMS.txt` and release
notes generated from the commits. A tag with a suffix (`v0.2.0-beta1`) is published as a pre-release. A manual run
("Run workflow" with an existing tag) creates a draft. The Microsoft Store package is not part of the release: it is
built locally.

Only the Linux build has been run (PyInstaller; the built program starts and opens a game folder). The scripts for
Windows, the Store and macOS and both GitHub Actions templates are written but have not been run.

## What has been tested

Testing was done on real game files. Read sample: about every 40th file of each archive, up to 3 MB.

| What | Result |
|---|---|
| Shadow of Chernobyl 1.0 (RU) | 11 archives, 27,127 files; tables decrypted with the RU key; a sample of 434 files read, CRCs match |
| Shadow of Chernobyl, Steam | 4 `gamedata.db*` archives + `mods/*.xdb0`, 3,103 files; a sample of 118 files read |
| Clear Sky, Steam | 34 archives (resources, levels, patches, localization, mp), 45,905 files; a sample of 1,139 files read |
| Call of Pripyat | unpacked `gamedata` only: a model, a texture, a script, LTX, OGG |
| Build 2939 (2007) | `gamedata.db1`, the open table of the builds: 15 files |
| Build 1230 (2002) | `gamedata.xrp`: 1,798 files, LZHUF |
| OGF v4 models | SoC: 396 of 396 (every 4th); CS: 740 of 740 (every 4th) |
| DDS textures | SoC: 210 of 210; CS: 136 of 136 (every 25th) |
| Levels (`level` + `level.geom`, XRLC 14) | all 82 parsed: SoC 30, CS 30, CoP 22; no visuals skipped; textures found for every material but one (CS, `stancia_2`) |
| Unpacking a folder | `gamedata/scripts`: SoC — 439 files, CS — 367 files, no errors |
| `.zip` and `.7z` | an archive with a nested `.db`: listing, reading the nested archive, unpacking |
| Interface | start page, tree, every kind of preview, themes, search — in Qt on headless Linux (Xvfb) |
| OpenGL | a model and the `mp_pool` level with textures — software OpenGL (Mesa llvmpipe) |

### Not tested

- Running on Windows, OpenGL on a real graphics card, speed on big levels (3–4.5 million triangles).
- Sound: playback on a machine with an audio device.
- Dropping onto the window and dragging from the tree into the file manager (cannot be checked headless).
- Call of Pripyat archives (only the unpacked game was available).
- `.rar`, and working through `7z.exe`.
- `.xp*` of the 2003–2005 builds (the parser is written, no sample was checked).
- Lost Alpha, OLR, OGSR, IX-Ray, Anomaly (X-Ray Monolith), Enhanced Edition — no samples were available.

## Known limitations

- Models have no skeleton or animations. OGF older than v4 (builds before 2004) is not read.
- Levels: static geometry with the base texture only. No grass (`level.details`), lightmaps, sky or spawned
  objects; levels of the builds before 2005 (a single `level` file, XRLC 12 and older) do not open.
- Transparency (glass, water, grates) is guessed from shader and texture names, so mistakes are possible.
- Without OpenGL 2.1 models are drawn in software (no textures) and levels are not shown.
- `.thm`, `.xr`, `.spawn`, `.omf`, `.object`, `.dm` are shown as hex for now.
- `.xrp` (LZHUF in pure Python) unpacks slowly, about 1.7 MB/s.
- Dragging from the tree first extracts the files into a temporary folder, so big folders cause a pause.
- Files over 256 MB are not opened for preview (they can still be unpacked).
- S.T.A.L.K.E.R. 2 (Unreal Engine 5) is not supported.

## Layout

    main.py                 entry point
    suu/core/archive.py     X-Ray archives, zip, 7z, rar
    suu/core/lzhuf.py       LZHUF (file tables, .xrp)
    suu/core/lzo.py         LZO1X
    suu/core/crypt.py       file-table cipher of Shadow of Chernobyl
    suu/core/vfs.py         virtual file system: game folder + archives
    suu/core/detect.py      game detection
    suu/core/unpack.py      unpacking
    suu/core/dds.py         DDS textures
    suu/core/ogf.py         OGF v4 models
    suu/core/level.py       levels: level + level.geom
    suu/ui/glview.py        OpenGL: models and levels
    suu/ui/                 window, previews, themes, languages
    suu/locales/*.json      translations
    packaging/              PyInstaller spec, icons, MSIX, .desktop, GitHub Actions templates
    scripts/                builds: Windows, Store, Linux, macOS
    tools_coretest.py       core check: python tools_coretest.py . <game folder or archive>…

Parsed archive tables and nested archives are cached in `%LOCALAPPDATA%\StalkerUltimateUnpacker`
(`~/.cache/StalkerUltimateUnpacker` on Linux and macOS).

The keys of the Shadow of Chernobyl cipher are the constants from the open X-Ray sources (`trivial_encryptor.h`).

## Roadmap

1. Models: skeleton, OMF animations; OGF v2/v3 of the builds; `.object`, `.dm`.
2. Levels: grass, lightmaps, the old `level` files of the builds.
3. `.thm`, `.xr`, `.spawn`, sound parameters from the OGG comment.
4. Fast LZHUF.
5. Testing on mods and the Enhanced Edition.
6. S.T.A.L.K.E.R. 2: `.pak` / IoStore.

## Credits

The formats follow the open X-Ray sources and the `@gmvjs/xray-v1` reader.
