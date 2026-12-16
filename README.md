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
  a build in a `.7z` → `gamedata.xrp` → files. A solid `.7z` / `.rar` is unpacked into the cache in one pass on the
  first read of any file in it; later reads come from disk.
- **Early builds (2001 – 2005):** OGF v2/v3 models (skeletal ones put together by the bones' IK data or by the first
  frame of an idle animation; parts in separate files are attached), levels in a single `level` file (XRLC 4–12)
  with their lightmaps (`L#N`, `lmap#N`), vertex light and grass (`level.details` version 2), TGA and BMP textures.
- **Preview:**
  - scripts, LTX, XML, shaders with syntax highlighting (QScintilla), Windows-1251 and UTF-8;
  - DDS textures (DXT1/3/5, ATI1/ATI2, uncompressed), TGA, BMP, PNG, JPG;
  - OGG and WAV sound;
  - OGF v4 models with textures (OpenGL; rotate, zoom, wireframe; list of textures, bones, animation references);
  - levels (`level` + `level.geom`): free flight (W A S D + mouse), baked lighting (lightmaps, vertex light, sun
    shadows), terrain with detail textures blended by the mask, grass from `level.details`;
  - `.dm` details (grass, bushes);
  - everything else as hex.
- **S.T.A.L.K.E.R. 2 — the December 2011 prototype (X-Ray 2.0):** models `.model` / `.skinned_model` with their
  materials and textures, levels — the editor projects `project.xprj` (models, composites from the library, terrain
  `.terr`), single terrain cells, the Lua-table configs (`.material`, `.options`, `settings`…) as text. Open the
  leaked `.7z` itself or the unpacked `xr2-dsgn` folder; the game is detected.
- **A whole game in one solid 7z, without room to unpack it** (`Anomaly-1.5.3-Full.7z`: 9.7 GB, 16 GB of `db/*.db0`
  in one LZMA2 stream with no restart points). The archive opens as the game: one pass over the stream (minutes, once,
  remembered) keeps only the file tables of the X-Ray archives inside and stores the small ones whole (configs,
  scripts, models) while there is room; files of the big ones (textures, levels, sounds) are cut out of the stream on
  demand and cached one by one. Requests are batched: a level with its lightmaps and every texture, or a whole
  selection to unpack, costs one pass; reads coming in while a pass runs join it if their place is still ahead.
  Works through `7z.exe` or `py7zr`. A file of the container itself is unpacked alone when its block does not fit.
- **OGSR Engine (SoC and CoP editions):** recognised by its single `bin_x64/xrEngine.exe`, the edition by the folder
  name or by `gamedata/config` vs `configs`; `level.fog_vol` (DX11 volumetric fog) shown decoded as LTX — profile,
  position, size, obstacles; `level.puddles` as LTX.
- **BC7 textures** (DX10 header) of DX11 mods: decoded in C (`suu/core/native/bcn.c`, 1024 × 1024 in 0.01 s) or in
  Python without a compiler (about 1 s); byte-for-byte the same as Pillow.
- **Enhanced Edition (2025, x64, DX12) of all three games:** recognised with the part (Shadow of Chornobyl, Clear Sky,
  Call of Prypiat) by `fsgame_soc` / `_cs` / `_cop.ltx` next to `xrEngine.exe` and the DLSS / FidelityFX libraries;
  archives in `resources\` and `levels\` as in Call of Pripyat; BC7 sky and reflection cubes; volumetric fog
  `level.fog_vol` decoded. Its compiled DX12 shaders (`shaders/r4_dx12/<shader>/<flags>`, 6,300+ files) are packed
  and stay in hex.
- **Videos** — the intro and dream films `.ogm` (Theora) and `.mp4` of the Enhanced Edition (4K H.264), also `.ogv`,
  `.webm`, `.avi`, `.mkv`, `.bik`: played in the same player as sounds, the picture above the controls.
- **IX-Ray:** archives are the Call of Pripyat ones (checked against the engine sources: same chunks, LZHUF, the
  SoC table cipher is tried as well); folder addons `ixr_addons/<addon>/` with `addon.init` are laid over `gamedata`
  the way the engine does it — in `depends` order, `platforms/<platform>/` after the addon root, the platform taken from
  `gamedata/configs/engine_external.ltx`, addons of other platforms and with missing dependencies left out; the tree
  shows which addon a file came from. IX-Ray put into a game folder is recognised by its `bin`. DX11 shaders
  `.hlsl` / `.hlsli`, `.lua`, `.ps1`, `addon.init` as text; `.svg` icons drawn large; fonts `.ttf` / `.otf` as a
  sample sheet (Latin, Cyrillic, Ukrainian letters, sizes).
- **Lost Alpha 1.3000 and Developer's Cut:** the DC layout is read the way its engine does — every archive inside
  `gamedata` fills the folder of its name (`textures.db3` → `gamedata/textures/`, `levels/la01_escape.db0` →
  `gamedata/levels/la01_escape/`); `mods/*.xdb*` are mounted too, as the game does.
- **Oblivion Lost Remake 2.5:** all `gamedata.db*` archives of the mod (`.dbc1`, `.dbd96`, `.dbzfx`…) in the engine
  order, levels with their own textures (`levels/<level>/terrain/`), the spare archives of the OLR configurator
  (`_appdata_/configi/*.zzz` — grass, music, fonts, optics…) open as archives in the tree but are not mixed into the
  game. OLR 3.0 grew out of 2.5 on the same Shadow of Chernobyl engine and keeps its archives in the same format, so
  it should open the same way — not checked on 3.0 yet.
- **Big solid archives without unpacking them whole:** reading a file unpacks only its solid block into the cache,
  without the heavy sources (`.psd`, `.mb`, `.tif`…); the free space is checked first, the cache can be moved to
  another drive and cleared (**Cache…** button). The 16.7 GB / 43 GB prototype archive: listed in 0.7 s, the first
  model in a minute (its 4 GB block → 757 MB in the cache), the next ones from that block in milliseconds.
- **Background loading:** a file is read, unpacked and parsed in a background thread with a progress bar of its
  stages and a Cancel button; a level is sent to the graphics card in slices and its textures load in worker threads
  while you can already fly around it. Choosing another file drops the load in progress.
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

A level (`levels/l01_escape/level`, Shadow of Chernobyl):

![Level](docs/screenshots/level.png)

![Level](docs/screenshots/level-2.png)

Early builds — build 1098 (February 2002, opened straight from its `.7z`) and a Freedom stalker of build 1623:

| Level | Model |
|---|---|
| ![Build 1098](docs/screenshots/build-1098.png) | ![Build 1623 model](docs/screenshots/build-model.png) |

S.T.A.L.K.E.R. 2 (2011 prototype): the army blockpost `a02_zone_entrance_army_blockpost` and the stalker `neutral_01`:

| Level | Model |
|---|---|
| ![S.T.A.L.K.E.R. 2 (2011) level](docs/screenshots/s2-2011-level.png) | ![S.T.A.L.K.E.R. 2 (2011) model](docs/screenshots/s2-2011-model.png) |

Lost Alpha 1.3000 (2014): the Cordon `la01_escape` (terrain with the mask and 4 detail textures) and the chimera:

| Level | Model |
|---|---|
| ![Lost Alpha, Cordon](docs/screenshots/la-escape.png) | ![Lost Alpha, chimera](docs/screenshots/la-model.png) |

Anomaly 1.5.3: the Cordon `l01_escape`:

![Anomaly, Cordon](docs/screenshots/anomaly-escape.png)

Enhanced Edition, Call of Prypiat: Zaton:

![Enhanced Edition, Zaton](docs/screenshots/ee-zaton.png)

Lost Alpha Developer's Cut 1.4007: the antenna field of `la24_antennas`, a level added in DC:

![Lost Alpha DC, antennas](docs/screenshots/ladc-antennas.png)

Oblivion Lost Remake 2.5: the Cordon (`lvl1_escape`) — terrain from the level's own folder, lightmaps, grass:

![Oblivion Lost Remake 2.5, Cordon](docs/screenshots/olr-escape.png)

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

When 7-Zip is installed, `.7z` and `.rar` are opened through it. **The `.7z` archives of the builds need 7-Zip:**
they use the BCJ2 filter, which `py7zr` cannot unpack.

The LZHUF of the early builds (`.xrp` files, compressed chunks) runs in C when `suu/core/native/lzhuf` is built:
`python scripts/build_native.py` (any C compiler: MinGW gcc — for example the one in `C:\Qt\Tools`, clang or MSVC).
`run.bat` and the build scripts do it themselves. Without a compiler the pure Python decoder is used, about 30 times
slower.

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
| Build 1230 (2002), LZHUF | all 1,796 packed files of `gamedata.xrp` (309 MB) unpack in 11 s in C; the C and Python decoders give the same bytes |
| Early OGF (v3) | all 306 models of builds 788, 1098, 1623, 1849 parsed; skeletal ones put together (stalkers 1.86 m in T-pose) |
| Early levels | XRLC 5: demo 788 (2001), 1098 (2002, from `.7z`); XRLC 9: 1230 (from `.xrp`); XRLC 12: 1623, 1849; XRLC 13: 2205 — all visuals shown, no skips; textures found but for 1 (1230) and 1 (1623) |
| Early grass | `level.details` v2: 1098 (345,164 clumps), 1230 (159,885); v3 with XRLC 13: 2205 |
| S.T.A.L.K.E.R. 2 (2011), models | all 1,025 `.model` / `.skinned_model` parsed in 3.3 s; 975 have material settings; 399 distinct textures |
| S.T.A.L.K.E.R. 2 (2011), levels | all 79 `project.xprj` parsed; the scenario levels: `a01_novice_mine` 2,125 models + 16 terrain cells (0.9 M triangles), `a02_zone_entrance_army_blockpost` 1,653 + 36 (1.0 M), `a03_bomb_shelter` 348 + 4; shown with textures |
| S.T.A.L.K.E.R. 2 (2011), the `.7z` itself | 15,731 files, 14 solid blocks: listed in 0.7 s; first model 60 s (block 2 → 757 MB in the cache), next 2 ms; checked through `py7zr` |
| Lost Alpha 1.3000 (2014) | 11 archives (`gamedata.db0`…`.dba`, 15 GB), 49,121 files, mounted in 4.6 s, detected as LA; all 8,593 OGF v4 models parsed; headers of all 11,282 DDS read, 5,623 random ones decoded; all 89 levels that have a `level` file parsed (144 level folders: the rest are test maps without geometry), grass on 52; `la01_escape` shown in the GUI with the terrain mask, lighting and grass, a bandit and the chimera with textures |
| Lost Alpha Developer's Cut 1.4007 | 57 archives (2 `gamedata.db*`, 47 folder archives in `gamedata`, 8 of 6 mods), 49,264 files, mounted in 2.1 s, detected as LA DC; all 8,087 OGF parsed; headers of all 11,837 DDS read, 5,432 random ones decoded (one, `ui/repair_wnd/self_repair_wnd.dds`, is 1,499 bytes short in the game itself — shown with the missing blocks empty); all 33 levels parsed, including the new `la23_oldroad` and `la24_antennas`; `la24_antennas` and a DC bandit shown in the GUI |
| Steam: Shadow of Chernobyl, world and Russian editions | WW: 16 archives (15 tables on the WW key), RU: 15 (14 on the RU key); detected as Shadow of Chernobyl · WW / · RU by that key; the same 1,581 OGF, the same 31 levels (18 story, 13 multiplayer incl. `mods/mp_military_2.xdb0`) in both; 5,317 / 5,320 DDS headers. The editions differ in voices (3,483 more files in WW), texts (714 more) and patches |
| Steam: Clear Sky | 34 archives, all 31 levels, 1,064 OGF, 3,370 DDS headers |
| Enhanced Edition: Shadow of Chornobyl | 16 archives, 59,795 files, 5.7 s, detected as EE · Shadow of Chornobyl; all 1,341 OGF; headers of all 5,523 DDS (44 BC7 cubes), 2,534 random ones decoded; all 18 levels, grass on 13; films `.mp4` (3840 × 2160) and `.ogm` played with a picture |
| Enhanced Edition: Clear Sky | 13 archives, 117,948 files, 11.2 s, EE · Clear Sky; all 1,064 OGF; all 3,386 DDS headers (26 BC7), 1,284 decoded; all 14 levels, grass on 14; all 14 `level.fog_vol` |
| Enhanced Edition: Call of Prypiat | 13 archives, 44,981 files, 3.9 s, EE · Call of Prypiat; all 1,028 OGF; all 3,701 DDS headers (27 BC7), 898 decoded; all 5 levels; all 5 `level.fog_vol`; Zaton shown in the GUI with the terrain mask, lightmaps and grass |
| IX-Ray 1.6 r1.3.5 (x64, CoP) | the moddb package with the minimal `gamedata`: 1,285 files, no archives (they come from the CoP install); detected as IX-Ray, also by `bin` alone; a font, an `.svg`, `.hlsl` / `.hlsli`, `.lua`, `.ps1`, editor textures shown in the GUI; addons checked on a test set: `depends` order, `platforms/cs` over the root, another platform and a missing dependency skipped |
| Anomaly 1.5.3, unpacked | 67 archives in `db/` (configs, levels, meshes, sounds, textures), 47,918 files, mounted in 5.5 s, detected as Anomaly 1.5.3; all 4,863 OGF parsed; headers of all 10,956 DDS read, 2,478 random ones decoded; all 34 levels parsed, grass on 25; all 34 `level.fog_vol` decoded; `l01_escape` shown in the GUI with the terrain mask, lightmaps and grass |
| Grass on big collision | the Truck Cemetery of Anomaly (200 MB `level.cform`, 8.8 M triangles) needed 3 GB and did not finish on a 4 GB machine: triangles are now binned in chunks, walls and triangles outside grass cells dropped at once, indices kept in 32 bits — 1.3 GB at the peak, 6 s; the signed grid offset of `level.details` read right (Hospital: −377) |
| Anomaly 1.5.3, the `.7z` itself | 95 files, 9.7 GB, the data in one LZMA2 block of 16 GB, 8.9 GB free on the drive: detected as Anomaly 1.5.3; streamed through `py7zr` at 50 MB/s; the first 7 archives (configs, scripts, spawns, files, levels, Jupiter) read in 10.7 s — 6 kept whole (27 MB), the Jupiter level as a table of 163 files; its `level`, `level.geom`, `level.details`, `level.cform` (220 MB) cut out in one pass in 12.3 s and parsed; 24 textures read in random order from 6 threads without asking ahead — 3 passes; a cached read 0.05 s. The whole first pass (≈5.5 min) and the GUI were checked on a test solid 7z built the same way from `.db` files (Cordon of Lost Alpha): opened as Anomaly, the level with 654 textures shown, 838 files unpacked in one pass with matching CRCs |
| OGSR Engine 3.615 (CoP) and 3.613 (SoC), x64 | the release packages: 661 and 707 files, no archives (they come from the game); detected as OGSR · CoP / · SoC, also when put into a folder named after the game; every DDS decoded (4 of them BC7); `level.fog_vol` of `l04u_labx18` decoded (2 volumes, 6 obstacles each), `level.puddles` as text |
| Progressive models (SWI) | the first slide only — the full detail, not every LOD drawn on top of each other: a LA bandit 4,875 triangles instead of 34,163 |
| Oblivion Lost Remake 2.5 | 18 archives, 41,349 files, mounted in 3.8 s, detected as OLR; all 3,943 OGF v4 models parsed; headers of all 10,193 DDS read, 4,460 random ones decoded; all 18 levels parsed (XRLC 14, 0.4–6.4 s each), grass on 14; all 31 configurator `.zzz` open; `lvl1_escape` shown in the GUI with textures, lighting and grass (2.9 M grass triangles) |
| Interface | start page, tree, every kind of preview, themes, search — in Qt on headless Linux (Xvfb) |
| Lighting, terrain, grass | `l01_escape` (SoC 1.0): 6 lightmaps, terrain with the mask and 4 detail textures, grass — 108,626 clumps (14% of the game density) |
| OpenGL | a model, the `mp_pool` (CoP) and `l01_escape` (SoC) levels — software OpenGL (Mesa llvmpipe); `l01_escape` was opened on Windows by the user (before lighting was added) |

### Not tested

- Lighting, detail textures and grass on Windows and on a graphics card; on CS and CoP levels (only parsing was checked).
- Speed on big levels (3–4.5 million triangles plus up to 3 million for grass).
- Sound: playback on a machine with an audio device.
- Dropping onto the window and dragging from the tree into the file manager (cannot be checked headless).
- Call of Pripyat archives (only the unpacked game was available).
- `.rar`, and working through `7z.exe`.
- `.xp*` of the 2003–2005 builds (the parser is written, no sample was checked).
- Levels of XRLC 8 (builds 1096, 1114, 1154), 10–11 (1475 – 1569) and build 1472 (DX9 buffers in XRLC 9): the parser
  is written, no samples were checked. The `level` file of build 1833 (`podval_np_04_r2`) is empty in the archive.
- The early-level lighting is checked by eye only on software OpenGL.
- S.T.A.L.K.E.R. 2 (2011): opening the `.7z` through `7z.exe`, and the GUI with the full-size textures (the GUI was
  checked on a test set with the textures scaled down to 512 px).
- Oblivion Lost Remake 3.0 — expected to work like 2.5, no copy to check.
- Anomaly from the `.7z`: the full first pass over the real 16 GB stream and the GUI on it — the remote test machine ends a job
  after 3 minutes (the unpacked Anomaly is checked in full, see above).
- IX-Ray and OGSR on a real game — their packages carry no game data; fog volumes are not drawn in the level view.

## Known limitations

- Models have no animations; skeletal ones are shown in their bind pose. The 2001 – 2003 models without IK data
  stand in the first frame of an idle animation (in the engine they have no bind pose at all).
- Levels: no sky, spawned objects or dynamic lights. Lighting is the baked one with a single nominal "day"
  (brightness: + and −). Grass is thinned to 3 million triangles and placed by the game's rules, but not clump for
  clump.
- Transparency (glass, water, grates) is guessed from shader and texture names, so mistakes are possible.
- Without OpenGL 2.1 models are drawn in software (no textures) and levels are not shown.
- `.thm`, `.xr`, `.spawn`, `.omf`, `.object` are shown as hex for now.
- Without the native library (`scripts/build_native.py`) LZHUF runs in Python at about 1 MB/s.
- A solid `.7z` of a build is unpacked into the cache whole on the first read (several GB for the big ones); the
  cache is not cleaned automatically yet.
- Dragging from the tree first extracts the files into a temporary folder, so big folders cause a pause.
- S.T.A.L.K.E.R. 2 (2011): no animations (`.clip`), SpeedTree trees, lights, decals; the terrain takes the dominant
  texture of each triangle (no blending). The projects name models by the library paths of their time and part of the
  library moved later: a model not found by its path is taken by its unique file name (1,106 such over all levels);
  438 stay missing. A level touches several solid blocks of the archive: the first open of a big one unpacks up to
  ~20 GB into the cache — choose a cache folder on a drive with room.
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
    suu/core/ogf_old.py     OGF v2/v3 of the early builds
    suu/core/level_old.py   levels of the early builds: XRLC 4-12
    suu/core/tga.py         TGA textures
    suu/core/xr2.py         S.T.A.L.K.E.R. 2 (2011), X-Ray 2.0: vfs snapshots, Lua configs, models, levels, terrain
    suu/core/bc7.py         BC7 textures (C through ctypes, Python fallback)
    suu/core/solid.py       a game inside a solid 7z: tables in one pass, files cut out of the stream on demand
    suu/core/ogsr.py        OGSR level files: level.fog_vol
    suu/core/native/        C helpers (LZHUF, BC7), built by scripts/build_native.py
    suu/core/level.py       levels: level + level.geom
    suu/core/details.py     grass: level.details + level.cform, .dm
    suu/core/materials.py   detail textures and terrain layers: textures.ltx, .thm, shaders.xr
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

1. Levels as scenes: pick an object with a click; move, rotate and scale it; a context menu on the selected object or
   prop — unpack exactly it to a chosen folder or export it to Blender.
2. Export to Blender: levels of every kind — the builds, the released games, Survarium and Metro.
3. Models: animations (OMF, the builds' motions), `.object`; levels: sky, spawned objects.
4. `.thm`, `.xr`, `.spawn`, sound parameters from the OGG comment.
5. S.T.A.L.K.E.R. 2 (2011): animations `.clip`, SpeedTree trees, terrain blending, lights.
6. Survarium (Vostok Engine).
7. 4A Engine: Metro 2033 – Metro Exodus.
8. S.T.A.L.K.E.R. 2: Heart of Chornobyl (Unreal Engine 5: `.pak` / IoStore).

## Credits

The formats follow the open X-Ray sources and the `@gmvjs/xray-v1` reader.
