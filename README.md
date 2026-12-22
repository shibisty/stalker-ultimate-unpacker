# S.T.A.L.K.E.R. Ultimate Unpacker

**English** · [Русский](README.ru.md)

A resource viewer and unpacker for games on the X-Ray engine: one tool for everything, from the 2002 builds to
Shadow of Chernobyl, Clear Sky, Call of Pripyat and mods. Point it at a game folder (or drop the folder onto the
window) and browse models, textures, scripts, configs and sound straight from the archives, with no unpacking
first. Whatever you need is unpacked with a button or by dragging it from the tree into your file manager.

Written in Python and PyQt6. The interface follows [Game Model Viewer](https://github.com/shibisty/gmv): dark and
light themes, several languages. The formats are ported from the `@gmvjs/xray-v1` reader (TypeScript).

![Start page](docs/screenshots/start.png)


## Related projects

* **Game resource viewer** – [Game Model Viewer](https://chromewebstore.google.com/detail/game-model-viewer/fekpkhcdiimdfjhiamaadhpmfiikknof?authuser=0&hl=en) (Chrome extension)
* **Game save viewer** – [shibisty/ext-gs](https://github.com/shibisty/ext-gs)
* **Render museum** – [shibisty/blender-xray](https://github.com/shibisty/blender-xray)
* **X-Ray 1.0 development history** – [shibisty/xray-vss-archive](https://github.com/shibisty/xray-vss-archive)
* **Terrain for Godot** – [shibisty/godot-terra](https://github.com/shibisty/godot-terra)
* **Particle editor** – [shibisty/particles-editor](https://github.com/shibisty/particles-editor)
* **Material editor** – [shibisty/material-editor](https://github.com/shibisty/material-editor)
* **Shader editor** – [shibisty/shader-editor](https://github.com/shibisty/shader-editor)
* **Sound generator** – [shibisty/sound-generator](https://github.com/shibisty/sound-generator)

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
- **Editing a level (XRLC 13-14: SoC, CS, CoP, their mods):** a click selects a prop (every placed copy of a model
  compiled into the level) or a spawn object from `level.spawn` (shown with its model from `meshes/`, or as a small
  box when it has none: restrictors, anomalies, smart covers). G moves, R rotates, T scales, X / Y / Z lock an axis,
  click or Enter applies, right button or Esc cancels, Ctrl+Z undoes; the panel takes exact numbers. Changes live in
  the view until **Export the level** (right button): the moved props go into `level` (placement, bounds, LOD
  billboards and the bounds of every parent node), spawn objects into `level.spawn` and `spawns/all.spawn`. The
  target folder is taken as the root of gamedata, so the files land where the engine looks for them over its
  archives; the originals are kept as `.bak`.
- **Viewport of a level:** 1–4 views, each with its own camera (perspective or orthographic); the navigation cube
  in a view's corner turns it to top / bottom / front / back / left / right, the view's name switches perspective.
  The **View** menu holds every switch: wireframe, textures, lighting, detail textures, grass, and the layers
  **AI grid** (nodes coloured by cover; the ones made by the last recomputation in orange) and **Collision**
  (wireframe of `level.cform`), redrawn after each recomputation. The selected object has Blender-like handles:
  arrows and a square to move, rings to rotate, boxes and a circle to scale (mode buttons ✥ ⟳ ⤢), dragged right in
  the view. **Recompute** does everything; its menu runs one step (only light, only collision…).
- **Decompiling a level into the X-Ray SDK format** (the "Game | Editor" switch over the level: Editor opens the level's SDK scene and, when
  there is none yet, makes it first; or the context menu of a `level` file): `rawdata/` next to `gamedata` (or a chosen folder when the game is read-only) gets
  `levels/<name>.level` and `levels/<name>/scene_object.part` (LTX, as SDK 0.7 and IX-Ray save them) and
  `objects/levels/<name>/`: the static geometry as an `.object` per sector, the collision that has no render geometry
  (invisible walls) as one more, and every multiple-usage model once in model space, placed by the scene as many
  times as the level has it. Game materials are taken from the collision faces under each surface, xrLC shaders
  from `shaders_xrlc.xr` by what the surface does. When a game has both, the same button switches the view between
  the compiled level and its SDK scene; SDK scenes (`.level`) open on their own too, objects can be moved there and
  saved back into `scene_object.part`. Jupiter (CoP EE): 150 sectors, 74 models in 3,015 places, 48,099 collision
  faces without render geometry, 3.1 M triangles read back = the compiled level; 55 s. Also written: `light.part`
  (the lights the compiled level keeps: the run-time ones; lights that only baked lightmaps are gone with the build),
  `glow.part`, `sector.part` (a sector per sector object) and `portal.part`, `way.part` (the patrol paths of
  `all.spawn` on this level) and `ai_map.part` (binary, the AI grid node for node). Lights, glows and way points show
  in the scene as small boxes, in the scene list under their own groups, and are moved and saved like objects; the
  AI layer of the view reads `ai_map.part`. Jupiter: 55 lights, 42 glows, 150 sectors, 530 portals, 1,357 paths
  (2,464 points), 1,486,320 AI nodes (positions within 0.03 mm, links identical). `spawn.part` holds the spawn
  objects as the editor keeps them: each packet as a typed key stream (`000001`, `000002`… in Spawn_Read's order),
  read with the field layouts of every server-entity class (version branches of SoC, CS and CoP included) plus the
  fields the games' scripts add (zones, smart terrains, smart covers, level changers, stalkers, monsters, squads);
  restrictors and zones get their shapes as attached shape objects. The source is the level's `level.spawn` when the
  game ships it (graph points keep their names), otherwise the level's objects of `all.spawn` and graph points made
  from the game graph. `detail_object.part` holds the detail map and one `.object` per detail model. Jupiter: 2,830
  spawn objects (348 graph points), 16 detail models, all written; Escape (SoC) 1,123 and Swamps (CS) 1,661 of 1,662
  (the CS actor's script state is not known). Spawn objects show as boxes in their own group of the scene list. xrLC
  (building the level from the scene) is the next stage. The parts were not yet opened in SDK 0.7 / the IX-Ray SDK
  itself.
- **Window like X-Ray SDK (sdk-python).** A menu bar (File, Windows, Languages, Themes, Cache, Docs); the Files,
  Scene, Properties and Log panels are docks in three zones (left, right, bottom) with adjustable width and height,
  tabs drag between zones or float, and the layout is kept in `unpacker.ini` (Windows → Reset layout). What is open
  (game, folder, file) is in the window title and the centre is all viewport; 2–4 views split by borders you drag,
  kept in the save. File search runs in the background; a file read once shows again at once until it changes
  (F5 / Cache → Re-read files drops that). Keys and mouse are in Docs → Controls (`docs/CONTROLS*.md`). The dark
  theme uses the SDK's colours.
- **Spawner and static objects.** The Spawner panel places what the game can spawn (weapons, items, anomalies,
  physics objects by model; sections of the game's configs), copying an object of the same section from `all.spawn`
  with its own name and place, no story id and no logic. A compiled level's export appends them to `all.spawn` and
  `level.spawn` with the AI node, graph point and distance under them; an SDK scene's save appends them to
  `spawn.part`. The Static objects panel places `rawdata/objects` into an SDK scene (`scene_object.part`). Placed
  objects are kept in the game's save until exported / saved. SDK scenes draw spawn objects with their models, like
  compiled levels. CoP's monsters and stalkers are not in its `all.spawn` (squads make them), so it has none to copy.
- **To the game.** From an SDK scene: moved static objects (vertices in `level.geom`/`level.geomx`, no xrLC; sky and sun
  measured again per vertex and lightmap texel, a visual of its own in a new sector), props, spawn objects and placed spawn go straight into the compiled level, with
  collision and the AI grid.
  Each export starts from the game's own files (`gamedata/suu_export.json` lists what exports wrote; a mod's file
  is kept as `.suu_base`), so exporting twice gives the same files and errors never pile up; the AI grid is rebuilt
  only under collision that changed; objects standing on NPC routes are reported.
- **Build the level (our xrLC).** The whole level from the SDK scene - geometry, `level.geomx`, props, collision,
  sectors; lightmaps (charts, packing, sky and sun per texel; terrain keeps its `_lm`) or light per vertex; no static
  lamps or LODs yet. Release quality as the SDK (9 samples per texel, sky dome 3, sun 7x7); the shadow rays run in
  Rust (a BVH, every core): SoC escape in 13 minutes on 2 cores (was 50 at the lower quality before). Without the Rust
  module the build falls back to draft quality. With an NVIDIA card (RTX 20xx or newer, the driver is enough) the
  rays run on the GPU through CUDA (`suu/core/cuda_light.py`, `native/xrlc_light.ptx`); `SUU_GPU=0` turns it off.
- **Profile and saves.** Settings (language, theme, window, recent sources, folders, cache) live in `unpacker.ini`
  next to the program (when it can be written; else in the user's settings folder; `SUU_PROFILE` points elsewhere);
  the first start takes over the old registry settings. Every opened source - a game folder, an archive, a model
  file - gets `saves/<name>-<hash>.usave`: the file that was open and, per level, SDK scene and model, the cameras
  of all windows, how many windows, the zoom of the flat views, the flight speed, the sky and the view switches.
  Opening the same source again brings the file and its view back; switching compiled / SDK scene keeps the cameras.
- **Skies** in the level view ("Sky ▾", over a compiled level or an SDK scene): every weather of the game with its
  hours (CoP `configs/environment/weathers` and `weather_effects`; SoC, CS and the builds `environment.ltx` with its
  `[weathers]`), each hour with its cube map, colour and turn, and every cube map of `textures/sky`. The choice stays
  when another level of the game is opened.
- **Particles.** `particles.xr` opens as a library: effects and groups in their folders with a search, the chosen
  one played in a small 3D view (play / pause, restart, loop, frame, grid; drag to turn, right drag to pan, wheel to
  zoom) and its settings as text (sprite, frames, time limit, every action with its domains; group items link to
  their effects). The effects run the way the engine runs them: 33 ms steps, the compiled actions in their order
  (source, move, kill old, gravity, target colour / size / rotation / velocity, random velocity / acceleration /
  displacement, damping, speed limit, orbit point, vortex, scatter, jet, explosion, turbulence, sink, bounce), the
  same domain generators, sprites built as CParticleEffect builds them (camera-facing or aligned to their path,
  animated frames, velocity scale), additive / blended / multiplied by the effect's shader. Read: SoC (including its
  older action layout), CS, CoP, the Enhanced Edition and 2004 builds (1833, 1849). The static particles of a level
  (`level.ps_static`) play in the level view around the camera (the 48 nearest within 150 m; "View ▾ → Particles"),
  are listed under "Particles" in the scene list and move with their box; the decompiler writes them into `ps.part`.
  Not simulated: collisions with the level, Avoid, Follow, Gravitate, MatchVelocity, OrbitLine; distortion effects
  are not drawn in the level.
- **Scene list** in the right sidebar (above the properties) for a level: props grouped by model, spawn objects by
  section, SDK scene objects by their model, each with an icon of its kind (tree, prop, anomaly, restrictor, graph
  point, smart terrain / cover, ladder, light, character, weapon, item, sector, collision); a search over names,
  models and textures (Enter selects the next match and flies to it); **Follow** keeps the list scrolled to the
  object the active view looks at. Under the search a row of icon buttons, one per kind of object on the level, leaves that
  kind out of the list (the map keeps showing it); under them a full-width **On the map ▾** list (check box, icon,
  title, count; "show / hide all types") shows or hides every object of a kind on the map. A row selects the object in the view and the view's selection
  is found in the list; a double click flies the camera to it; check boxes hide objects or whole groups ("show only
  this", "show everything" in the context menu); changed objects are marked with ●. The transform panel (position,
  rotation, scale, reset, undo) sits under the list.
- **Recomputing an edited level** (buttons over the level: Collision, AI grid, Graph points, Light, All). Results
  stay in memory and go out with the export; the export dialog lists what was recomputed and what is stale.
  - *Collision:* the moved props' faces in `level.cform` move with them (found as the pieces of the collision mesh
    inside the prop's box that hug its surface).
  - *AI grid:* `level.ai` is rebuilt around the old and new places of moved props the way the SDK builds it (9 × 9
    rays per cell, slope, step up / down, holes); nodes appear only where there were nodes or where the prop stood,
    so hand-cut areas stay cut. The nodes are renumbered in the engine's order and every reference follows: graph
    points, death and artefact points, spawn objects, patrol paths. Covers are corrected by the change in openness.
  - *Graph points:* the level's cross table is rebuilt exactly as xrAI does (checked byte for byte on SoC, CS and CoP
    levels); moved spawn objects get the node and graph point under them; a moved `graph_point` moves its graph
    point and rescales its edges. CoP and CS keep the graph in `all.spawn`, SoC in `game.graph` + `level.gct`.
  - *Light:* the moved props' light line (`c_scale` / `c_bias`) is refitted from the sky and sun they see at the new
    place against what they saw at the old one.
  - Ray casting runs in `suu/core/native/geo.c` (built by `scripts/build_native.py`, as the other helpers); without
    it numpy is used — fine for collision and AI, slow for light.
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

### Rust module

The heaviest loops (grass placement, particles, the lighting compiler's rays) are written in Rust in `native_rs/` and built into
`suu/core/native/suu_native.pyd`. It needs Rust (https://rustup.rs; on Windows also the Visual Studio Build Tools
with C++). `run.bat` builds the module on the first start, `build_rust.bat` rebuilds it after changes, and the
package build scripts call `scripts/build_rust.py` too; `run.bat` rebuilds it when its sources are newer. Without the module the program runs its Python versions, only
slower (grass of a large level: 9.8 s instead of 0.5 s). How the crate is laid out and how to add a function:
`docs/RUST.md` (Russian).

### Packages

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

## Level editing: what is supported

Editing works on compiled levels; what matters is the format a level was compiled in, not the game.

| Levels | Moving props and spawn | Collision | AI grid | Graph | Light | Checked |
|---|---|---|---|---|---|---|
| SoC (WW / RU) | yes | yes | yes (`level.ai` v8) | yes (`game.graph` + `level.gct`) | yes | `l01_escape`, through the interface |
| CS | yes | yes | yes (v10) | yes (graph in `all.spawn`) | yes | `marsh` |
| CoP | yes | yes | yes (v10) | yes (`all.spawn`) | yes | through CoP EE |
| CoP EE | yes | yes | yes | yes | yes | `jupiter`, fully |
| SoC EE, CS EE | yes | yes | yes | yes | yes | open; recomputation not run yet |
| Mods on the SoC / CoP engine (Anomaly, OGSR, IX-Ray, OLR) | yes | yes | yes, with `level.ai` 8–10 | yes | yes | editing opened, recomputation not run |
| Lost Alpha / LA DC | yes | yes | to check | to check | yes | no |
| Builds from 2005 (XRLC 13) | yes | yes | to check (older `level.ai`) | to check (older graph and spawn) | yes | no |
| Builds before 2005 (XRLC ≤ 12, no `level.geom`) | no | — | — | — | — | — |
| X-Ray 2.0 (2011: editor projects, not compiled) | no | — | — | — | — | — |

An unknown version of a file is refused with a message, nothing is written. Approximate: the covers of CoP / CS AI
nodes (corrected relative to the stored ones), the shadows a moved prop cast stay in the lightmaps.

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
| Editing a level | CoP EE `jupiter`: 3,015 props (74 models) and 2,830 spawn objects (988 with models, 182 unique) in 10 s; a click picks the tree under the cursor; G + X moved it along X only, R turned it, Ctrl+Z restored the matrix exactly; export of 3 moved props in 0.08 s — read back, their matrices are the new ones, the other 3,012 unchanged, every child inside its parent's bounds; a moved spawn object written to `level.spawn` and to the right one of its 4 namesakes in `all.spawn` (position and angle); a second export over the first gives the same bytes as from the original. In the game — not checked yet |
| Recomputing a level | `jupiter` (CoP EE), `marsh` (CS), `l01_escape` (SoC): level.ai v10 / v10 / v8 and the cross tables read and written back byte for byte; the cross tables rebuilt from the AI grid match the shipped ones in every cell; a tree moved 8 m: 72 collision faces moved, 124 nodes dropped and 125 grown (the hole left the old trunk and appeared at the new one), 1,486,321 nodes renumbered, every spawn object of the level consistent with the new cross table; light of a prop at its own place reproduces the stored values (0.45 / 0.22 → 0.45 / 0.22) and rises when lifted into the open. Times on 2 cores: collision 1–15 s, AI 6–13 s, light 2–7 s. In the game — not checked yet |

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
- Levels: no sky or dynamic lights; spawned characters stand in their bind pose. Lighting is the baked one with a single nominal "day"
  (brightness: + and −). Grass is thinned to 3 million triangles and placed by the game's rules, but not clump for
  clump.
- Recomputing a level: the light of moved props is refitted, but the shadows they cast stay baked in the level's
  lightmaps where they were; covers of CoP / CS AI nodes (high and low) are corrected relative to the stored ones —
  the compiler that made them is not public.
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
    suu/core/level_export.py  moved props back into `level`
    suu/core/spawn.py       level.spawn / all.spawn: objects, positions, export
    suu/core/cform.py       level.cform: read, find a prop's faces, move, write
    suu/core/ai_map.py      level.ai v8-10: read, write, node lookup, renumbering
    suu/core/ai_rebuild.py  AI nodes grown again where the level changed; covers
    suu/core/game_graph.py  game graph, cross tables (inside or level.gct)
    suu/core/relight.py     light of moved props
    suu/core/level_edit.py  the recomputation steps and their results
    suu/core/raycast.py     rays against the collision mesh (native/geo.c or numpy)
    suu/core/sdk.py         X-Ray SDK formats: .object, LTX scene files, shader and material libraries
    suu/core/decompile.py   compiled level -> SDK scene in rawdata
    suu/core/decompile_parts.py  lights, glows, sectors, portals, ways, spawn, AI map, details -> .part
    suu/core/spawn_schema.py     field layouts of spawn packets per class (+ script fields) -> typed LTX keys
    suu/core/workspace.py        the unpacker.ini profile and the saves of opened sources (.usave)
    suu/core/game_config.py      the game's configs (system.ltx with #include and parents), string tables
    suu/core/spawner.py          spawner: catalog from all.spawn, new packets, all.spawn / level.spawn / spawn.part
    suu/ui/placing.py            placing objects on a level, their save, writing them
    suu/ui/place_panels.py       the Spawner and Static objects panels
    suu/core/static_export.py    moved static objects of an SDK scene into the compiled level (vertices, bounds)
    suu/core/lightmap.py         our xrLC's lightmaps: charts, skyline packing into pages, baking, DDS
    suu/core/export_base.py      what an export starts from: the game's own files (manifest, .suu_base, shared files merged)
    suu/core/xrlc.py             our xrLC: SDK scene -> level, level.geom(x), level.cform (draft vertex light)
    suu/core/lmap_edit.py        lightmap texels edited in place (DXT5: only touched blocks encoded again)
    suu/ui/game_export.py        To the game: the SDK scene compared with its compiled level
    suu/ui/zones.py              window zones: docks left, right and bottom, the layout saved
    suu/ui/docs_window.py        the docs window (docs/CONTROLS*.md, README, docs/*.md)
    suu/core/sky.py              the game's weathers and sky cube maps
    suu/core/particles.py        particles.xr (effects, groups, action lists), level.ps_static
    suu/core/particles_sim.py    particle effects and groups run the engine's way -> sprites
    suu/core/fast.py             loads the Rust module suu_native (or None)
    native_rs/                   the Rust crate suu_native: grass (grass.rs), particles (particles.rs), xrLC rays (bvh.rs)
    suu/core/cuda_light.py       xrLC rays on an NVIDIA card (CUDA driver API, native/xrlc_light.cu -> .ptx)
    suu/ui/particles_view.py     the particle library browser with a live preview
    suu/core/sdk_scene.py   SDK scene -> meshes and objects for the view; saving moved objects
    suu/core/xform.py       X-Ray rotations (HPB) and placement matrices
    suu/ui/scene.py         the level on the CPU side: one buffer, grid cells, culling, picking
    suu/ui/export_dialog.py the export of an edited level
    suu/ui/outliner.py      the scene list of a level in the sidebar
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

1. Levels as scenes: a context menu on the selected object or prop — unpack exactly it to a chosen folder or export
   it to Blender; spawn objects of `all.spawn` for levels without `level.spawn`.
2. Export to Blender: levels of every kind — the builds, the released games, Survarium and Metro.
3. Models: animations (OMF, the builds' motions), `.object`; levels: sky.
4. `.thm`, `.xr`, `.spawn`, sound parameters from the OGG comment.
5. S.T.A.L.K.E.R. 2 (2011): animations `.clip`, SpeedTree trees, terrain blending, lights.
6. Survarium (Vostok Engine).
7. 4A Engine: Metro 2033 – Metro Exodus.
8. S.T.A.L.K.E.R. 2: Heart of Chornobyl (Unreal Engine 5: `.pak` / IoStore).

## Credits

The formats follow the open X-Ray sources and the `@gmvjs/xray-v1` reader.
