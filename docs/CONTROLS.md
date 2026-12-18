# Controls

## Window

| Action | How |
|---|---|
| Games (start page) | Ctrl+H, File → Games |
| Open a game folder | Ctrl+O |
| Open an archive or a file | Ctrl+Shift+O, or drop it onto the window |
| Unpack selected / all | Ctrl+E / Ctrl+Shift+E |
| Re-read files (drop what is kept) | F5, Cache → Re-read files |
| These docs | F1 |

**Panels.** Files, Scene, Properties and Log are separate panels in three zones: left, right and bottom.
Drag a title or a tab to move a panel to another zone, to stack it as a tab with another one or to float it
in a window of its own. The borders between the zones and the viewport move. The layout saves itself (in
`unpacker.ini`); Windows → Reset layout puts the default back, and shows or hides each panel.

**Files.** A double click opens a folder or an archive; dragging a file out of the tree unpacks it there.
The field on top searches all files (from two letters); the search runs in the background.

## 3D: a model

| Action | How |
|---|---|
| Rotate | left button + drag |
| Pan | right button + drag |
| Zoom | wheel |

## 3D: a level (flight)

| Action | How |
|---|---|
| Look | left button + drag |
| Move | W A S D or arrows |
| Down / up | Q / E |
| Faster / slower (while held) | Shift (×4) / Ctrl (÷6) |
| Flight speed | `[` `]` or Ctrl + wheel |
| Jump forward / back | wheel |
| Pan the view | middle button + drag |
| Brightness | `+` / `−` |

The flight keys go by their place on the keyboard, so they work the same with any layout.

**Several views.** "Views ▾" splits the viewport into 1–4 windows. Drag the borders between them; the shares
are kept with the cameras in this game's save. A click makes a view active (orange frame).

**Flat views** (top, front, side): drag — pan, Alt + drag — turn (the view becomes perspective), wheel — zoom.
The cube in the corner picks a side (the middle of a face), an edge (45 degrees between two sides) or a corner; its arrows turn the view by 90 degrees left, right, up (over the top) and down; a click on the view's name switches perspective.

## Editing objects

| Action | How |
|---|---|
| Select an object | click in 3D or in the Scene list |
| Deselect | Esc |
| Move / rotate / scale | G / R / T, then move the mouse |
| Lock to an axis | X / Y / Z while editing |
| Apply / cancel | click or Enter / Esc |
| Undo / redo any edit of the scene (moves, deletions, inspector values, placed objects, ways, brushes, terrain and grass), from any window or panel; a text field keeps its own | Ctrl+Z / Ctrl+Y (Ctrl+Shift+Z) |
| Gizmo | ✥ ⟳ ⤢ on top of the viewport; drag its arrows or rings |

Save the changes with the Export / Save scene button on top of the viewport, or right-click in 3D.

## The Scene list

The type icons above the list hide objects of that type **from the list only**. The "On the map ▾" dropdown
hides them **on the map**. "◉ Follow" keeps the object picked in 3D in view in the list.

## Spawner and static objects

| Action | How |
|---|---|
| Place in front of the camera | double click, Enter or the panel's button |
| Place at a point | drag the row onto the viewport |
| Remove a placed object | Del, or right click → Remove the placed object |
| Delete an object of the SDK scene (static, prop, spawn object) | Del, or right click → Delete from the scene; Ctrl+Z brings it back (after a save that dropped its section, no longer). Saving drops its section from the part; To the game takes it out of the compiled level (geometry and collision, the prop's copy, the object in all.spawn) |

**Spawner** - what the game can spawn: weapons, items, anomalies, physics objects by model. A new object is copied
from an object of the same section in the game's `all.spawn` (own name and place, no story id, no logic). On a
compiled level the export appends it to `all.spawn` and `level.spawn` with the AI node and graph point under it; in an
SDK scene the save appends it to `spawn.part`. **Static objects** (SDK scenes only) - `rawdata/objects`, saved into
`scene_object.part`. Placed objects are kept in the game's save until exported / saved.

**From the SDK scene to the compiled level.** Spawn objects placed in the SDK scene (saved into `spawn.part` or not)
show on the compiled level too: switch the view to Game and press Export - they are appended to `all.spawn` and
`level.spawn`. Static objects cannot go this way: they need the level rebuilt (xrLC).

**Anomalies, radiation, restrictors.** In an SDK scene shaped spawn objects are drawn as their shapes, see-through and coloured by kind: gravitational (violet), electra (blue), burning (orange), acid (green), psy (pink), radiation (yellow to red by strength), mine fields (dark red); they play their idle effect when the game's config names one. Restrictors and smart terrains are faint and off by default (View → Restrictors and smart terrains). A click picks what is inside or behind a zone first. An anomaly moved, or placed from the spawner, gets its own artefact points on export (AI nodes within its radius, as xrAI picks them).

**Anomaly zones (CS, CoP).** Select an `anomal_zone` restrictor: its anomalies, fields and artefact ways light up in cyan, and the inspector shows its artefacts and its config. The Layer list picks one of the layers the game chooses from at random: only that layer's anomalies stay visible until you select something else.

**Anomaly type and radiation spots.** A selected anomaly has a Type list: the anomalies and radiation zones of the same server class (their packets have the same fields), so a mosquito bald can become an electra or a strong radiation spot; the colour follows. Anomalies and radiation placed from the spawner are drawn by their shape and get the same Size, Power and Type rows, so a radiation spot is a radiation zone placed and sized. Edits saved in the scene go to the game with the next "To the game", compared with the game's own packets.

**Anomaly field (the Spawner's "Anomaly field…" button).** Scatters the checked anomalies over the ground (AI nodes) around the middle of the view: count, radius, spacing, variant. In CS and CoP it can add an anomal zone with artefacts: its artefact ways are made inside the area (shown as way points that follow the zone), and in CoP the anomalies are split into layers, one of which the game switches on. The zone's settings go into its custom data (no extra config file). Saving the scene writes the objects to spawn.part and the ways to way.part; "To the game" adds them to all.spawn with their patrol paths. CoP levels without level.spawn are exported through all.spawn.

**Spawn object properties.** A selected spawn object shows its section, name, story ID and a Custom data… button (an editor for its logic). Story ID and custom data of the level's objects are saved into spawn.part and go to the game with "To the game"; the name of the level's own objects stays (the scripts find them by it), objects placed here can be renamed. An empty story ID means none.

**Deleting lights, glows and way points.** Del works on them in an SDK scene too. Saving drops a light or glow from its part; a deleted way point leaves its way (the links around it are joined, a way with no point left goes). "To the game" rebuilds the level when lights or glows changed (their records follow the scene: moved, deleted), and rewrites the patrol paths whose points were moved or deleted (AI node and graph point under a moved point again).

**Lamps.** A selected lamp shows its range (a sphere; View → Lamps' ranges shows all of them) and in the inspector its colour, brightness, range and "Lights the static geometry". The build bakes such lamps into the lightmaps, the vertex colours and the props' light, as xrLC lights a point (cosine, attenuation, falloff to the range, shadows from the collision). Lamps of a decompiled level count as static ones: the originals lit the static geometry too. [build_params] lamp_scale in the .level scales their strength (0.62 by default, measured against SoC escape).

**Several objects at once.** Ctrl+click or Shift+click adds an object to the selection (or takes it out); the last clicked is the active one (the gizmo and the inspector are its). G / R / T and the gizmo move, turn and scale all of them about the active one; Del deletes them (one Ctrl+Z brings them back). L selects what touches the selection: the walls, roof, windows and furniture of a house are objects of their own (one per material), so L, L again gathers the house; terrain, huge pieces and trees are left out. Ctrl+D copies the selection where it stands and moves the copies with the mouse (click puts them, Esc leaves them in place); spawn objects keep their custom data and a zone its size and power (lamps, glows and way points are not copied yet). End puts the selection on the ground under it.

**Making lamps, glows, ways and restrictors.** Right-click in an SDK scene → Create: a lamp (2.5 m above the point, range 8 m, lights the static geometry), a glow (looks like the level's first glow), a way (its first point) or a space restrictor (a copy of one from the game's spawn; its size in the inspector). With a way point selected: Insert (or the menu) adds a point after it, linked from it, and it follows the mouse; select other points of the same way with Ctrl+click and then the active one: "Link" adds links from them to the active point, "Unlink" removes the links between them. The links of the selected point's way are drawn (an arrow where a link goes one way). Saving writes new lamps and glows to their parts and the changed ways to way.part; "To the game" adds them to the level (a full build for lamps and glows) and writes the changed and new patrol paths (AI node and graph point under new or moved points).

**AI brushes.** Create → "AI: grow the grid here" / "AI: take the grid out here" puts a box (green / red; its scale is its size, 10 × 4 × 10 m to start). "To the game" grows the AI grid inside a green box from the nodes next to it, over what can be walked (the SDK's rules: slope, steps, holes) - for new floors, bridges, places the level designers cut out; inside a red box it takes the nodes out (NPCs will not walk there). The cross table and the spawn objects' nodes follow. The boxes are saved with the scene (suu_ai.json next to its parts) and applied on every export.

**Graph points.** Create → Graph point makes one after a graph point the scene has (its kind of place), with no link to another level; Del deletes one. ALife moves NPCs between graph points, so a new place NPCs should come to needs one. "To the game" then builds the level's part of the game graph again as xrAI does: the cross table, edges between points whose areas touch (the walk between them; the long side of every triangle dropped), death points; edges between points that did not change keep their lengths, links to other levels are kept (one to a deleted point goes to the nearest point left). The numbers of the graph points after the level shift, and all.spawn (objects, level changers, patrol points) and the other levels' cross tables follow. Saved games of the old graph will not load.

**Sectors and portals.** A static object's sector is in the inspector: pick another one or "New sector" (with several objects selected - L gathers a house - all of them go). Portals (View → Portals) are see-through polygons between two sectors: move, turn and scale them, change their front and back sector in the inspector, delete them, make one with Create → Portal (3 × 3 m facing the camera). Saving writes sector.part and portal.part; the next "To the game" builds the level (also after a reload: suu_build.flag next to the parts says so until the build is in the game).

**Terrain and grass brush.** Right-click → "Terrain and grass brush": a panel with the brush (Terrain: raise / lower / flatten, Grass: take out / plant a model), its radius and strength; left-drag on the ground paints (Alt+drag still turns the view), the circle shows where. The terrain changes at once in the view; saving writes it into the terrain .object files (a .bak kept), makes a yellow "AI: grow again" box over the changed ground and marks the level for a build. The grass map (green points, greener = denser) is shown while the brush is on; grass strokes are kept in suu_terrain.json and played on the game's level.details on every "To the game", which also gives the grass slots over changed terrain the new ground height (or the engine would not find the ground there).

**To the game (SDK scene view)** is the one button that puts the scene into the game; it works out what is needed. Moved or deleted static objects, props and spawn objects, placed props and spawn objects are patched into the game's level (geometry, light, collision, the AI grid around them, all.spawn). New static geometry, changed lamps, or a level our builder made before: the whole level is built again (the "Build the level" below, with lightmaps and the AI grid; unsaved changes of the scene are saved first). Its ▾ menu only puts the game's own level back.

**Patching.** Puts the scene into its compiled level without xrLC: moved static objects (their
vertices in `level.geom` / `level.geomx`), props, spawn objects and placed spawn objects; collision and the AI grid
around what moved are recomputed. The light is measured again at the new place (sky and sun per vertex and
per lightmap texel; lamps stay as they were); an object that moved into another sector gets a visual of its own there. New or changed geometry from the SDK cannot
go this way - it needs xrLC. The Static objects panel lists props of levels first (by their main texture), then the
game's objects, detail models and, last, the pieces of the level's geometry; the current row shows its model.

Every export starts from the game's own files, not from what an earlier export wrote: the files written are listed in
`gamedata/suu_export.json`, and a loose file that was there before (a mod) is kept as `<file>.suu_base`. Exporting the
same scene twice gives the same files; a scene with nothing moved puts the level back as the game had it. Exports of
other levels kept in `all.spawn` / `game.graph` stay. The AI grid is rebuilt only in the cells under collision that
changed; nodes grown again where the ground did not change keep the compiler's values. The export warns when an object
stands on NPC route or job points (they may not reach them). **Back to the game's own level** (same menu)
deletes what exports wrote for this level: either everything (the game reads its archives again) or back to what lay
there before the first export (`.suu_base`, a mod's file or an older export's).

**Build the level (our xrLC)** - in the menu of the To the game button. The whole compiled level made anew from
the SDK scene: geometry (`level`, `level.geom`, `level.geomx`), props, collision (`level.cform`), sectors. It asks how
to light it:
- *With lightmaps*: surfaces that xrLC lightmaps (default, def_lmap, def_trans, def_aref with a non-vertex xrLC shader)
  get lightmap pages `lmap#N_1/_2` (charts within 45 degrees, packed into 1024x1024 pages, sky and sun traced per texel
  at the level's `light_pixel_per_meter` times the shader's density, lowered as a whole to fit 6 pages); faces too
  small for a texel or two are lit per vertex; terrain keeps its `<texture>_lm` (implicit lighting) with the base uv.
- *Vertex only*: everything per vertex - faster, coarser.
- *Rebuild the AI grid* (ticked by default): where objects moved, were added or deleted compared with the game's own level, the AI grid is grown again on the new collision, and the graph and all.spawn follow. "To the game" after a build starts from the game's level and would undo the build - it warns.
Static lamps are not baked yet, no LODs. Portals, dynamic lights and glows come from the previous compiled level.
`level.ai`, the graph and the spawn are left as they are.
