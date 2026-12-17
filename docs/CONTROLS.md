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
The cube in the corner picks a side; a click on the view's name switches perspective.

## Editing objects

| Action | How |
|---|---|
| Select an object | click in 3D or in the Scene list |
| Deselect | Esc |
| Move / rotate / scale | G / R / T, then move the mouse |
| Lock to an axis | X / Y / Z while editing |
| Apply / cancel | click or Enter / Esc |
| Undo the last | Ctrl+Z |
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

**Spawner** - what the game can spawn: weapons, items, anomalies, physics objects by model. A new object is copied
from an object of the same section in the game's `all.spawn` (own name and place, no story id, no logic). On a
compiled level the export appends it to `all.spawn` and `level.spawn` with the AI node and graph point under it; in an
SDK scene the save appends it to `spawn.part`. **Static objects** (SDK scenes only) - `rawdata/objects`, saved into
`scene_object.part`. Placed objects are kept in the game's save until exported / saved.

**From the SDK scene to the compiled level.** Spawn objects placed in the SDK scene (saved into `spawn.part` or not)
show on the compiled level too: switch the view to Compiled and press Export - they are appended to `all.spawn` and
`level.spawn`. Static objects cannot go this way: they need the level rebuilt (xrLC).

**To the game (SDK scene view).** Puts the scene into its compiled level without xrLC: moved static objects (their
vertices in `level.geom` / `level.geomx`), props, spawn objects and placed spawn objects; collision and the AI grid
around what moved are recomputed. The light stays baked from the old place. New or changed geometry from the SDK cannot
go this way - it needs xrLC. The Static objects panel lists props of levels first (by their main texture), then the
game's objects, detail models and, last, the pieces of the level's geometry; the current row shows its model.
