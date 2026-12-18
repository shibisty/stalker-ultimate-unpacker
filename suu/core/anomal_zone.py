"""CS / CoP anomaly zones: a space restrictor with an [anomal_zone] section in its custom data (or a cfg = file of the
game's configs with it), read as the games' bind_anomaly_zone.script reads it.

CS: one set - artefacts, artefact_count, artefact_ways (patrol paths the artefacts fly along).
CoP: layers_count; [layer_N] has mines_section (a section that lists the zone's anomalies, one name per line, ;
commented out ones skipped), field_name (anomaly fields switched on with the layer), artefact_ways, artefacts ...; the
[anomal_zone] values are the defaults of every layer. One layer is picked at random by the game."""
import re


def parse_ini(text):
    """An .ltx text -> {section: [(key, value or None)]} with [a]:b,c inheritance merged; bare lines (names) kept."""
    secs, parents, order = {}, {}, []
    cur = None
    for raw in text.replace("\r", "").split("\n"):
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^\[([^\]]+)\]\s*(?::\s*(.*))?$", line)
        if m:
            cur = m.group(1).strip().lower()
            secs.setdefault(cur, [])
            parents[cur] = [p.strip().lower() for p in (m.group(2) or "").split(",") if p.strip()]
            order.append(cur)
            continue
        if cur is None:
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            secs[cur].append((k.strip().lower(), v.strip()))
        else:
            secs[cur].append((line.strip(), None))

    def full(s, depth=0):
        out = []
        for p in parents.get(s, []) if depth < 16 else []:
            out += full(p, depth + 1)
        return out + secs.get(s, [])
    return {s: full(s) for s in order}


def _get(ini, sect, key, default=None):
    for k, v in reversed(ini.get(sect, [])):
        if k == key and v is not None:
            return v
    return default


def _names(v):
    return [x.strip() for x in (v or "").split(",") if x.strip()]


def custom_data(spawndata):
    """The custom data text of a spawn object from its [*_spawndata] keys (the quoted string that holds a section)."""
    for k, v in spawndata.items():
        if k.isdigit() and v.startswith('"') and "[" in v:
            return v.strip('"').replace("\\n", "\n").replace("\\r", "")
    return ""


def load(custom, read_config):
    """custom: the zone's custom data text; read_config(path under configs/) -> text or None.
    -> {"layers": [{"name", "mines", "fields", "ways", "artefacts"}], "artefacts", "ways", "cfg"} or None"""
    ini = parse_ini(custom or "")
    cfg = _get(ini, "anomal_zone", "cfg")
    if cfg:
        text = read_config(cfg.replace("\\", "/"))
        if text is None:
            return {"layers": [], "artefacts": [], "ways": [], "cfg": cfg, "missing": True}
        ini = parse_ini(text)
    if "anomal_zone" not in ini:
        return None
    arts = _names(_get(ini, "anomal_zone", "artefacts"))
    ways = _names(_get(ini, "anomal_zone", "artefact_ways"))
    fields = _names(_get(ini, "anomal_zone", "field_name"))
    n = int(float(_get(ini, "anomal_zone", "layers_count", "0") or 0))
    layers = []
    for i in range(1, n + 1):
        s = f"layer_{i}"
        mines_sect = (_get(ini, s, "mines_section") or "").lower()
        mines = [k for k, v in ini.get(mines_sect, []) if v is None]
        layers.append({"name": s, "mines": mines, "fields": _names(_get(ini, s, "field_name")) or fields,
                       "ways": _names(_get(ini, s, "artefact_ways")) or ways,
                       "artefacts": _names(_get(ini, s, "artefacts")) or arts})
    return {"layers": layers, "artefacts": arts, "ways": ways, "cfg": cfg or "", "fields": fields}


# ---- making one (the anomaly field tool)
def make_custom(game, ways, artefacts, layers=None, max_artefacts=3):
    """The [anomal_zone] custom data of a new zone, inline (no cfg file needed: the binder reads the spawn ini).
    game: "cs" / "cop"; ways: artefact way names; artefacts: sections; layers (CoP, 2 or more): [[anomaly names]]."""
    lines = ["[anomal_zone]"]
    if game == "cop" and layers and len(layers) > 1:
        lines.append(f"layers_count = {len(layers)}")
    lines += [f"artefacts = {', '.join(artefacts)}", f"artefact_ways = {', '.join(ways)}",
              f"max_artefacts = {int(max_artefacts)}", "respawn_tries = 2"]
    if game == "cop":
        lines.append("coeff = " + ", ".join("1" for _ in artefacts))
        if layers and len(layers) > 1:
            for i, names in enumerate(layers, 1):
                lines += ["", f"[layer_{i}]", f"mines_section = mines_layer_{i}"]
            for i, names in enumerate(layers, 1):
                lines += ["", f"[mines_layer_{i}]"] + list(names)
    return "\n".join(lines) + "\n"


def scatter(P, center, radius, count, spacing, seed=0, avoid=()):
    """Places for count anomalies: AI node positions P (n x 3) within radius of center (xz, and not far above or
    below), at least spacing apart and from the points in avoid. -> [(position, node)]"""
    import numpy as np
    c = np.asarray(center, np.float64)
    d = np.hypot(P[:, 0] - c[0], P[:, 2] - c[2])
    near = np.nonzero((d <= radius) & (np.abs(P[:, 1] - c[1]) <= max(radius, 5.0)))[0]
    rng = np.random.default_rng(seed)
    rng.shuffle(near)
    taken = [np.asarray(a, np.float64) for a in avoid]
    out = []
    for n in near:
        p = P[n].astype(np.float64)
        if any(np.hypot(*(p - q)[[0, 2]]) < spacing for q in taken):
            continue
        out.append((p, int(n)))
        taken.append(p)
        if len(out) >= count:
            break
    return out


def artefact_ways(P, center, radius, count, seed=0, points=6, step=3.0):
    """count closed artefact ways inside the area: points on AI nodes, about step apart, wandering between the
    anomalies (an artefact flies along one). -> [[(position, node)]]"""
    import numpy as np
    c = np.asarray(center, np.float64)
    d = np.hypot(P[:, 0] - c[0], P[:, 2] - c[2])
    near = np.nonzero((d <= radius * 0.9) & (np.abs(P[:, 1] - c[1]) <= max(radius, 5.0)))[0]
    if not len(near):
        return []
    rng = np.random.default_rng(seed)
    Q = P[near].astype(np.float64)
    out = []
    for _w in range(count):
        cur = int(rng.integers(len(near)))
        way = [cur]
        for _i in range(points - 1):
            dist = np.hypot(Q[:, 0] - Q[cur, 0], Q[:, 2] - Q[cur, 2])
            ring = np.nonzero((dist >= step * 0.7) & (dist <= step * 1.6))[0]
            ring = [j for j in ring if all(np.hypot(*(Q[j] - Q[k])[[0, 2]]) >= step * 0.6 for k in way)]
            if not ring:
                break
            cur = int(ring[int(rng.integers(len(ring)))])
            way.append(cur)
        out.append([(Q[k] + [0.0, 0.3, 0.0], int(near[k])) for k in way])
    return out


def way_path(name, pts, ct=None):
    """Points from artefact_ways() -> a patrol path for spawner.set_patrol_paths (a loop)."""
    n = len(pts)
    g = lambda node: int(ct.cells["g"][node]) if ct is not None and 0 <= node < len(ct.cells) else 0xFFFF  # noqa: E731
    return {"name": name, "points": [(f"wp{i:02d}", tuple(map(float, p)), 0, node, g(node)) for i, (p, node) in enumerate(pts)],
            "edges": [(i, (i + 1) % n, 1.0) for i in range(n)] if n > 1 else []}
