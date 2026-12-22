"""Source materials (.vmt, KeyValues): the shader, $basetexture, $bumpmap, $alphatest / $translucent, "patch"
materials (include + insert). After gmvjs source1 vmt.ts."""
import re

KV_RE = re.compile(r'"([^"]*)"|([^\s"{}]+)|(\{)|(\})')


def parse(text):
    """-> (shader lower, {key lower: value}) - nested blocks flattened (insert/replace of patch materials merged,
    proxies and fallbacks skipped)"""
    text = re.sub(r"//[^\r\n]*", "", text.lstrip("\ufeff"))
    toks = [m.group(1) if m.group(1) is not None else m.group(2) if m.group(2) is not None else
            ("{" if m.group(3) else "}") for m in KV_RE.finditer(text)]
    if not toks:
        return "", {}
    shader = toks[0].lower()
    out, depth, i, skip = {}, 0, 1, 0
    block = []
    while i < len(toks):
        t = toks[i]
        if t == "{":
            depth += 1
            i += 1
            continue
        if t == "}":
            depth -= 1
            if block:
                block.pop()
            i += 1
            continue
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if nxt == "{":
            block.append(t.lower())
            i += 1
            continue
        if nxt is None:
            break
        inside = [b for b in block if b not in ("insert", "replace")]
        if not inside or depth <= 1 and not inside:
            out.setdefault(t.lower(), nxt)
        elif shader == "patch" and depth == 2 and block[-1] in ("insert", "replace"):
            out[t.lower()] = nxt
        i += 2
    del skip
    return shader, out


def stem(p):
    """"Models\\\\X\\\\Y.vmt" -> "models/x/y" (no materials/, no extension)"""
    p = p.replace("\\", "/").lower().lstrip("/")
    p = re.sub(r"^materials/", "", p)
    return re.sub(r"\.(vmt|vtf)$", "", p)


def on(kv, key):
    v = (kv.get(key) or "").strip()
    return bool(v) and v not in ("0", "0.0")
