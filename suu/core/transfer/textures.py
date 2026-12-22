"""Textures of a carried level, for every plugin: the DDS files into gamedata/textures/<folder>/..., X-Ray bump
pairs (<name>_bump, <name>_bump#) from the game's normal maps, and their lines in textures.ltx [specification]
(as the game's own textures have them)."""
import os
import re

import numpy as np

from . import placeholder_dds

BUMP_MAX = 1024              # bumps larger than this are halved down to it
GLOSS = 24                   # X-Ray's gloss (bump red) where the game has no specular map (SoC's own: 20-50)


def _fit(img, size):
    while max(img.shape[:2]) > size:
        a = img.astype(np.uint16)
        a = (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) // 4 if min(a.shape[:2]) > 1 else a[::2, ::2]
        img = a.astype(np.uint8)
    return img


def bump(normal, specular=None):
    """the game's normal map (RGB = x y z, A = height) and specular map -> X-Ray's (bump, bump#) DDS:
    bump = gloss, z, y, x (R2 reads normal = bump.wzy, gloss = bump.x), bump# = the DXT error of x y z (+0.5) and
    the height (R2: Ne = bump.wzy + bump#.xyz - 1)"""
    from .. import dds as dds_mod, dxt
    n = _fit(np.ascontiguousarray(normal, np.uint8), BUMP_MAX)
    h, w = n.shape[:2]
    if specular is not None:
        s = np.asarray(specular, np.float32)
        yi = (np.arange(h) * s.shape[0] // h)
        xi = (np.arange(w) * s.shape[1] // w)
        lum = s[yi][:, xi, :3].mean(-1)
        gloss = np.clip(lum * 0.3, 4, 255).astype(np.uint8)
    else:
        gloss = np.full((h, w), GLOSS, np.uint8)
    b = np.stack([gloss, n[..., 2], n[..., 1], n[..., 0]], -1)
    data = dxt.dds_dxt5(b)
    _w, _h, px, _i = dds_mod.decode(data)
    dec = np.frombuffer(px, np.uint8).reshape(h, w, 4).astype(np.int16)
    err = b.astype(np.int16) - dec
    e = np.empty((h, w, 4), np.uint8)
    e[..., 0] = np.clip(128 + err[..., 3], 0, 255)          # x (bump.w)
    e[..., 1] = np.clip(128 + err[..., 2], 0, 255)          # y (bump.z)
    e[..., 2] = np.clip(128 + err[..., 1], 0, 255)          # z (bump.y)
    e[..., 3] = n[..., 3]                                   # height
    return data, dxt.dds_dxt5(e)


def spec_lines(text, lines):
    """textures.ltx with lines {texture: value} put into [specification] (earlier ones of ours replaced)"""
    return section_lines(text, "specification", lines)


def section_lines(text, section, lines):
    """textures.ltx with lines {texture: value} put into [<section>] (earlier ones of ours replaced)"""
    out, in_spec, done = [], False, False
    keys = {k.lower() for k in lines}
    for ln in text.splitlines():
        st = ln.strip()
        if st.startswith("["):
            if in_spec and not done:
                out += [f"\t{k:<40} = {v}" for k, v in lines.items()]
                done = True
            in_spec = st.lower() == f"[{section}]"
        elif in_spec and st.split("=", 1)[0].strip().lower() in keys:
            continue
        out.append(ln)
    if not done:
        if not in_spec:
            out.append(f"[{section}]")
        out += [f"\t{k:<40} = {v}" for k, v in lines.items()]
    return "\r\n".join(out) + "\r\n"


class TextureSink:
    """dds(t) -> DDS bytes or None, image(t) -> (h, w, 4) RGBA or None, name(t) -> the X-Ray texture name
    "<folder>\\..." of a texture path t ("a/b/c"). use(t, mat) with mat {"normal", "specular"} (texture paths) asks
    for a bump too; write(game_read) writes everything."""

    def __init__(self, out_gamedata, folder, dds, image, name, reuse=None):
        """reuse(t) -> True: a texture that is costly to make (a blend) and stays the same once made: an existing
        file is kept"""
        self.out, self.folder, self.dds, self.image, self.name = out_gamedata, folder, dds, image, name
        self.reuse = reuse
        self.uses, self.done, self.missing, self.normals = set(), {}, set(), {}
        self.bumps = 0

    def use(self, t, mat=None):
        if t:
            self.uses.add(t)
            if mat is not None and mat.get("normal") and t not in self.normals:
                self.normals[t] = (mat["normal"], mat.get("specular") or "")

    def _path(self, t, suffix=""):
        return os.path.join(self.out, "textures", self.folder, *t.split("/")) + suffix + ".dds"

    def write(self, game_read=None):
        for t in sorted(self.uses):
            p = self._path(t)
            if self.reuse is not None and self.reuse(t) and os.path.isfile(p):
                self.done[t] = True
                continue
            data = self.dds(t)
            self.done[t] = data is not None
            if data is None:
                self.missing.add(t)
                data = placeholder_dds()
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(data)
        lines = {}
        for t, (nrm, spec) in sorted(self.normals.items()):
            if not self.done.get(t):
                continue
            # the bump is named after its normal map: textures sharing one (a blend and its sources) share the bump
            bstem = re.sub(r"^#\w+:", "", nrm)
            pb, px = self._path(bstem, "_bump"), self._path(bstem, "_bump#")
            if not (os.path.isfile(pb) and os.path.isfile(px)):       # textures shared by levels: made once
                n = self.image(nrm)
                if n is None:
                    continue
                try:
                    b, e = bump(n, self.image(spec) if spec else None)
                except (ValueError, IndexError):
                    continue
                os.makedirs(os.path.dirname(pb), exist_ok=True)
                with open(pb, "wb") as f:
                    f.write(b)
                with open(px, "wb") as f:
                    f.write(e)
            lines[self.name(t)] = self.name(bstem) + "_bump"
        self.bumps = len(set(lines.values()))
        if lines and game_read is not None:
            text = (game_read("textures/textures.ltx") or b"").decode("cp1251", "replace")
            mats = re.findall(r"bump_mode\[use:[^\]]*\],\s*material\[([0-9.]+)\]", text)
            mat = max(set(mats), key=mats.count) if mats else "0.50"        # the game's usual one
            new = spec_lines(text, {k: f"bump_mode[use:{v}], material[{mat}]" for k, v in lines.items()})
            p = os.path.join(self.out, "textures", "textures.ltx")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(new.encode("cp1251", "replace"))
