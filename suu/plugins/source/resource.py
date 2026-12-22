"""Source 2 compiled resources (*_c): header version 12, blocks (RERL, DATA, MDAT, MBUF, CTRL...), KV3 data,
external references. After gmvjs source2 resource.ts (ValveResourceFormat)."""
import struct

from . import kv3


class ResourceError(ValueError):
    pass


class Resource:
    def __init__(self, data):
        self.u = u = bytes(data)
        if len(u) < 16:
            raise ResourceError("not a Source 2 resource")
        hv, self.version, boff, count = struct.unpack_from("<HHII", u, 4)
        if hv != 12 or count > 64:
            raise ResourceError(f"not a Source 2 resource (header {hv})")
        self.blocks = []
        for i in range(count):
            o = 8 + boff + i * 12
            if o + 12 > len(u):
                break
            t = u[o:o + 4].decode("latin1")
            ro, size = struct.unpack_from("<II", u, o + 4)
            self.blocks.append((t, o + 4 + ro, size))
        self._kv = {}
        self.refs = []
        rb = self.block("RERL")
        if rb is not None and rb[2] >= 8:
            base = rb[1] + struct.unpack_from("<I", u, rb[1])[0]
            n = struct.unpack_from("<I", u, rb[1] + 4)[0]
            for i in range(n):
                e = base + i * 16
                if e + 16 > len(u):
                    break
                so = e + 8 + struct.unpack_from("<I", u, e + 8)[0]
                end = u.find(b"\0", so)
                self.refs.append(u[so:end].decode("utf-8", "replace"))

    def block(self, t):
        return next((b for b in self.blocks if b[0] == t), None)

    def index(self, t):
        return next((i for i, b in enumerate(self.blocks) if b[0] == t), -1)

    def kv_at(self, i):
        if i in self._kv:
            return self._kv[i]
        v = None
        if 0 <= i < len(self.blocks):
            _t, o, size = self.blocks[i]
            if size >= 4 and kv3.is_kv3(self.u, o):
                v = kv3.read(self.u, o, o + size)
        self._kv[i] = v
        return v

    def kv(self, t="DATA"):
        i = self.index(t)
        return None if i < 0 else self.kv_at(i)

    def data(self, i):
        _t, o, size = self.blocks[i]
        return self.u[o:o + size]


def obj(v):
    return v if isinstance(v, dict) else None


def arr(v):
    if isinstance(v, list):
        return v
    if v is not None and hasattr(v, "tolist") and getattr(v, "ndim", 0) == 1:
        return v.tolist()
    return []


def num(v, d=0):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return v
    return d


def nums(v):
    if v is None:
        return []
    if hasattr(v, "tolist"):
        return [float(x) for x in v.tolist()]
    if isinstance(v, list):
        return [float(num(x)) for x in v]
    return []


def string(v, d=""):
    if isinstance(v, str):
        return v
    if isinstance(v, (bytes, bytearray)):
        return bytes(v).split(b"\0", 1)[0].decode("utf-8", "replace")
    return d
