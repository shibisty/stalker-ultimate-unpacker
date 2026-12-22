"""Unversioned property serialization (cooked UE5): a header of fragments (skip / value counts, zero mask) gives the
indices of serialized properties in the class schema; values follow without tags. Structs with a native serializer
(vectors, colors, GUIDs...) are stored raw; other structs nest another header. A port of gmvjs props.ts.
Values: None, bool, int, float, str, Ref (an object reference), {"soft": path}, list, dict (props), bytes."""
import struct


class PropsError(ValueError):
    pass


def _fail(what):
    raise PropsError(f"свойства UE5: {what}")


class Ref:
    """FPackageIndex: > 0 export index + 1, < 0 import index - 1, 0 null"""
    __slots__ = ("ref",)

    def __init__(self, ref):
        self.ref = ref

    def __repr__(self):
        return f"Ref({self.ref})"


class Reader:
    __slots__ = ("u", "p", "end", "names")

    def __init__(self, u, p, end, names):
        self.u, self.p, self.end, self.names = u, p, end, names

    def need(self, n):
        if self.p + n > self.end:
            _fail(f"выход за конец объекта (+{n})")
        p = self.p
        self.p += n
        return p

    def _s(self, fmt, n):
        return struct.unpack_from(fmt, self.u, self.need(n))[0]

    def u8(self):
        return self.u[self.need(1)]

    def u16(self):
        return self._s("<H", 2)

    def i16(self):
        return self._s("<h", 2)

    def u32(self):
        return self._s("<I", 4)

    def i32(self):
        return self._s("<i", 4)

    def i64(self):
        return self._s("<q", 8)

    def u64(self):
        return self._s("<Q", 8)

    def f32(self):
        return self._s("<f", 4)

    def f64(self):
        return self._s("<d", 8)

    def bool32(self):
        v = self.u32()
        if v > 1:
            _fail(f"bool {v}")
        return v == 1

    def bytes(self, n):
        if n < 0:
            _fail(f"длина {n}")
        p = self.need(n)
        return self.u[p:p + n]

    def fstring(self):
        n = self.i32()
        if n == 0:
            return ""
        if n > 0:
            if n > 1 << 20:
                _fail(f"длина строки {n}")
            return bytes(self.bytes(n)[:-1]).decode("latin1")
        m = -n
        if m > 1 << 20:
            _fail(f"длина строки {n}")
        return bytes(self.bytes(m * 2)[:-2]).decode("utf-16-le", "replace")

    def fname(self):
        i, n = self.u32(), self.u32()
        if i >= len(self.names):
            _fail(f"индекс имени {i}")
        s = self.names[i]
        return f"{s}_{n - 1}" if n else s

    def guid(self):
        return bytes(self.bytes(16)).hex()


def _vec(n, f):
    fmt = {"f32": ("<%df" % n, 4), "f64": ("<%dd" % n, 8), "i32": ("<%di" % n, 4)}[f]
    return lambda r: list(struct.unpack_from(fmt[0], r.u, r.need(n * fmt[1])))


def _skip_array(r, size):
    n = r.i32()
    if n < 0 or n * size > r.end - r.p:
        _fail(f"массив {n}×{size}")
    r.bytes(n * size)
    return n


def _sampler(r):
    n = _skip_array(r, 4)
    _skip_array(r, 4)
    r.f32()
    return n


def _per_platform(f):
    def g(r):
        cooked = r.bool32()
        d = f(r)
        if not cooked:
            _fail("PerPlatform не cooked")
        return {"Default": d}
    return g


def _per_quality(f):
    def g(r):
        r.bool32()
        d = f(r)
        n = r.i32()
        m = {}
        for _ in range(n):
            k = r.i32()
            m[str(k)] = f(r)
        return {"Default": d, "PerQuality": m}
    return g


def _box(v):
    return lambda r: {"Min": v(r), "Max": v(r), "IsValid": r.u8() != 0}


def _soft(r):
    pkg, asset, sub = r.fname(), r.fname(), r.fstring()
    path = "" if pkg == "None" else pkg if asset == "None" else f"{pkg}.{asset}"
    return {"soft": path, "sub": sub} if sub else {"soft": path}


def _color(r):
    b, g, rr, a = r.bytes(4)
    return [rr, g, b, a]


NATIVE = {
    "Vector": _vec(3, "f64"), "Vector3d": _vec(3, "f64"), "Vector3f": _vec(3, "f32"), "Vector2D": _vec(2, "f64"),
    "Vector2f": _vec(2, "f32"), "Vector4": _vec(4, "f64"), "Vector4d": _vec(4, "f64"), "Vector4f": _vec(4, "f32"),
    "Rotator": _vec(3, "f64"), "Rotator3d": _vec(3, "f64"), "Rotator3f": _vec(3, "f32"), "Quat": _vec(4, "f64"),
    "Quat4d": _vec(4, "f64"), "Quat4f": _vec(4, "f32"), "Plane": _vec(4, "f64"), "Plane4d": _vec(4, "f64"),
    "Plane4f": _vec(4, "f32"), "Vector_NetQuantize": _vec(3, "f64"), "Vector_NetQuantize10": _vec(3, "f64"),
    "Vector_NetQuantize100": _vec(3, "f64"), "Vector_NetQuantizeNormal": _vec(3, "f64"),
    "IntPoint": _vec(2, "i32"), "IntVector": _vec(3, "i32"), "IntVector2": _vec(2, "i32"), "IntVector4": _vec(4, "i32"),
    "UintVector4": _vec(4, "i32"),
    "Box": _box(_vec(3, "f64")), "Box3d": _box(_vec(3, "f64")), "Box3f": _box(_vec(3, "f32")),
    "Box2D": _box(_vec(2, "f64")), "Box2f": _box(_vec(2, "f32")),
    "Color": _color, "LinearColor": _vec(4, "f32"), "Guid": lambda r: r.guid(),
    "DateTime": lambda r: r.i64(), "Timespan": lambda r: r.i64(), "FrameNumber": lambda r: r.i32(),
    "SoftObjectPath": _soft, "SoftClassPath": _soft,
    "PerPlatformInt": _per_platform(lambda r: r.i32()), "PerPlatformFloat": _per_platform(lambda r: r.f32()),
    "PerPlatformBool": _per_platform(lambda r: r.bool32()),
    "PerPlatformFrameRate": _per_platform(lambda r: [r.i32(), r.i32()]),
    "PerQualityLevelInt": _per_quality(lambda r: r.i32()), "PerQualityLevelFloat": _per_quality(lambda r: r.f32()),
    "GameplayTagContainer": lambda r: [r.fname() for _ in range(r.i32())],
    "DeprecateSlateVector2D": _vec(2, "f32"), "NavAgentSelector": lambda r: r.u32(), "SmartName": lambda r: r.fname(),
    "RichCurveKey": lambda r: dict(zip(("InterpMode", "TangentMode", "TangentWeightMode"), r.bytes(3)),
                                   **dict(zip(("Time", "Value", "ArriveTangent", "ArriveTangentWeight", "LeaveTangent",
                                               "LeaveTangentWeight"), struct.unpack_from("<6f", r.u, r.need(24))))),
    "SimpleCurveKey": lambda r: {"Time": r.f32(), "Value": r.f32()},
    "SkeletalMeshSamplingLODBuiltData": lambda r: {"Triangles": _sampler(r)},
    "SkeletalMeshSamplingRegionBuiltData": lambda r: {"Triangles": _skip_array(r, 4), "Bones": _skip_array(r, 4),
                                                      "Samples": _sampler(r), "Vertices": _skip_array(r, 4)},
}


def _baked_foliage(r, pr, props):
    n = r.u32()
    if n > 4096:
        _fail(f"подкомпонентов листвы {n}")
    subs = []
    for _ in range(n):
        m = r.i32()
        if m < 0 or m > 4096:
            _fail(f"подкомпонентов листвы {m}")
        subs.append([pr.read(r, "SubcomponentBakedFoliage") for _k in range(m)])
    props["Subcomponents"] = subs


STRUCT_TAIL = {"HISMOrISMBakedFoliage": _baked_foliage}


class PropsReader:
    def __init__(self, schema):
        self.schema = schema

    def read(self, r, cls):
        """the unversioned properties of an object of class (or struct) cls -> dict"""
        if cls not in self.schema.structs:
            _fail(f"нет класса {cls} в схеме")
        props = self.schema.props(cls)
        frags = []
        zero_bits = 0
        while True:
            v = r.u16()
            f = (v & 0x7F, (v & 0x80) != 0, v >> 9)
            frags.append(f)
            if f[1]:
                zero_bits += f[2]
            if v & 0x100:
                break
        mask = None
        if zero_bits > 0:
            mask = r.bytes(1 if zero_bits <= 8 else 2 if zero_bits <= 16 else (zero_bits + 31) // 32 * 4)
        out = {}
        idx = bit = 0
        for skip, zeroes, n in frags:
            idx += skip
            for _k in range(n):
                if idx >= len(props):
                    _fail(f"индекс свойства {idx} вне класса {cls} ({len(props)})")
                prop = props[idx]
                zero = False
                if zeroes:
                    zero = (mask[bit >> 3] >> (bit & 7)) & 1 == 1
                    bit += 1
                val = self.zero(prop[2]) if zero else self.value(r, prop[2])
                if prop[1] == 1:
                    out[prop[0]] = val
                else:
                    first = idx
                    while first > 0 and props[first - 1] is prop:
                        first -= 1
                    arr = out.setdefault(prop[0], [None] * prop[1])
                    arr[idx - first] = val
                idx += 1
        return out

    def zero(self, t):
        k = t[0]
        if k == "Bool":
            return False
        if k == "Str":
            return ""
        if k == "Name":
            return "None"
        if k in ("Array", "Set"):
            return []
        if k == "Map":
            return {}
        if k in ("Object", "Interface", "WeakObject"):
            return Ref(0)
        if k == "Struct":
            return {}
        if k == "Optional":
            return None
        if k == "Enum":
            return self.enum_value(t[2], 0)
        return 0

    def enum_value(self, e, v):
        n = self.schema.enum_name(e, v)
        return n if n is not None else v

    def value(self, r, t):
        k = t[0]
        if k == "Bool":
            return r.u8() != 0
        if k == "Byte":
            return r.u8()
        if k == "Int8":
            v = r.u8()
            return v - 256 if v > 127 else v
        if k == "Int16":
            return r.i16()
        if k == "UInt16":
            return r.u16()
        if k == "Int":
            return r.i32()
        if k == "UInt32":
            return r.u32()
        if k == "Int64":
            return r.i64()
        if k == "UInt64":
            return r.u64()
        if k == "Float":
            return r.f32()
        if k == "Double":
            return r.f64()
        if k == "Name":
            return r.fname()
        if k == "Str":
            return r.fstring()
        if k == "Text":
            return self.text(r)
        if k in ("Object", "Interface", "WeakObject"):
            return Ref(r.i32())
        if k == "LazyObject":
            return r.guid()
        if k == "SoftObject":
            return _soft(r)
        if k == "Delegate":
            return {"object": Ref(r.i32()), "func": r.fname()}
        if k == "MulticastDelegate":
            return [{"object": Ref(r.i32()), "func": r.fname()} for _ in range(r.i32())]
        if k == "FieldPath":
            n = r.i32()
            path = [r.fname() for _ in range(n)]
            return {"path": path, "owner": Ref(r.i32())}
        if k == "Enum":
            v = r.u8() if t[1][0] == "Byte" else self.value(r, t[1])
            return self.enum_value(t[2], v)
        if k == "Struct":
            return self.struct(r, t[1])
        if k == "Array":
            n = r.i32()
            if n < 0 or n > r.end - r.p:
                _fail(f"размер массива {n}")
            if t[1][0] == "Byte":
                return bytes(r.bytes(n))
            return [self.value(r, t[1]) for _ in range(n)]
        if k == "Set":
            for _ in range(r.i32()):
                self.value(r, t[1])
            n = r.i32()
            if n < 0 or n > r.end - r.p:
                _fail(f"размер множества {n}")
            return [self.value(r, t[1]) for _ in range(n)]
        if k == "Map":
            for _ in range(r.i32()):
                self.value(r, t[1])
            n = r.i32()
            if n < 0 or n > r.end - r.p:
                _fail(f"размер словаря {n}")
            m = {}
            for _ in range(n):
                key = self.value(r, t[1])
                m[_hashable(key)] = self.value(r, t[2])
            return m
        if k == "Optional":
            return self.value(r, t[1]) if r.bool32() else None
        _fail(f"тип {k}")

    def struct(self, r, name):
        n = NATIVE.get(name)
        if n:
            return n(r)
        props = self.read(r, name)
        tail = STRUCT_TAIL.get(name)
        if tail:
            tail(r, self, props)
        return props

    def text(self, r):
        r.u32()
        kind = r.u8()
        kind = kind - 256 if kind > 127 else kind
        if kind == -1:
            return r.fstring() if r.bool32() else ""
        if kind == 0:
            r.fstring()
            r.fstring()
            return r.fstring()
        if kind == 11:
            table = r.fname()
            return f"{table}:{r.fstring()}"
        _fail(f"FText тип {kind}")


def _hashable(v):
    if isinstance(v, list):
        return tuple(_hashable(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, _hashable(x)) for k, x in v.items()))
    if isinstance(v, Ref):
        return ("ref", v.ref)
    return v
