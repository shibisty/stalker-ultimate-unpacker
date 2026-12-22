"""Class schema of an Unreal Engine game (what a .usmap holds): structs with their properties in serialization
order, and enums - needed for unversioned properties. The schema of S.T.A.L.K.E.R. 2 ships beside this module
(stalker2.schema: the gmvjs compact form "GMVS" v1, zlib; made by gmvjs tools/ue-schema.ts from
Stalker2-Win64-Shipping.exe, sha256 below). A port of gmvjs schema.ts / schema-pack.ts.
A type is a tuple: (tag,) | ("Enum", inner, enum) | ("Struct", name) | ("Array"/"Set"/"Optional", inner) |
("Map", key, value)."""
import os
import zlib

TAGS = ["Byte", "Bool", "Int", "Float", "Object", "Name", "Delegate", "Double", "Array", "Struct", "Str", "Text",
        "Interface", "MulticastDelegate", "WeakObject", "LazyObject", "SoftObject", "UInt64", "UInt32", "UInt16",
        "Int64", "Int16", "Int8", "Map", "Set", "Enum", "FieldPath", "Optional"]
STALKER2_EXE_SHA256 = "eb9cfcf89490ccbda067e95d9d0df43de572413a84374031d6b9667a66d5447f"


class SchemaError(ValueError):
    pass


class Schema:
    def __init__(self, structs, enums):
        self.structs = structs        # name -> (super or None, [(prop name, dim, type)])
        self.enums = enums            # name -> (names, values)
        self._flat = {}

    def props(self, name):
        """properties of a struct with its parents in unversioned order (own first), each repeated dim times"""
        f = self._flat.get(name)
        if f is None:
            f = []
            st, seen = self.structs.get(name), 0
            while st is not None and seen < 64:
                for p in st[1]:
                    f.extend([p] * p[1])
                st = self.structs.get(st[0]) if st[0] else None
                seen += 1
            self._flat[name] = f
        return f

    def enum_name(self, e, v):
        x = self.enums.get(e)
        if not x:
            return None
        try:
            return x[0][x[1].index(v)]
        except ValueError:
            return None


def decode(b):
    b = bytes(b)
    if b[:4] != b"GMVS":
        raise SchemaError("схема: неверная сигнатура")
    if b[4] != 1:
        raise SchemaError(f"схема: версия {b[4]}")
    p = 5

    def v():
        nonlocal p
        n, m = 0, 1
        while True:
            c = b[p]
            p += 1
            n += (c & 0x7F) * m
            m *= 128
            if not c & 0x80:
                return n

    def z():
        n = v()
        return -(n + 1) // 2 if n % 2 else n // 2
    strings = []
    for _ in range(v()):
        n = v()
        strings.append(b[p:p + n].decode("latin1"))
        p += n

    def S():
        return strings[v()]

    def typ():
        nonlocal p
        t = TAGS[b[p]]
        p += 1
        if t == "Enum":
            inner = typ()
            return ("Enum", inner, S())
        if t == "Struct":
            return ("Struct", S())
        if t in ("Array", "Set", "Optional"):
            return (t, typ())
        if t == "Map":
            k = typ()
            return ("Map", k, typ())
        return (t,)
    enums = {}
    for _ in range(v()):
        name, n = S(), v()
        names, values = [], []
        for _k in range(n):
            names.append(S())
            values.append(z())
        enums[name] = (names, values)
    structs = {}
    for _ in range(v()):
        name, sup, n = S(), v(), v()
        props = []
        for _k in range(n):
            pn, dim = S(), v()
            props.append((pn, dim, typ()))
        structs[name] = (strings[sup - 1] if sup else None, props)
    return Schema(structs, enums)


_cache = {}


def stalker2():
    if "stalker2" not in _cache:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stalker2.schema"), "rb") as f:
            _cache["stalker2"] = decode(zlib.decompress(f.read()))
    return _cache["stalker2"]
