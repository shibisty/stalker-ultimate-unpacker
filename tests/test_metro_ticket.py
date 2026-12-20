"""Tickets to the brought levels: the script, the ltx merge, the patches of system.ltx and bind_stalker.script."""
import pytest

from suu.core.transfer import ticket as mt


def test_patches_once():
    sysl = b'#include "a.ltx"\r\n#include "b.ltx"\r\n[x]\r\n'
    p = mt.patch_system_ltx(sysl)
    assert p == b'#include "a.ltx"\r\n#include "b.ltx"\r\n[x]\r\n#include "misc\\suu_metro.ltx"\r\n'
    assert mt.patch_system_ltx(p) is None
    bs = (b"function actor_binder:on_item_drop (obj)\r\n    level_tasks.proceed(self.object)\r\nend\r\n"
          b"function actor_binder:update(delta)\r\n\tobject_binder.update(self, delta)\r\nend\r\n")
    out = mt.patch_bind_stalker(bs).decode()
    assert "on_item_drop (obj)\r\n\tsuu_metro.on_drop(obj)" in out and "update(delta)\r\n\tsuu_metro.update()" in out
    assert mt.patch_bind_stalker(out.encode()) is None
    with pytest.raises(mt.TicketError):
        mt.patch_bind_stalker(b"function foo() end")


def test_tickets_merge():
    a = mt.tickets_ltx(None, "metro_a", "hand_radio", 100, 1, (1, 2, 3))
    b = mt.tickets_ltx(a, "metro_b", "hand_radio", 200, 2, (4, 5, 6))
    c = mt.tickets_ltx(b, "metro_a", "hand_radio", 300, 3, (7, 8, 9)).decode("cp1251")
    assert "tickets = suu_ticket_metro_b, suu_ticket_metro_a" in c
    assert c.count("[suu_ticket_metro_a]:hand_radio") == 1 and "suu_gv = 300" in c and "suu_gv = 100" not in c
    assert "suu_pos = 4.000, 5.000, 6.000" in c


def test_files_cs_layout():
    game = {"configs/system.ltx": b'#include "misc\\items.ltx"\r\n',
            "scripts/bind_stalker.script": b"function actor_binder:update(delta)\nend\nfunction actor_binder:on_item_drop(obj)\nend\n"}
    out = mt.files(game.get, "metro_x", 5, 6, (0, 0, 0))
    assert set(out) == {"scripts/suu_metro.script", "configs/misc/suu_metro.ltx", "configs/system.ltx",
                        "scripts/bind_stalker.script"}


def test_script_compiles():
    lupa = pytest.importorskip("lupa")
    L = lupa.LuaRuntime()
    err = L.eval("function(s) local f, e = (loadstring or load)(s); return e end")(mt.SCRIPT_TEXT)
    assert err is None
