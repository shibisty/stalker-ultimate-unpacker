"""A ticket in the actor's inventory for each level brought into the game: drop it and the actor goes to that level
(dropped on that level, back to where he came from). The retail games have no jump_to_level, and a Lua script
cannot add a console command, so the way in is an item.

What goes into gamedata (each file read from the game's current state first, so exports add up):
* scripts/suu_metro.script - keeps a ticket of each level in the inventory (alife():create with the actor as
  parent); levels() / go(sec) / back() / back_level() for other scripts (the PDA mod's travel tab); on a drop it creates a level_changer under the actor through A-Life and rewrites its state packet
  (CSE_ALifeObject, shape, restrictor type, CSE_ALifeLevelChanger: graph point, node, position, direction, level,
  point, silent mode), so the game changes the level itself; the changer is released after the change;
* config(s)/misc/suu_metro.ltx - [suu_metro] tickets = ...; a section per ticket (an item's copy: hand radio or another
  small item of the game) with the destination;
* config(s)/system.ltx - #include "misc\\suu_metro.ltx" added;
* scripts/bind_stalker.script - two calls added: suu_metro.update() in actor_binder:update, suu_metro.on_drop(obj)
  in actor_binder:on_item_drop.
The spawn layout is the same in SoC, CS and CoP (spawn versions 118, 124, 128: spawn story id, silent mode)."""
import re

TICKET = "suu_ticket_{}"
PARENTS = ("hand_radio", "quest_case_01", "guitar_a", "device_pda", "bread")
LTX = "misc/suu_metro.ltx"              # under config/ (SoC) or configs/ (CS, CoP)
SCRIPT = "scripts/suu_metro.script"
INCLUDE = '#include "misc\\suu_metro.ltx"'


class TicketError(ValueError):
    pass


SCRIPT_TEXT = r'''-- suu_metro.script - written by S.T.A.L.K.E.R. Ultimate Unpacker: tickets to the levels it brought into the game.
-- A ticket of each level stays in the inventory; drop it and the actor goes to that level (on that level - back).
-- Called from bind_stalker.script: suu_metro.update() and suu_metro.on_drop(obj).

local started, next_check = nil, 0

local function words(s)
	local out, p = {}, 1
	while true do
		local a, b, w = string.find(s, "([%w_]+)", p)
		if not a then break end
		table.insert(out, w)
		p = b + 1
	end
	return out
end

local function tickets()
	local ini = system_ini()
	if not ini:section_exist("suu_metro") or not ini:line_exist("suu_metro", "tickets") then return {} end
	local out = {}
	for _, s in ipairs(words(ini:r_string("suu_metro", "tickets"))) do
		if ini:section_exist(s) then table.insert(out, s) end
	end
	return out
end

local function store(k, v) xr_logic.pstor_store(db.actor, k, v) end
local function get(k) return xr_logic.pstor_retrieve(db.actor, k, nil) end

-- a level changer under the actor leading to (gv, lv, pos) on level lname: the game changes the level by itself
local function jump(gv, lv, pos, lname)
	local actor = db.actor
	local obj = alife():create("level_changer", actor:position(), actor:level_vertex_id(), actor:game_vertex_id())
	local p = net_packet()
	obj:STATE_Write(p)
	-- CSE_ALifeObject
	local o_gv, o_dist, o_dc, o_node, o_flags = p:r_u16(), p:r_float(), p:r_s32(), p:r_s32(), p:r_s32()
	local o_ini, o_story, o_sstory = p:r_stringZ(), p:r_s32(), p:r_s32()
	-- CSE_Shape: skipped (a new sphere goes in), then the restrictor type
	local n = p:r_u8()
	local v = vector()
	for i = 1, n do
		if p:r_u8() == 0 then p:r_vec3(v) p:r_float() else p:r_vec3(v) p:r_vec3(v) p:r_vec3(v) p:r_vec3(v) end
	end
	local rtype = p:r_u8()
	local w = net_packet()
	w:w_u16(o_gv) w:w_float(o_dist) w:w_s32(o_dc) w:w_s32(o_node) w:w_s32(o_flags)
	w:w_stringZ(o_ini) w:w_s32(o_story) w:w_s32(o_sstory)
	w:w_u8(1) w:w_u8(0) w:w_vec3(vector():set(0, 1, 0)) w:w_float(3)
	w:w_u8(rtype)
	w:w_u16(gv) w:w_s32(lv) w:w_vec3(pos) w:w_vec3(vector():set(0, 0, 0))
	w:w_stringZ(lname) w:w_stringZ("suu_start") w:w_u8(1)
	obj:STATE_Read(w, w:w_tell())
	store("suu_lc", obj.id)
	store("suu_lc_level", level.name())
end

-- for other scripts (the PDA's travel tab): the levels brought in, going there and back --------------------

-- {{sec, level, title}} of every ticket
function levels()
	local ini = system_ini()
	local out = {}
	for _, s in ipairs(tickets()) do
		local lname = ini:r_string(s, "suu_level")
		local title = lname
		if ini:line_exist(s, "inv_name") then title = game.translate_string(ini:r_string(s, "inv_name")) end
		table.insert(out, { sec = s, level = lname, title = title })
	end
	return out
end

-- the level the actor came from (to go back to), or nil
function back_level()
	if db.actor == nil or get("suu_back_gv") == nil then return nil end
	return get("suu_back_level")
end

-- to the level of a ticket section; the way back is where the actor stands now. -> true when the jump started
function go(sec)
	if db.actor == nil then return false end
	local ini = system_ini()
	if not ini:section_exist(sec) or not ini:line_exist(sec, "suu_level") then return false end
	local target = ini:r_string(sec, "suu_level")
	if level.name() == target then return false end
	local actor = db.actor
	local p = actor:position()
	store("suu_back_gv", actor:game_vertex_id())
	store("suu_back_lv", actor:level_vertex_id())
	store("suu_back_x", p.x) store("suu_back_y", p.y) store("suu_back_z", p.z)
	store("suu_back_level", level.name())
	jump(ini:r_u32(sec, "suu_gv"), ini:r_u32(sec, "suu_lv"), ini:r_vector(sec, "suu_pos"), target)
	return true
end

-- back to where the actor came from. -> true when the jump started
function back()
	if db.actor == nil then return false end
	local gv = get("suu_back_gv")
	if gv == nil or get("suu_back_level") == level.name() then return false end
	jump(gv, get("suu_back_lv"), vector():set(get("suu_back_x"), get("suu_back_y"), get("suu_back_z")),
		get("suu_back_level"))
	return true
end

function on_drop(obj)
	if obj == nil or db.actor == nil then return end
	local s = obj:section()
	if string.sub(s, 1, 11) ~= "suu_ticket_" then return end
	local target = system_ini():r_string(s, "suu_level")
	local sobj = alife():object(obj:id())
	if sobj then alife():release(sobj, true) end
	if level.name() == target then                         -- on that level: back to where the actor came from
		back()
	else
		go(s)
	end
end

function update()
	local actor = db.actor
	if actor == nil then return end
	local t = time_global()
	if started == nil then started = t + 5000 end      -- the inventory is online a moment after the level
	if t < started or t < next_check then return end
	next_check = t + 3000
	local lc = get("suu_lc")
	if lc ~= nil and lc >= 0 and get("suu_lc_level") ~= level.name() then  -- the last jump's changer: done, gone
		local o = alife():object(lc)
		if o then alife():release(o, true) end
		store("suu_lc", -1)
	end
	for _, s in ipairs(tickets()) do
		if actor:object(s) == nil then
			alife():create(s, actor:position(), actor:level_vertex_id(), actor:game_vertex_id(), actor:id())
		end
	end
end
'''


OWN = {"inv_name", "inv_name_short", "description", "cost", "inv_weight", "quest_item", "$spawn"}


def _parent(cfg):
    """the item the ticket copies: its keys as lines (with the game's config), else its name"""
    for p in PARENTS:
        if cfg is None:
            return p
        if p in cfg.own:
            keys = cfg.flat(p)
            return [f"{k} = {v}" for k, v in keys.items()
                    if k and k.lower() not in OWN and not k.startswith(("/", ";", "#")) and re.fullmatch(r"[\w$.\-]+", k)]
    raise TicketError("no small item to copy the ticket from (" + ", ".join(PARENTS) + ")")


def tickets_ltx(old, name, parent, gv, lv, pos, lang="ru"):
    """config/misc/suu_metro.ltx with this level's ticket added or replaced. old: the file as it is now, or None;
    parent: a section name to inherit from, or the lines of its keys (copied: no dependence on load order)."""
    sections, order = {}, []
    cur = None
    for line in (old or b"").decode("cp1251", "replace").splitlines():
        m = re.match(r"\s*\[([^\]]+)\]", line)
        if m:
            cur = m.group(1).strip()
            order.append(cur)
            sections[cur] = [line]
        elif cur is not None:
            sections[cur].append(line)
    sec = TICKET.format(name)
    names = [s for s in order if s.startswith("suu_ticket_") and s != sec] + [sec]
    title = {"ru": f"Билет: {name}", "uk": f"Квиток: {name}"}.get(lang, f"Ticket: {name}")
    desc = {"ru": f"Выбросьте, чтобы перейти на уровень {name}; там — чтобы вернуться обратно.",
            "uk": f"Викиньте, щоб перейти на рівень {name}; там — щоб повернутися назад."}.get(
        lang, f"Drop it to go to the level {name}; there - to go back.")
    head = [f"[{sec}]:{parent}"] if isinstance(parent, str) else [f"[{sec}]"] + parent
    sections[sec] = head + [f"inv_name = {title}", f"inv_name_short = {title}", f"description = {desc}",
                     "cost = 0", "inv_weight = 0.01", "quest_item = false", f"suu_level = {name}", f"suu_gv = {int(gv)}",
                     f"suu_lv = {int(lv)}", "suu_pos = " + ", ".join(f"{float(v):.3f}" for v in pos), ""]
    out = ["; S.T.A.L.K.E.R. Ultimate Unpacker: tickets to the levels it brought into the game (suu_metro.script)",
           "[suu_metro]", "tickets = " + ", ".join(names), ""]
    for s in names:
        out += sections[s] if s != sec else sections[sec]
        if out[-1] != "":
            out.append("")
    return "\r\n".join(out).encode("cp1251", "replace")


def patch_system_ltx(data):
    text = data.decode("cp1251", "replace")
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.rstrip("\r\n").split(nl)
    if lines and lines[-1].strip().lower() == INCLUDE.lower():
        return None
    # an earlier export put it after the last include, before system.ltx's own sections: moved to the end
    text = nl.join(ln for ln in lines if ln.strip().lower() != INCLUDE.lower())
    # at the very end: CInifile wants a parent section read before its child, and system.ltx defines sections of
    # its own below the includes (SoC: hand_radio) - "Can't open section 'hand_radio'" otherwise
    return (text.rstrip("\r\n") + nl + INCLUDE + nl).encode("cp1251", "replace")


def patch_bind_stalker(data):
    """actor_binder:update and :on_item_drop call suu_metro. -> new bytes, None (already there) or raises"""
    text = data.decode("cp1251", "replace")
    if "suu_metro." in text:
        return None
    nl = "\r\n" if "\r\n" in text else "\n"
    for fn, call in (("update", "suu_metro.update()"), ("on_item_drop", "suu_metro.on_drop({})")):
        m = re.search(r"function\s+actor_binder\s*:\s*" + fn + r"\s*\(\s*([\w\s,]*)\)[^\n]*\n", text)
        if m is None:
            raise TicketError(f"bind_stalker.script: actor_binder:{fn} not found")
        arg = (m.group(1).split(",")[0].strip() or "obj")
        line = "\t" + (call.format(arg) if "{}" in call else call) + "   -- S.T.A.L.K.E.R. Ultimate Unpacker" + nl
        text = text[:m.end()] + line + text[m.end():]
    return text.encode("cp1251", "replace")


def files(read, name, gv, lv, pos, cfg=None, lang="ru"):
    """read(path in gamedata) -> the game's current file. -> {path: bytes}"""
    out = {SCRIPT: SCRIPT_TEXT.replace("\n", "\r\n").encode("cp1251")}
    root = "configs/" if read("configs/system.ltx") is not None else "config/"
    out[root + LTX] = tickets_ltx(read(root + LTX), name, _parent(cfg), gv, lv, pos, lang)
    sysl = read(root + "system.ltx")
    if sysl is None:
        raise TicketError("system.ltx not found")
    p = patch_system_ltx(sysl)
    if p is not None:
        out[root + "system.ltx"] = p
    bs = read("scripts/bind_stalker.script")
    if bs is None:
        raise TicketError("scripts/bind_stalker.script not found")
    p = patch_bind_stalker(bs)
    if p is not None:
        out["scripts/bind_stalker.script"] = p
    return out
