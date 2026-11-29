-- Movy for Lua (LuaJIT FFI: LÖVE, Defold native extensions, OpenResty...): realistic human locomotion from mocap.
--
--   local movy = require("movy")
--   local db = movy.Database("models/Movy-Moves.gguf")
--   local hero = movy.Character(db)
--   hero:update({ move = {0, 1}, gait = movy.JOG }, dt)
--   local p = hero:positions()   -- p[j] = {x, y, z}, j = 1..28 (joint 1 = Hips)
--
-- Needs the shared library (runtime/c: `make`); looked for in $MOVY_LIB, next to this file, then runtime/c.
local ffi = require("ffi")

ffi.cdef [[
typedef struct movy_db movy_db; typedef struct movy_char movy_char;
typedef struct { float move[2]; float face[2]; int gait; int jump; float aim_pitch; } movy_input;
movy_db *movy_db_load(const char *path); void movy_db_free(movy_db *db); const char *movy_last_error(void);
int movy_joint_count(const movy_db *db); const char *movy_joint_name(const movy_db *db, int j);
int movy_joint_parent(const movy_db *db, int j); int movy_joint_find(const movy_db *db, const char *name);
movy_char *movy_char_new(const movy_db *db, float x, float z, float yaw); void movy_char_free(movy_char *c);
void movy_char_teleport(movy_char *c, float x, float z, float yaw); void movy_char_set_option(movy_char *c, int o, float v);
void movy_char_update(movy_char *c, const movy_input *in, float dt);
void movy_char_positions(const movy_char *c, float *out); void movy_char_rotations(const movy_char *c, float *out);
void movy_char_root(const movy_char *c, float *out); void movy_char_contacts(const movy_char *c, float *out);
float movy_char_speed(const movy_char *c); int movy_char_state(const movy_char *c);
int movy_db_add_style(movy_db *db, const char *path); int movy_style_count(const movy_db *db);
const char *movy_style_name(const movy_db *db, int i); int movy_style_find(const movy_db *db, const char *name);
int movy_char_set_style(movy_char *c, int i); int movy_char_get_style(const movy_char *c);
]]

local function load_lib()
  local here = (debug.getinfo(1, "S").source:match("^@(.*[/\\])") or "./")
  local name = ffi.os == "Windows" and "movy.dll" or ffi.os == "OSX" and "libmovy.dylib" or "libmovy.so"
  local cands = { os.getenv("MOVY_LIB"), here .. name, here .. "../../c/" .. name, name }
  local errs = {}
  for _, c in pairs(cands) do
    local ok, lib = pcall(ffi.load, c)
    if ok then return lib end
    errs[#errs + 1] = tostring(lib)
  end
  error("movy: shared library not found (build runtime/c with `make`, or set MOVY_LIB)\n" .. table.concat(errs, "\n"))
end
local C = load_lib()

local M = { WALK = 0, JOG = 1, RUN = 2, SPRINT = 3, CROUCH = 4, AXES_GLTF = 0, AXES_UNITY = 1, AXES_UNREAL = 2,
            MOVING = 0, JUMPING = 1, CROUCHED = 2 }

local Database = {}; Database.__index = Database
function M.Database(path)
  local p = C.movy_db_load(path)
  if p == nil then error("movy: " .. ffi.string(C.movy_last_error()), 2) end
  local self = setmetatable({ ptr = ffi.gc(p, C.movy_db_free) }, Database)
  self.joint_count = C.movy_joint_count(p)
  return self
end
function Database:joint(name) return C.movy_joint_find(self.ptr, name) + 1 end -- 1-based; 0 = absent
function Database:joint_name(j) return ffi.string(C.movy_joint_name(self.ptr, j - 1)) end
function Database:joint_parent(j) return C.movy_joint_parent(self.ptr, j - 1) + 1 end
-- adds a movement style (models/styles/<Style>.gguf); returns its index (0 is the base motion, as in C)
function Database:add_style(path)
  local i = C.movy_db_add_style(self.ptr, path)
  if i < 0 then error("movy: " .. ffi.string(C.movy_last_error()), 2) end
  return i
end
function Database:styles() local o = {} for i = 0, C.movy_style_count(self.ptr) - 1 do o[#o + 1] = ffi.string(C.movy_style_name(self.ptr, i)) end return o end
function Database:style(name) return C.movy_style_find(self.ptr, name) end

local Character = {}; Character.__index = Character
function M.Character(db, x, z, yaw, axes)
  local self = setmetatable({ db = db, n = db.joint_count }, Character)
  self.ptr = ffi.gc(C.movy_char_new(db.ptr, 0, 0, 0), C.movy_char_free)
  self.pos = ffi.new("float[?]", self.n * 3); self.rot = ffi.new("float[?]", self.n * 4)
  self.out = ffi.new("float[4]"); self.input = ffi.new("movy_input")
  C.movy_char_set_option(self.ptr, 0, axes or 0)
  self:teleport(x or 0, z or 0, yaw or 0)
  return self
end
function Character:teleport(x, z, yaw) C.movy_char_teleport(self.ptr, x, z, yaw or 0) end
function Character:set_option(o, v) C.movy_char_set_option(self.ptr, o, v) end
-- t: { move = {x, z}, face = {x, z}, gait = movy.JOG, jump = true, aim_pitch = 0 }
function Character:update(t, dt)
  local i, mv, fc = self.input, t.move or { 0, 0 }, t.face or { 0, 0 }
  i.move[0], i.move[1], i.face[0], i.face[1] = mv[1], mv[2], fc[1], fc[2]
  i.gait, i.jump, i.aim_pitch = t.gait or 0, t.jump and 1 or 0, t.aim_pitch or 0
  C.movy_char_update(self.ptr, i, dt)
end
function Character:positions()
  C.movy_char_positions(self.ptr, self.pos); local p, o = self.pos, {}
  for j = 0, self.n - 1 do o[j + 1] = { p[j * 3], p[j * 3 + 1], p[j * 3 + 2] } end
  return o
end
function Character:rotations()
  C.movy_char_rotations(self.ptr, self.rot); local r, o = self.rot, {}
  for j = 0, self.n - 1 do o[j + 1] = { r[j * 4], r[j * 4 + 1], r[j * 4 + 2], r[j * 4 + 3] } end
  return o
end
function Character:root() C.movy_char_root(self.ptr, self.out); return self.out[0], self.out[1], self.out[2] end
function Character:contacts() C.movy_char_contacts(self.ptr, self.out); return self.out[0], self.out[1], self.out[2], self.out[3] end
function Character:speed() return C.movy_char_speed(self.ptr) end
function Character:set_style(i) return C.movy_char_set_style(self.ptr, i) end
function Character:style() return C.movy_char_get_style(self.ptr) end
function Character:state() return C.movy_char_state(self.ptr) end

return M
