-- luajit example.lua ../../../models/Movy-Moves.gguf
package.path = (arg[0]:match("^(.*[/\\])") or "./") .. "?.lua;" .. package.path
local movy = require("movy")
local db = movy.Database(arg[1] or "models/Movy-Moves.gguf")
local hero = movy.Character(db)
local head = db:joint("Head")
for frame = 0, 6 * 60 - 1 do
  local t = frame / 60
  hero:update({ move = t < 2 and { 0, 1 } or { 1, 0 }, gait = t < 3 and movy.WALK or movy.JOG, jump = frame == 240 }, 1 / 60)
  if frame % 60 == 0 then
    local x, z, yaw = hero:root()
    print(string.format("t=%.0fs root (%5.2f, %5.2f) yaw %5.2f  %.2f m/s  head y %.2f", t, x, z, yaw, hero:speed(), hero:positions()[head][2]))
  end
end
local ok, err = pcall(movy.Database, "/no/such.gguf")
assert(not ok and err:find("cannot open"), "no error"); print("error ok: " .. err)
assert(select(1, hero:root()) > 3, "did not move")
local old = db:add_style((arg[1] or "models/x"):match("^(.*[/\\])") .. "styles/Old.gguf")
hero:set_style(old)
for _ = 1, 300 do hero:update({ move = { 0, 1 } }, 1 / 60) end
assert(hero:style() == old and db:styles()[2] == "Old" and hero:speed() < 0.5, "style")
print(string.format("style ok: Old walks at %.2f m/s", hero:speed()))
print("lua: all checks passed")
