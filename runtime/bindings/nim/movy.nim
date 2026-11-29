## Movy for Nim: realistic human locomotion from real motion capture. Compiles the C core in (no library needed).
##
##   import movy
##   let db = loadDatabase("models/Movy-Moves.gguf")
##   var hero = newCharacter(db)
##   hero.update(MovyInput(move: [0'f32, 1], gait: 1), 1/60)
##   echo hero.positions()[0]   # hips (x, y, z)
import std/os
{.passC: "-I" & currentSourcePath().parentDir() & "/../../c".}
{.compile: "../../c/movy.c".}
{.passL: "-lm".}

type
  MovyDb* = distinct pointer
  MovyChar* = distinct pointer
  MovyInput* {.bycopy.} = object
    move*: array[2, cfloat]   ## wanted travel on the ground (x, z), length 0..1
    face*: array[2, cfloat]   ## direction to keep facing (strafe); 0, 0 = where you go
    gait*: cint               ## 0 walk, 1 jog, 2 run, 3 sprint, 4 crouch
    jump*: cint
    aimPitch*: cfloat

proc movy_db_load(path: cstring): MovyDb {.importc, cdecl.}
proc movy_db_free(db: MovyDb) {.importc, cdecl.}
proc movy_last_error(): cstring {.importc, cdecl.}
proc movy_joint_count(db: MovyDb): cint {.importc, cdecl.}
proc movy_joint_find(db: MovyDb, name: cstring): cint {.importc, cdecl.}
proc movy_char_new(db: MovyDb, x, z, yaw: cfloat): MovyChar {.importc, cdecl.}
proc movy_char_free(c: MovyChar) {.importc, cdecl.}
proc movy_char_update(c: MovyChar, input: ptr MovyInput, dt: cfloat) {.importc, cdecl.}
proc movy_char_positions(c: MovyChar, output: ptr cfloat) {.importc, cdecl.}
proc movy_char_rotations(c: MovyChar, output: ptr cfloat) {.importc, cdecl.}
proc movy_char_root(c: MovyChar, output: ptr cfloat) {.importc, cdecl.}
proc movy_char_speed(c: MovyChar): cfloat {.importc, cdecl.}
proc movy_db_add_style(db: MovyDb, path: cstring): cint {.importc, cdecl.}
proc movy_char_set_style(c: MovyChar, style: cint): cint {.importc, cdecl.}

type Character* = object
  p: MovyChar
  n: int

proc loadDatabase*(path: string): MovyDb =
  result = movy_db_load(path)
  if pointer(result) == nil: raise newException(IOError, "movy: " & $movy_last_error())
proc joint*(db: MovyDb, name: string): int = movy_joint_find(db, name).int
proc newCharacter*(db: MovyDb, x, z, yaw = 0'f32): Character = Character(p: movy_char_new(db, x, z, yaw), n: movy_joint_count(db).int)
proc update*(c: var Character, input: MovyInput, dt: float32) =
  var i = input
  movy_char_update(c.p, addr i, dt)
proc positions*(c: Character): seq[array[3, float32]] =
  result = newSeq[array[3, float32]](c.n); movy_char_positions(c.p, cast[ptr cfloat](addr result[0]))
proc rotations*(c: Character): seq[array[4, float32]] =
  result = newSeq[array[4, float32]](c.n); movy_char_rotations(c.p, cast[ptr cfloat](addr result[0]))
proc root*(c: Character): array[3, float32] = movy_char_root(c.p, cast[ptr cfloat](addr result[0]))
proc speed*(c: Character): float32 = movy_char_speed(c.p)
proc addStyle*(db: MovyDb, path: string): int =
  ## adds a movement style (models/styles/<Style>.gguf); returns its index
  result = movy_db_add_style(db, path).int
  if result < 0: raise newException(IOError, "movy: " & $movy_last_error())
proc setStyle*(c: Character, style: int) = discard movy_char_set_style(c.p, style.cint)
proc free*(c: Character) = movy_char_free(c.p)
proc free*(db: MovyDb) = movy_db_free(db)
