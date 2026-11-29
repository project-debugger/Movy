# Movy for Julia (ccall into libmovy: runtime/c `make`; set MOVY_LIB or put it on the library path).
#
#   include("Movy.jl"); using .Movy
#   db = Movy.Database("models/Movy-Moves.gguf")
#   hero = Movy.Character(db)
#   Movy.update!(hero, (0f0, 1f0), Movy.JOG, 1/60)
#   Movy.positions(hero)   # 3 x 28 Matrix{Float32}
module Movy
const lib = get(ENV, "MOVY_LIB", Sys.iswindows() ? "movy.dll" : Sys.isapple() ? "libmovy.dylib" : "libmovy.so")
const WALK, JOG, RUN, SPRINT, CROUCH = 0, 1, 2, 3, 4

struct Input
    move::NTuple{2,Float32}; face::NTuple{2,Float32}; gait::Cint; jump::Cint; aim_pitch::Float32
end

mutable struct Database
    ptr::Ptr{Cvoid}; n::Int
    function Database(path::AbstractString)
        p = ccall((:movy_db_load, lib), Ptr{Cvoid}, (Cstring,), path)
        p == C_NULL && error("movy: " * unsafe_string(ccall((:movy_last_error, lib), Cstring, ())))
        db = new(p, ccall((:movy_joint_count, lib), Cint, (Ptr{Cvoid},), p))
        finalizer(d -> ccall((:movy_db_free, lib), Cvoid, (Ptr{Cvoid},), d.ptr), db)
    end
end
joint(db::Database, name) = ccall((:movy_joint_find, lib), Cint, (Ptr{Cvoid}, Cstring), db.ptr, name) + 1  # 1-based

mutable struct Character
    ptr::Ptr{Cvoid}; db::Database
    function Character(db::Database, x=0f0, z=0f0, yaw=0f0)
        c = new(ccall((:movy_char_new, lib), Ptr{Cvoid}, (Ptr{Cvoid}, Float32, Float32, Float32), db.ptr, x, z, yaw), db)
        finalizer(c -> ccall((:movy_char_free, lib), Cvoid, (Ptr{Cvoid},), c.ptr), c)
    end
end
function update!(c::Character, move, gait, dt; face=(0f0, 0f0), jump=false)
    i = Ref(Input(Float32.(move), Float32.(face), gait, jump ? 1 : 0, 0f0))
    ccall((:movy_char_update, lib), Cvoid, (Ptr{Cvoid}, Ref{Input}, Float32), c.ptr, i, dt)
end
function positions(c::Character)
    out = Matrix{Float32}(undef, 3, c.db.n); ccall((:movy_char_positions, lib), Cvoid, (Ptr{Cvoid}, Ptr{Float32}), c.ptr, out); out
end
function rotations(c::Character)
    out = Matrix{Float32}(undef, 4, c.db.n); ccall((:movy_char_rotations, lib), Cvoid, (Ptr{Cvoid}, Ptr{Float32}), c.ptr, out); out
end
function root(c::Character)
    out = zeros(Float32, 3); ccall((:movy_char_root, lib), Cvoid, (Ptr{Cvoid}, Ptr{Float32}), c.ptr, out); out
end
speed(c::Character) = ccall((:movy_char_speed, lib), Float32, (Ptr{Cvoid},), c.ptr)
# adds a movement style (models/styles/<Style>.gguf); returns its index (0 is the base motion)
function add_style!(db::Database, path::AbstractString)
    i = ccall((:movy_db_add_style, lib), Cint, (Ptr{Cvoid}, Cstring), db.ptr, path)
    i < 0 && error("movy: " * unsafe_string(ccall((:movy_last_error, lib), Cstring, ())))
    Int(i)
end
set_style!(c::Character, i::Integer) = ccall((:movy_char_set_style, lib), Cint, (Ptr{Cvoid}, Cint), c.ptr, i)
end
