//! Movy for Zig: realistic human locomotion from real motion capture (motion matching), over the C core.
//!
//!   const movy = @import("movy.zig");
//!   var db = try movy.Database.load("models/Movy-Moves.gguf");
//!   var hero = try movy.Character.init(&db);
//!   hero.update(.{ .move = .{ 0, 1 }, .gait = .jog }, dt);
//!   const joints = hero.positions(); // [][3]f32, world space
//!
//! Build: add runtime/c/movy.c as a C source and runtime/c as an include path, link libc
//! (zig run example.zig ../../c/movy.c -I../../c -lc). The C API is declared here directly (no @cImport, which
//! newer Zig moved into the build system), so this file works across Zig versions.
const std = @import("std");

/// The C API (runtime/c/movy.h).
pub const c = struct {
    pub const movy_db = opaque {};
    pub const movy_char = opaque {};
    pub const movy_input = extern struct { move: [2]f32, face: [2]f32, gait: c_int, jump: c_int, aim_pitch: f32 };
    pub const MOVY_MAX_JOINTS = 64;
    pub const MOVY_OPT_AXES: c_int = 0;
    pub extern fn movy_db_load(path: [*:0]const u8) ?*movy_db;
    pub extern fn movy_db_load_memory(data: [*]const u8, size: usize) ?*movy_db;
    pub extern fn movy_db_free(db: *movy_db) void;
    pub extern fn movy_last_error() [*:0]const u8;
    pub extern fn movy_joint_count(db: *const movy_db) c_int;
    pub extern fn movy_joint_name(db: *const movy_db, joint: c_int) [*:0]const u8;
    pub extern fn movy_joint_parent(db: *const movy_db, joint: c_int) c_int;
    pub extern fn movy_joint_find(db: *const movy_db, name: [*:0]const u8) c_int;
    pub extern fn movy_char_new(db: *const movy_db, x: f32, z: f32, yaw: f32) ?*movy_char;
    pub extern fn movy_char_free(ch: *movy_char) void;
    pub extern fn movy_char_teleport(ch: *movy_char, x: f32, z: f32, yaw: f32) void;
    pub extern fn movy_char_set_option(ch: *movy_char, option: c_int, value: f32) void;
    pub extern fn movy_char_update(ch: *movy_char, input: *const movy_input, dt: f32) void;
    pub extern fn movy_char_positions(ch: *const movy_char, out: [*]f32) void;
    pub extern fn movy_char_rotations(ch: *const movy_char, out: [*]f32) void;
    pub extern fn movy_char_root(ch: *const movy_char, out: [*]f32) void;
    pub extern fn movy_char_contacts(ch: *const movy_char, out: [*]f32) void;
    pub extern fn movy_char_speed(ch: *const movy_char) f32;
    pub extern fn movy_char_state(ch: *const movy_char) c_int;
    pub extern fn movy_db_add_style(db: *movy_db, path: [*:0]const u8) c_int;
    pub extern fn movy_style_count(db: *const movy_db) c_int;
    pub extern fn movy_style_name(db: *const movy_db, style: c_int) ?[*:0]const u8;
    pub extern fn movy_style_find(db: *const movy_db, name: [*:0]const u8) c_int;
    pub extern fn movy_char_set_style(ch: *movy_char, style: c_int) c_int;
    pub extern fn movy_char_get_style(ch: *const movy_char) c_int;
};

pub const Gait = enum(c_int) { walk = 0, jog = 1, run = 2, sprint = 3, crouch = 4 };
pub const Axes = enum(c_int) { gltf = 0, unity = 1, unreal = 2 };
pub const State = enum(c_int) { moving = 0, jumping = 1, crouched = 2 };

pub const Input = struct {
    /// wanted travel on the ground, length 0..1: (x, z) for Y-up axes, (x, y) for Unreal
    move: [2]f32 = .{ 0, 0 },
    /// direction to keep facing (strafe / aim); zero = face where you go
    face: [2]f32 = .{ 0, 0 },
    gait: Gait = .walk,
    jump: bool = false,
    aim_pitch: f32 = 0,
};

pub const Error = error{LoadFailed};

pub fn lastError() []const u8 {
    return std.mem.span(c.movy_last_error());
}

pub const Database = struct {
    ptr: *c.movy_db,

    pub fn load(path: [:0]const u8) Error!Database {
        const p = c.movy_db_load(path.ptr) orelse return error.LoadFailed;
        return .{ .ptr = p };
    }
    pub fn fromBytes(bytes: []const u8) Error!Database {
        const p = c.movy_db_load_memory(bytes.ptr, bytes.len) orelse return error.LoadFailed;
        return .{ .ptr = p };
    }
    pub fn deinit(self: *Database) void {
        c.movy_db_free(self.ptr);
    }
    pub fn jointCount(self: Database) usize {
        return @intCast(c.movy_joint_count(self.ptr));
    }
    pub fn jointName(self: Database, j: usize) []const u8 {
        return std.mem.span(c.movy_joint_name(self.ptr, @intCast(j)));
    }
    /// adds a movement style (models/styles/<Style>.gguf); returns its index
    pub fn addStyle(self: *Database, path: [:0]const u8) Error!usize {
        const i = c.movy_db_add_style(self.ptr, path.ptr);
        return if (i < 0) error.LoadFailed else @intCast(i);
    }
    pub fn styleName(self: Database, i: usize) []const u8 {
        return if (c.movy_style_name(self.ptr, @intCast(i))) |n| std.mem.span(n) else "";
    }
    /// index of a joint by name ("Hips", "LeftKnee", ...)
    pub fn joint(self: Database, name: [:0]const u8) ?usize {
        const j = c.movy_joint_find(self.ptr, name.ptr);
        return if (j < 0) null else @intCast(j);
    }
};

pub const Character = struct {
    ptr: *c.movy_char,
    n: usize,
    pos: [c.MOVY_MAX_JOINTS][3]f32 = undefined,
    rot: [c.MOVY_MAX_JOINTS][4]f32 = undefined,

    pub fn init(db: *const Database) Error!Character {
        const p = c.movy_char_new(db.ptr, 0, 0, 0) orelse return error.LoadFailed;
        var ch = Character{ .ptr = p, .n = db.jointCount() };
        ch.refresh();
        return ch;
    }
    pub fn deinit(self: *Character) void {
        c.movy_char_free(self.ptr);
    }
    pub fn setAxes(self: *Character, axes: Axes, x: f32, z: f32, yaw: f32) void {
        c.movy_char_set_option(self.ptr, c.MOVY_OPT_AXES, @floatFromInt(@intFromEnum(axes)));
        c.movy_char_teleport(self.ptr, x, z, yaw);
        self.refresh();
    }
    pub fn teleport(self: *Character, x: f32, z: f32, yaw: f32) void {
        c.movy_char_teleport(self.ptr, x, z, yaw);
        self.refresh();
    }
    pub fn setOption(self: *Character, option: c_int, value: f32) void {
        c.movy_char_set_option(self.ptr, option, value);
    }
    /// advance by dt seconds (any frame rate)
    pub fn update(self: *Character, in: Input, dt: f32) void {
        const ci = c.movy_input{ .move = in.move, .face = in.face, .gait = @intFromEnum(in.gait), .jump = @intFromBool(in.jump), .aim_pitch = in.aim_pitch };
        c.movy_char_update(self.ptr, &ci, dt);
        self.refresh();
    }
    /// world position of every joint
    pub fn positions(self: *const Character) []const [3]f32 {
        return self.pos[0..self.n];
    }
    /// world rotation (x, y, z, w) of every joint: the turn from the stand pose to now
    pub fn rotations(self: *const Character) []const [4]f32 {
        return self.rot[0..self.n];
    }
    /// x, z (Unreal: x, y) on the ground and facing yaw
    pub fn root(self: *const Character) [3]f32 {
        var r: [3]f32 = undefined;
        c.movy_char_root(self.ptr, &r);
        return r;
    }
    pub fn contacts(self: *const Character) [4]f32 {
        var r: [4]f32 = undefined;
        c.movy_char_contacts(self.ptr, &r);
        return r;
    }
    /// moves in a style from Database.addStyle (0: the base motion)
    pub fn setStyle(self: *Character, style: usize) void {
        _ = c.movy_char_set_style(self.ptr, @intCast(style));
    }
    pub fn speed(self: *const Character) f32 {
        return c.movy_char_speed(self.ptr);
    }
    pub fn state(self: *const Character) State {
        return @enumFromInt(c.movy_char_state(self.ptr));
    }
    fn refresh(self: *Character) void {
        c.movy_char_positions(self.ptr, @ptrCast(&self.pos));
        c.movy_char_rotations(self.ptr, @ptrCast(&self.rot));
    }
};
