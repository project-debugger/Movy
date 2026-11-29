// zig run example.zig ../../c/movy.c -I../../c -lc   (from runtime/bindings/zig)
const std = @import("std");
const movy = @import("movy.zig");

pub fn main() !void {
    const path = "../../../models/Movy-Moves.gguf";
    var db = movy.Database.load(path) catch {
        std.debug.print("movy: {s}\n", .{movy.lastError()});
        return error.LoadFailed;
    };
    defer db.deinit();
    var hero = try movy.Character.init(&db);
    defer hero.deinit();
    const head = db.joint("Head").?;
    var frame: usize = 0;
    while (frame < 6 * 60) : (frame += 1) {
        const t = @as(f32, @floatFromInt(frame)) / 60.0;
        hero.update(.{
            .move = if (t < 2) .{ 0, 1 } else .{ 1, 0 },
            .gait = if (t < 3) .walk else .jog,
            .jump = frame == 240,
        }, 1.0 / 60.0);
        if (frame % 60 == 0) {
            const r = hero.root();
            std.debug.print("t={d:.0}s root ({d:.2}, {d:.2}) yaw {d:.2}  {d:.2} m/s  head y {d:.2}\n", .{ t, r[0], r[1], r[2], hero.speed(), hero.positions()[head][1] });
        }
    }
    if (movy.Database.load("/no/such.gguf")) |_| return error.NoError else |_| std.debug.print("error ok: movy: {s}\n", .{movy.lastError()});
    if (hero.root()[0] < 3) return error.DidNotMove;
    const old = try db.addStyle("../../../models/styles/Old.gguf");
    hero.setStyle(old);
    var i: usize = 0;
    while (i < 300) : (i += 1) hero.update(.{ .move = .{ 0, 1 } }, 1.0 / 60.0);
    if (hero.speed() > 0.5 or !std.mem.eql(u8, db.styleName(old), "Old")) return error.Style;
    std.debug.print("style ok: Old walks at {d:.2} m/s\n", .{hero.speed()});
    std.debug.print("zig: all checks passed\n", .{});
}
