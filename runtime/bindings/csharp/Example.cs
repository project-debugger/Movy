// dotnet run -- ../../../models/Movy-Moves.gguf   (with libmovy next to the program or on the library path)
using System;

class Example
{
    static int Main(string[] args)
    {
        using var db = new Movy.Database(args.Length > 0 ? args[0] : "models/Movy-Moves.gguf");
        using var hero = new Movy.Character(db);
        int head = db.Joint("Head");
        for (int frame = 0; frame < 6 * 60; frame++)
        {
            float t = frame / 60f;
            var input = new Movy.Input { MoveX = t < 2 ? 0 : 1, MoveZ = t < 2 ? 1 : 0, Gait = t < 3 ? Movy.Gait.Walk : Movy.Gait.Jog, Jump = frame == 240 };
            hero.Update(input, 1f / 60);
            if (frame % 60 == 0)
            {
                var (x, z, yaw) = hero.Root;
                Console.WriteLine($"t={t:0}s root ({x,5:0.00}, {z,5:0.00}) yaw {yaw,5:0.00}  {hero.Speed:0.00} m/s  head y {hero.Positions[head * 3 + 1]:0.00}");
            }
        }
        try { new Movy.Database("/no/such.gguf"); Console.WriteLine("no error!"); return 1; }
        catch (InvalidOperationException e) { Console.WriteLine("error ok: " + e.Message); }
        if (hero.Root.x < 3) { Console.WriteLine("did not move"); return 1; }
        int old = db.AddStyle(System.IO.Path.Combine(System.IO.Path.GetDirectoryName(args.Length > 0 ? args[0] : "models/x") ?? ".", "styles", "Old.gguf"));
        hero.Style = old;
        for (int i = 0; i < 300; i++) hero.Update(new Movy.Input { MoveZ = 1 }, 1f / 60);
        if (hero.Style != old || db.StyleName(old) != "Old" || hero.Speed > 0.5f) { Console.WriteLine("style failed"); return 1; }
        Console.WriteLine($"style ok: {db.StyleName(old)} walks at {hero.Speed:0.00} m/s");
        Console.WriteLine("c#: all checks passed");
        return 0;
    }
}
