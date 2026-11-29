// javac -d out src/dev/movy/Movy.java src/Example.java && java -Dmovy.lib=$PWD/libmovyjni.so -cp out Example ../../../models/Movy-Moves.gguf
import dev.movy.Movy;

public class Example {
  public static void main(String[] args) {
    try (Movy.Database db = new Movy.Database(args.length > 0 ? args[0] : "models/Movy-Moves.gguf");
         Movy.Character hero = new Movy.Character(db)) {
      int head = db.joint("Head");
      Movy.Input in = new Movy.Input();
      for (int frame = 0; frame < 6 * 60; frame++) {
        float t = frame / 60f;
        in.moveX = t < 2 ? 0 : 1; in.moveZ = t < 2 ? 1 : 0;
        in.gait = t < 3 ? Movy.WALK : Movy.JOG;
        in.jump = frame == 240;
        hero.update(in, 1f / 60);
        if (frame % 60 == 0) {
          float[] r = hero.root(), p = hero.positions();
          System.out.printf("t=%.0fs root (%5.2f, %5.2f) yaw %5.2f  %.2f m/s  head y %.2f%n", t, r[0], r[1], r[2], hero.speed(), p[head * 3 + 1]);
        }
      }
      // the same in a test: errors are exceptions
      try { new Movy.Database("/no/such.gguf"); throw new AssertionError("no error"); } catch (IllegalStateException e) { System.out.println("error ok: " + e.getMessage()); }
      float[] r = hero.root(); if (r[0] < 3) throw new AssertionError("did not move");
      int old = db.addStyle(new java.io.File(args.length > 0 ? args[0] : "models/x").getParent() + "/styles/Old.gguf");
      hero.setStyle(old); in.jump = false; in.gait = Movy.WALK; in.moveX = 0; in.moveZ = 1;
      for (int i = 0; i < 300; i++) hero.update(in, 1f / 60);
      if (hero.style() != old || !"Old".equals(db.styleName(old)) || hero.speed() > 0.5f) throw new AssertionError("style");
      System.out.printf("style ok: %s walks at %.2f m/s%n", db.styleName(old), hero.speed());
      System.out.println("java: all checks passed");
    }
  }
}
