package dev.movy;

/**
 * Movy for Java, Kotlin and Android: realistic human locomotion from real motion capture (motion matching).
 *
 * <pre>
 *   try (Movy.Database db = new Movy.Database("models/Movy-Moves.gguf");
 *        Movy.Character hero = new Movy.Character(db)) {
 *     Movy.Input in = new Movy.Input(); in.moveZ = 1; in.gait = Movy.JOG;
 *     hero.update(in, 1f / 60);
 *     float[] joints = hero.positions();   // 28 * (x, y, z), world space
 *     float[] bones = hero.rotations();    // 28 * (x, y, z, w)
 *   }
 * </pre>
 *
 * Loads the native library "movyjni" (native/movy_jni.c + runtime/c/movy.c), or the file named by the system
 * property movy.lib. A Database is read-only once loaded and can be shared between threads; use each Character
 * from one thread at a time.
 */
public final class Movy {
  public static final int WALK = 0, JOG = 1, RUN = 2, SPRINT = 3, CROUCH = 4;
  public static final int AXES_GLTF = 0, AXES_UNITY = 1, AXES_UNREAL = 2;
  public static final int MOVING = 0, JUMPING = 1, CROUCHED = 2;
  public static final int OPT_AXES = 0, OPT_SCALE = 1, OPT_STYLE = 2, OPT_FOOT_LOCK = 3,
      OPT_SPEED_WALK = 10, OPT_SPEED_JOG = 11, OPT_SPEED_RUN = 12, OPT_SPEED_SPRINT = 13, OPT_SPEED_CROUCH = 14,
      OPT_ARM_SWING = 20, OPT_HIP_YAW_KEEP = 21, OPT_HIP_ROLL_KEEP = 22, OPT_CROUCH_DROP = 23, OPT_CROUCH_LEAN = 24;

  static {
    String lib = System.getProperty("movy.lib");
    if (lib != null) System.load(lib); else System.loadLibrary("movyjni");
  }
  private Movy() {}

  /** What the player (or your AI) asks for this frame. */
  public static final class Input {
    /** wanted travel on the ground, length 0..1: (x, z) for Y-up axes, (x, y) for Unreal */
    public float moveX, moveZ;
    /** direction to keep facing (strafe / aim); 0, 0 = face where you go */
    public float faceX, faceZ;
    public int gait = WALK;
    /** true on the frame a jump is asked */
    public boolean jump;
    /** first-person view pitch (radians, + down) */
    public float aimPitch;
  }

  /** The motion database (models/Movy-Moves.gguf). */
  public static final class Database implements AutoCloseable {
    long handle;
    public Database(String path) { handle = dbLoad(path); if (handle == 0) throw new IllegalStateException("movy: " + lastError()); }
    public Database(byte[] data) { handle = dbLoadBytes(data); if (handle == 0) throw new IllegalStateException("movy: " + lastError()); }
    public int jointCount() { return Movy.jointCount(handle); }
    public String jointName(int j) { return Movy.jointName(handle, j); }
    public int jointParent(int j) { return Movy.jointParent(handle, j); }
    /** index of a joint by name ("Hips", "LeftKnee", ...), or -1 */
    public int joint(String name) { return jointFind(handle, name); }
    public float[] standPose(int axes) { float[] out = new float[jointCount() * 3]; Movy.standPose(handle, axes, out); return out; }
    /** adds a movement style (models/styles/&lt;Style&gt;.gguf, one of 100STYLE's 100); returns its index */
    public int addStyle(String path) { int i = dbAddStyle(handle, path); if (i < 0) throw new IllegalStateException("movy: " + lastError()); return i; }
    public int addStyle(byte[] data) { int i = dbAddStyleBytes(handle, data); if (i < 0) throw new IllegalStateException("movy: " + lastError()); return i; }
    /** 1 + the styles added (style 0 is the base motion) */
    public int styleCount() { return Movy.styleCount(handle); }
    public String styleName(int i) { return Movy.styleName(handle, i); }
    public String styleDescription(int i) { return Movy.styleDescription(handle, i); }
    @Override public void close() { if (handle != 0) { dbFree(handle); handle = 0; } }
  }

  /** One character steered through the database. */
  public static final class Character implements AutoCloseable {
    long handle; final int n; final Database db;
    private final float[] pos, rot, tmp3 = new float[3], tmp4 = new float[4];
    public Character(Database db) { this(db, AXES_GLTF, 0, 0, 0); }
    /** at (x, z) (Unreal: (x, y)) facing yaw, in the given axes */
    public Character(Database db, int axes, float x, float z, float yaw) {
      this.db = db; handle = charNew(db.handle, 0, 0, 0); n = db.jointCount(); pos = new float[n * 3]; rot = new float[n * 4];
      charSetOption(handle, OPT_AXES, axes); teleport(x, z, yaw);
    }
    public void teleport(float x, float z, float yaw) { charTeleport(handle, x, z, yaw); }
    public void setOption(int option, float value) { charSetOption(handle, option, value); }
    public float option(int option) { return charGetOption(handle, option); }
    /** advance by dt seconds (any frame rate) */
    public void update(Input in, float dt) { charUpdate(handle, in.moveX, in.moveZ, in.faceX, in.faceZ, in.gait, in.jump, in.aimPitch, dt); }
    /** world position of every joint, n * (x, y, z) (the same array each call, refreshed) */
    public float[] positions() { charPositions(handle, n, pos); return pos; }
    /** world rotation of every joint, n * (x, y, z, w): the turn from the stand pose to now */
    public float[] rotations() { charRotations(handle, n, rot); return rot; }
    /** x, z (Unreal: x, y) on the ground and facing yaw */
    public float[] root() { charRoot(handle, tmp3); return tmp3.clone(); }
    /** feet on the ground 0..1: left heel, left ball, right heel, right ball */
    public float[] contacts() { charContacts(handle, tmp4); return tmp4.clone(); }
    public float speed() { return charSpeed(handle); }
    public int state() { return charState(handle); }
    /** moves in a style from Database.addStyle (0: the base motion) */
    public int setStyle(int style) { return charSetStyle(handle, style); }
    public int style() { return charGetStyle(handle); }
    @Override public void close() { if (handle != 0) { charFree(handle); handle = 0; } }
  }

  public static native String version();
  static native long dbLoad(String path);
  static native long dbLoadBytes(byte[] data);
  static native void dbFree(long db);
  static native String lastError();
  static native int jointCount(long db);
  static native String jointName(long db, int j);
  static native int jointParent(long db, int j);
  static native int jointFind(long db, String name);
  static native void standPose(long db, int axes, float[] out);
  static native long charNew(long db, float x, float z, float yaw);
  static native void charFree(long c);
  static native void charTeleport(long c, float x, float z, float yaw);
  static native void charSetOption(long c, int option, float value);
  static native float charGetOption(long c, int option);
  static native void charUpdate(long c, float mx, float mz, float fx, float fz, int gait, boolean jump, float aim, float dt);
  static native void charPositions(long c, int n, float[] out);
  static native void charRotations(long c, int n, float[] out);
  static native void charRoot(long c, float[] out);
  static native void charContacts(long c, float[] out);
  static native float charSpeed(long c);
  static native int charState(long c);
  static native int dbAddStyle(long db, String path);
  static native int dbAddStyleBytes(long db, byte[] data);
  static native int styleCount(long db);
  static native String styleName(long db, int i);
  static native String styleDescription(long db, int i);
  static native int charSetStyle(long c, int i);
  static native int charGetStyle(long c);
}
