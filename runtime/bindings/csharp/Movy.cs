// Movy for C# (.NET, Unity, Godot C#): realistic human locomotion from real motion capture (motion matching).
//
//   using var db = new Movy.Database("Movy-Moves.gguf");
//   using var hero = new Movy.Character(db, Movy.Axes.Unity);
//   hero.Update(new Movy.Input { MoveX = 0, MoveZ = 1, Gait = Movy.Gait.Jog }, Time.deltaTime);
//   hero.Positions   // float[28 * 3]   hero.Rotations   // float[28 * 4] (x, y, z, w)
//
// Native library: "movy" (libmovy.so / libmovy.dylib / movy.dll from runtime/c; Unity: put it in Assets/Plugins;
// iOS / WebGL Unity builds link it statically: define MOVY_STATIC so DllImport uses "__Internal").
using System;
using System.Runtime.InteropServices;

namespace Movy
{
    public enum Gait { Walk = 0, Jog = 1, Run = 2, Sprint = 3, Crouch = 4 }
    public enum Axes { GLTF = 0, Unity = 1, Unreal = 2 }
    public enum State { Moving = 0, Jumping = 1, Crouched = 2 }
    public enum Option
    {
        Axes = 0, Scale = 1, Style = 2, FootLock = 3,
        SpeedWalk = 10, SpeedJog = 11, SpeedRun = 12, SpeedSprint = 13, SpeedCrouch = 14,
        ArmSwing = 20, HipYawKeep = 21, HipRollKeep = 22, CrouchDrop = 23, CrouchLean = 24,
    }

    /// <summary>What the player (or your AI) asks for this frame.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct Input
    {
        /// <summary>wanted travel on the ground, length 0..1: (x, z) for Y-up axes, (x, y) for Unreal</summary>
        public float MoveX, MoveZ;
        /// <summary>direction to keep facing (strafe / aim); 0, 0 = face where you go</summary>
        public float FaceX, FaceZ;
        public Gait Gait;
        int jump;
        /// <summary>first-person view pitch (radians, + down)</summary>
        public float AimPitch;
        /// <summary>true on the frame a jump is asked</summary>
        public bool Jump { get => jump != 0; set => jump = value ? 1 : 0; }
    }

    public static class Native
    {
#if MOVY_STATIC || (UNITY_IOS && !UNITY_EDITOR) || (UNITY_WEBGL && !UNITY_EDITOR)
        const string Lib = "__Internal";
#else
        const string Lib = "movy";
#endif
        [DllImport(Lib)] public static extern IntPtr movy_db_load([MarshalAs(UnmanagedType.LPUTF8Str)] string path);
        [DllImport(Lib)] public static extern IntPtr movy_db_load_memory(byte[] data, UIntPtr size);
        [DllImport(Lib)] public static extern void movy_db_free(IntPtr db);
        [DllImport(Lib)] public static extern IntPtr movy_last_error();
        [DllImport(Lib)] public static extern IntPtr movy_version();
        [DllImport(Lib)] public static extern int movy_joint_count(IntPtr db);
        [DllImport(Lib)] public static extern IntPtr movy_joint_name(IntPtr db, int joint);
        [DllImport(Lib)] public static extern int movy_joint_parent(IntPtr db, int joint);
        [DllImport(Lib)] public static extern int movy_joint_find(IntPtr db, [MarshalAs(UnmanagedType.LPUTF8Str)] string name);
        [DllImport(Lib)] public static extern void movy_stand_pose(IntPtr db, int axes, [Out] float[] outXyz);
        [DllImport(Lib)] public static extern IntPtr movy_char_new(IntPtr db, float x, float z, float yaw);
        [DllImport(Lib)] public static extern void movy_char_free(IntPtr c);
        [DllImport(Lib)] public static extern void movy_char_teleport(IntPtr c, float x, float z, float yaw);
        [DllImport(Lib)] public static extern void movy_char_set_option(IntPtr c, int option, float value);
        [DllImport(Lib)] public static extern float movy_char_get_option(IntPtr c, int option);
        [DllImport(Lib)] public static extern void movy_char_update(IntPtr c, ref Input input, float dt);
        [DllImport(Lib)] public static extern void movy_char_positions(IntPtr c, [Out] float[] outXyz);
        [DllImport(Lib)] public static extern void movy_char_rotations(IntPtr c, [Out] float[] outXyzw);
        [DllImport(Lib)] public static extern void movy_char_root(IntPtr c, [Out] float[] out3);
        [DllImport(Lib)] public static extern void movy_char_contacts(IntPtr c, [Out] float[] out4);
        [DllImport(Lib)] public static extern float movy_char_speed(IntPtr c);
        [DllImport(Lib)] public static extern int movy_char_state(IntPtr c);
        [DllImport(Lib)] public static extern int movy_db_add_style(IntPtr db, [MarshalAs(UnmanagedType.LPUTF8Str)] string path);
        [DllImport(Lib)] public static extern int movy_db_add_style_memory(IntPtr db, byte[] data, UIntPtr size);
        [DllImport(Lib)] public static extern int movy_style_count(IntPtr db);
        [DllImport(Lib)] public static extern IntPtr movy_style_name(IntPtr db, int style);
        [DllImport(Lib)] public static extern IntPtr movy_style_description(IntPtr db, int style);
        [DllImport(Lib)] public static extern int movy_style_find(IntPtr db, [MarshalAs(UnmanagedType.LPUTF8Str)] string name);
        [DllImport(Lib)] public static extern int movy_char_set_style(IntPtr c, int style);
        [DllImport(Lib)] public static extern int movy_char_get_style(IntPtr c);

        internal static string Error() => "movy: " + (Marshal.PtrToStringAnsi(movy_last_error()) ?? "?");
    }

    /// <summary>The motion database (Movy-Moves.gguf). Read-only once loaded: share it between characters and threads.</summary>
    public sealed class Database : IDisposable
    {
        internal IntPtr Handle;
        public readonly int JointCount;
        public readonly string[] JointNames;
        public readonly int[] JointParents;

        public Database(string path) : this(Native.movy_db_load(path)) { }
        public Database(byte[] data) : this(Native.movy_db_load_memory(data, (UIntPtr)data.Length)) { }
        Database(IntPtr h)
        {
            if (h == IntPtr.Zero) throw new InvalidOperationException(Native.Error());
            Handle = h; JointCount = Native.movy_joint_count(h);
            JointNames = new string[JointCount]; JointParents = new int[JointCount];
            for (int j = 0; j < JointCount; j++) { JointNames[j] = Marshal.PtrToStringAnsi(Native.movy_joint_name(h, j)); JointParents[j] = Native.movy_joint_parent(h, j); }
        }
        /// <summary>index of a joint by name ("Hips", "LeftKnee", ...), or -1</summary>
        public int Joint(string name) => Array.IndexOf(JointNames, name);
        /// <summary>the pose rotations are measured from: standing relaxed, arms hanging, facing forward</summary>
        public float[] StandPose(Axes axes) { var o = new float[JointCount * 3]; Native.movy_stand_pose(Handle, (int)axes, o); return o; }
        /// <summary>adds a movement style (models/styles/&lt;Style&gt;.gguf, one of 100STYLE's 100); returns its index for Character.Style</summary>
        public int AddStyle(string path) { int i = Native.movy_db_add_style(Handle, path); if (i < 0) throw new InvalidOperationException(Native.Error()); return i; }
        public int AddStyle(byte[] data) { int i = Native.movy_db_add_style_memory(Handle, data, (UIntPtr)data.Length); if (i < 0) throw new InvalidOperationException(Native.Error()); return i; }
        /// <summary>1 + the styles added (style 0 is the base motion)</summary>
        public int StyleCount => Native.movy_style_count(Handle);
        /// <summary>index of an added style by name, or -1</summary>
        public int FindStyle(string name) => Native.movy_style_find(Handle, name);
        public string StyleName(int i) => Marshal.PtrToStringAnsi(Native.movy_style_name(Handle, i));
        public string StyleDescription(int i) => Marshal.PtrToStringAnsi(Native.movy_style_description(Handle, i));
        public void Dispose() { if (Handle != IntPtr.Zero) { Native.movy_db_free(Handle); Handle = IntPtr.Zero; } GC.SuppressFinalize(this); }
        ~Database() { if (Handle != IntPtr.Zero) Native.movy_db_free(Handle); }
    }

    /// <summary>One character steered through the database (use from one thread at a time).</summary>
    public sealed class Character : IDisposable
    {
        IntPtr handle;
        readonly Database db; // keeps the database alive
        public readonly float[] Positions, Rotations; // refreshed by Update: joint_count * 3, joint_count * 4 (x, y, z, w)
        readonly float[] root = new float[3], contacts = new float[4];

        public Character(Database db, Axes axes = Axes.GLTF, float x = 0, float z = 0, float yaw = 0)
        {
            this.db = db; handle = Native.movy_char_new(db.Handle, 0, 0, 0);
            if (handle == IntPtr.Zero) throw new InvalidOperationException(Native.Error());
            Positions = new float[db.JointCount * 3]; Rotations = new float[db.JointCount * 4];
            Native.movy_char_set_option(handle, (int)Option.Axes, (float)axes);
            Teleport(x, z, yaw);
        }
        public void Teleport(float x, float z, float yaw) { Native.movy_char_teleport(handle, x, z, yaw); Refresh(); }
        public void SetOption(Option o, float v) => Native.movy_char_set_option(handle, (int)o, v);
        public float GetOption(Option o) => Native.movy_char_get_option(handle, (int)o);
        /// <summary>advance by dt seconds (any frame rate)</summary>
        public void Update(Input input, float dt) { Native.movy_char_update(handle, ref input, dt); Refresh(); }
        /// <summary>x, z (Unreal: x, y) on the ground, and facing yaw (radians)</summary>
        public (float x, float z, float yaw) Root { get { Native.movy_char_root(handle, root); return (root[0], root[1], root[2]); } }
        /// <summary>feet on the ground 0..1: left heel, left ball, right heel, right ball</summary>
        public float[] Contacts { get { Native.movy_char_contacts(handle, contacts); return contacts; } }
        public float Speed => Native.movy_char_speed(handle);
        public State State => (State)Native.movy_char_state(handle);
        /// <summary>the movement style (0: the base motion; else an index from Database.AddStyle)</summary>
        public int Style { get => Native.movy_char_get_style(handle); set => Native.movy_char_set_style(handle, value); }
        void Refresh() { Native.movy_char_positions(handle, Positions); Native.movy_char_rotations(handle, Rotations); }
        public void Dispose() { if (handle != IntPtr.Zero) { Native.movy_char_free(handle); handle = IntPtr.Zero; } GC.SuppressFinalize(this); }
        ~Character() { if (handle != IntPtr.Zero) Native.movy_char_free(handle); }
    }
}
