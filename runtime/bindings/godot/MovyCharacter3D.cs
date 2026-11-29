// Movy for Godot 4.3+ (.NET edition): drives a Skeleton3D (any humanoid glTF / FBX import) with Movy's locomotion.
//
// Setup: copy runtime/bindings/csharp/Movy.cs and this file into your project; put libmovy (runtime/c: `make`, or
// movy.dll) next to the Godot executable / in the project root, and Movy-Moves.gguf in res://movy/. Add this script to
// a Node3D that has your character (with its Skeleton3D) as a child; set BoneMap if the bone names differ from the
// defaults (Mixamo's, as imported by Godot). Arrow keys / WASD (ui_* actions) move, Shift jogs, Space jumps.
// Retargeting: bone pose = MovyRotation * StandOffset * BindPose (each bone's bind direction laid onto Movy's stand
// pose first, so T-pose and A-pose rigs both work). Godot is Y up, right handed: Movy's glTF axes.
using Godot;
using System.Collections.Generic;

public partial class MovyCharacter3D : Node3D
{
    [Export] public string DatabasePath = "res://movy/Movy-Moves.gguf";
    [Export] public NodePath SkeletonPath = "Armature/Skeleton3D";
    [Export] public bool ReadInput = true;
    /// <summary>movement style: one of 100STYLE's 100 (Zombie, Old, Proud, ...) from res://movy/styles/; empty: the base motion</summary>
    [Export] public string Style = "";
    public Movy.Input Input; // set from code (AI, network) with ReadInput off

    static Movy.Database db;
    Movy.Character hero;
    Skeleton3D skel;
    int[] bone;              // per Movy joint: the skeleton's bone (-1: none)
    Quaternion[] bindRot, standOffset;
    int hips;

    public Dictionary<string, string> BoneMap = new() {
        ["Hips"] = "mixamorig_Hips", ["Chest"] = "mixamorig_Spine", ["Chest2"] = "mixamorig_Spine1", ["Chest3"] = "mixamorig_Spine2",
        ["Neck"] = "mixamorig_Neck", ["Head"] = "mixamorig_Head",
        ["LeftCollar"] = "mixamorig_LeftShoulder", ["LeftShoulder"] = "mixamorig_LeftArm", ["LeftElbow"] = "mixamorig_LeftForeArm", ["LeftWrist"] = "mixamorig_LeftHand",
        ["RightCollar"] = "mixamorig_RightShoulder", ["RightShoulder"] = "mixamorig_RightArm", ["RightElbow"] = "mixamorig_RightForeArm", ["RightWrist"] = "mixamorig_RightHand",
        ["LeftHip"] = "mixamorig_LeftUpLeg", ["LeftKnee"] = "mixamorig_LeftLeg", ["LeftAnkle"] = "mixamorig_LeftFoot", ["LeftToe"] = "mixamorig_LeftToeBase",
        ["RightHip"] = "mixamorig_RightUpLeg", ["RightKnee"] = "mixamorig_RightLeg", ["RightAnkle"] = "mixamorig_RightFoot", ["RightToe"] = "mixamorig_RightToeBase",
    };

    public override void _Ready()
    {
        db ??= new Movy.Database(ProjectSettings.GlobalizePath(DatabasePath));
        skel = GetNode<Skeleton3D>(SkeletonPath);
        var start = GlobalPosition;
        hero = new Movy.Character(db, Movy.Axes.GLTF, start.X, start.Z, GlobalRotation.Y);
        SetStyle(Style);

        int n = db.JointCount; bone = new int[n]; bindRot = new Quaternion[n]; standOffset = new Quaternion[n];
        var stand = db.StandPose(Movy.Axes.GLTF);
        Vector3 S(int j) => new Vector3(stand[j * 3], stand[j * 3 + 1], stand[j * 3 + 2]);
        hips = db.Joint("Hips");
        for (int j = 0; j < n; j++)
        {
            bone[j] = BoneMap.TryGetValue(db.JointNames[j], out var name) ? skel.FindBone(name) : -1;
        }
        // the character's size: hips height against Movy's
        if (bone[hips] >= 0) hero.SetOption(Movy.Option.Scale, Mathf.Max(0.2f, skel.GetBoneGlobalRest(bone[hips]).Origin.Y * skel.GlobalTransform.Basis.Scale.Y / S(hips).Y));
        for (int j = 0; j < n; j++)
        {
            if (bone[j] < 0) continue;
            int c = -1;
            for (int k = 0; k < n; k++) if (db.JointParents[k] == j && bone[k] >= 0) { c = k; break; }
            if (db.JointNames[j] == "Hips") c = db.Joint("Chest");
            if (c < 0 || bone[c] < 0) { bone[j] = -1; continue; }
            var rest = skel.GetBoneGlobalRest(bone[j]); var restC = skel.GetBoneGlobalRest(bone[c]);
            bindRot[j] = rest.Basis.GetRotationQuaternion();
            standOffset[j] = FromTo(restC.Origin - rest.Origin, S(c) - S(j));
        }
    }

    static Quaternion FromTo(Vector3 a, Vector3 b)
    {
        a = a.Normalized(); b = b.Normalized();
        var axis = a.Cross(b); float d = a.Dot(b);
        if (axis.LengthSquared() < 1e-12f) return d > 0 ? Quaternion.Identity : new Quaternion(a.Cross(Mathf.Abs(a.X) < 0.9f ? Vector3.Right : Vector3.Up).Normalized(), Mathf.Pi);
        return new Quaternion(axis.Normalized(), Mathf.Atan2(axis.Length(), d));
    }

    public override void _Process(double delta)
    {
        if (ReadInput)
        {
            var stick = Godot.Input.GetVector("ui_left", "ui_right", "ui_up", "ui_down");
            var cam = GetViewport().GetCamera3D();
            var fwd = cam != null ? -cam.GlobalBasis.Z with { Y = 0 } : Vector3.Forward; fwd = fwd.Normalized();
            var right = fwd.Cross(Vector3.Up);
            var move = (fwd * -stick.Y + right * stick.X).LimitLength(1);
            Input.MoveX = move.X; Input.MoveZ = move.Z;
            Input.Gait = Godot.Input.IsKeyPressed(Key.Shift) ? Movy.Gait.Jog : Movy.Gait.Walk;
            Input.Jump = Godot.Input.IsActionJustPressed("ui_accept");
        }
        hero.Update(Input, (float)delta);
        Input.Jump = false;

        // root on the ground; bones posed in the skeleton's space (the skeleton node unrotated under this node)
        var root = hero.Root;
        GlobalPosition = new Vector3(root.x, GlobalPosition.Y, root.z);
        GlobalRotation = Vector3.Zero;
        var p = hero.Positions; var r = hero.Rotations;
        // parents first (Movy's joints are ordered so): each bone's local rotation under its parent's current pose
        for (int j = 0; j < bone.Length; j++)
        {
            if (bone[j] < 0) continue;
            var g = new Quaternion(r[j * 4], r[j * 4 + 1], r[j * 4 + 2], r[j * 4 + 3]) * standOffset[j] * bindRot[j];
            int pb = skel.GetBoneParent(bone[j]);
            var parent = pb >= 0 ? skel.GetBoneGlobalPose(pb) : Transform3D.Identity;
            skel.SetBonePoseRotation(bone[j], (parent.Basis.GetRotationQuaternion().Inverse() * g).Normalized());
            if (j == hips) // the hips go where Movy's are (in the skeleton's space)
                skel.SetBonePosePosition(bone[j], parent.AffineInverse() * (skel.GlobalTransform.AffineInverse() * new Vector3(p[j * 3], p[j * 3 + 1] + GlobalPosition.Y, p[j * 3 + 2])));
        }
    }

    public void SetStyle(string name)
    {
        Style = name ?? "";
        if (Style.Length == 0) { hero.Style = 0; return; }
        int i = db.FindStyle(Style);
        if (i < 0) i = db.AddStyle(ProjectSettings.GlobalizePath(DatabasePath.GetBaseDir() + "/styles/" + Style + ".gguf"));
        hero.Style = i;
    }

    public override void _ExitTree() => hero?.Dispose();
}
