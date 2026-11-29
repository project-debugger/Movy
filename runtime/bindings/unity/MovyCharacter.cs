// Movy for Unity: drives any Humanoid (Mixamo, VRoid, UMA, your own) with Movy's motion-matched locomotion.
//
// Setup: put libmovy (runtime/c: movy.dll / libmovy.dylib / libmovy.so) in Assets/Plugins, Movy.cs and this file in
// Assets/Scripts, Movy-Moves.gguf in Assets/StreamingAssets. Add this component to a character whose Animator has a
// Humanoid avatar (no controller needed: this component poses the bones itself, in LateUpdate). WASD / left stick
// moves relative to the camera, Shift jogs, Ctrl sprints, C crouches, Space jumps.
//
// Retargeting: Movy gives each joint's world rotation as a turn from its stand pose. At start each bone's bind
// rotation is recorded with the turn that lays its bind direction onto the stand pose's (so a T-pose or A-pose rig
// works), then every frame: bone.rotation = movyRotation * standOffset * bindRotation.
using UnityEngine;

[RequireComponent(typeof(Animator))]
public class MovyCharacter : MonoBehaviour
{
    public string databaseFile = "Movy-Moves.gguf"; // in StreamingAssets
    [Tooltip("Movement style: one of 100STYLE's 100 (Zombie, Old, Proud, ...) from StreamingAssets/styles/; empty: the base motion")]
    public string style = "";
    public Transform cameraTransform;
    public bool readKeyboard = true;
    [HideInInspector] public Movy.Input input; // set from your own code (AI, network) with readKeyboard off

    static Movy.Database db;
    Movy.Character hero;
    Animator anim;
    Transform[] bones;            // per Movy joint (null: no matching bone)
    Quaternion[] bindRot;         // the bone's world rotation at bind, in the character's frame
    Quaternion[] standOffset;     // turns the bone's bind direction onto Movy's stand-pose direction
    int hips;

    static readonly (string movy, HumanBodyBones unity, string child)[] Map = {
        ("Hips", HumanBodyBones.Hips, "Chest"), ("Chest", HumanBodyBones.Spine, "Chest2"), ("Chest2", HumanBodyBones.Chest, "Chest3"),
        ("Chest3", HumanBodyBones.UpperChest, "Neck"), ("Neck", HumanBodyBones.Neck, "Head"), ("Head", HumanBodyBones.Head, "HeadEnd"),
        ("LeftCollar", HumanBodyBones.LeftShoulder, "LeftShoulder"), ("LeftShoulder", HumanBodyBones.LeftUpperArm, "LeftElbow"),
        ("LeftElbow", HumanBodyBones.LeftLowerArm, "LeftWrist"), ("LeftWrist", HumanBodyBones.LeftHand, "LeftWristEnd"),
        ("RightCollar", HumanBodyBones.RightShoulder, "RightShoulder"), ("RightShoulder", HumanBodyBones.RightUpperArm, "RightElbow"),
        ("RightElbow", HumanBodyBones.RightLowerArm, "RightWrist"), ("RightWrist", HumanBodyBones.RightHand, "RightWristEnd"),
        ("LeftHip", HumanBodyBones.LeftUpperLeg, "LeftKnee"), ("LeftKnee", HumanBodyBones.LeftLowerLeg, "LeftAnkle"),
        ("LeftAnkle", HumanBodyBones.LeftFoot, "LeftToe"), ("LeftToe", HumanBodyBones.LeftToes, "LeftToeEnd"),
        ("RightHip", HumanBodyBones.RightUpperLeg, "RightKnee"), ("RightKnee", HumanBodyBones.RightLowerLeg, "RightAnkle"),
        ("RightAnkle", HumanBodyBones.RightFoot, "RightToe"), ("RightToe", HumanBodyBones.RightToes, "RightToeEnd"),
    };

    void Start()
    {
        anim = GetComponent<Animator>(); anim.enabled = false; // Movy poses the bones
        if (db == null) db = new Movy.Database(System.IO.Path.Combine(Application.streamingAssetsPath, databaseFile));
        hero = new Movy.Character(db, Movy.Axes.Unity, transform.position.x, transform.position.z, transform.eulerAngles.y * Mathf.Deg2Rad);
        SetStyle(style);
        if (!cameraTransform && Camera.main) cameraTransform = Camera.main.transform;

        int n = db.JointCount; bones = new Transform[n]; bindRot = new Quaternion[n]; standOffset = new Quaternion[n];
        float[] stand = db.StandPose(Movy.Axes.Unity);
        Vector3 S(int j) => new Vector3(stand[j * 3], stand[j * 3 + 1], stand[j * 3 + 2]);
        hips = db.Joint("Hips");
        // the character's size: its hips' height against Movy's (0.99 m)
        var hipBone = anim.GetBoneTransform(HumanBodyBones.Hips);
        hero.SetOption(Movy.Option.Scale, Mathf.Max(0.2f, (hipBone.position.y - transform.position.y) / S(hips).y));
        Quaternion toLocal = Quaternion.Inverse(transform.rotation);
        foreach (var (movy, unity, child) in Map)
        {
            int j = db.Joint(movy), c = db.Joint(child); var b = anim.GetBoneTransform(unity);
            if (j < 0 || b == null) continue;
            // the bone's bind direction: toward its child bone (or the next mapped bone), in the character's frame
            Transform cb = null;
            foreach (var m in Map) if (m.movy == child) cb = anim.GetBoneTransform(m.unity);
            Vector3 bindDir = cb ? toLocal * (cb.position - b.position) : toLocal * (b.rotation * Vector3.up);
            if (movy == "Hips") { var sp = anim.GetBoneTransform(HumanBodyBones.Spine); if (sp) bindDir = toLocal * (sp.position - b.position); }
            bones[j] = b; bindRot[j] = toLocal * b.rotation;
            standOffset[j] = Quaternion.FromToRotation(bindDir, S(c) - S(j));
        }
    }

    void Update()
    {
        if (readKeyboard)
        {
            Vector2 stick = new Vector2(Input.GetAxisRaw("Horizontal"), Input.GetAxisRaw("Vertical"));
            Vector3 fwd = cameraTransform ? Vector3.ProjectOnPlane(cameraTransform.forward, Vector3.up).normalized : Vector3.forward;
            Vector3 right = Vector3.Cross(Vector3.up, fwd);
            Vector3 move = Vector3.ClampMagnitude(fwd * stick.y + right * stick.x, 1);
            input.MoveX = move.x; input.MoveZ = move.z;
            input.Gait = Input.GetKey(KeyCode.C) ? Movy.Gait.Crouch : Input.GetKey(KeyCode.LeftControl) ? Movy.Gait.Sprint : Input.GetKey(KeyCode.LeftShift) ? Movy.Gait.Jog : Movy.Gait.Walk;
            input.Jump = Input.GetKeyDown(KeyCode.Space);
        }
        hero.Update(input, Time.deltaTime);
        input.Jump = false;
    }

    void LateUpdate()
    {
        var p = hero.Positions; var r = hero.Rotations;
        var root = hero.Root;
        transform.SetPositionAndRotation(new Vector3(root.x, transform.position.y, root.z), Quaternion.identity);
        for (int j = 0; j < bones.Length; j++)
        {
            if (!bones[j]) continue;
            var q = new Quaternion(r[j * 4], r[j * 4 + 1], r[j * 4 + 2], r[j * 4 + 3]);
            bones[j].rotation = q * standOffset[j] * bindRot[j];
        }
        bones[hips].position = new Vector3(p[hips * 3], p[hips * 3 + 1] + transform.position.y, p[hips * 3 + 2]);
    }

    /// <summary>Switches the movement style by name ("" for the base motion), loading its file the first time.</summary>
    public void SetStyle(string name)
    {
        style = name ?? "";
        if (style.Length == 0) { hero.Style = 0; return; }
        int i = db.FindStyle(style);
        if (i < 0) i = db.AddStyle(System.IO.Path.Combine(Application.streamingAssetsPath, "styles", style + ".gguf"));
        hero.Style = i;
    }

    void OnDestroy() => hero?.Dispose();

    // footsteps: a contact rising past 0.5 (heel or ball of either foot)
    public float[] Contacts => hero.Contacts;
    public Movy.State State => hero.State;
    public float Speed => hero.Speed;
}
