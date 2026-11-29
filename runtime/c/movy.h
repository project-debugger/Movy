/*
 * Movy: realistic human locomotion from real motion capture, as a small portable C library.
 *
 * One file to compile (movy.c), no dependencies beyond the C standard library and libm. It reads
 * models/Movy-Moves.gguf (recorded walking, jogging, running, sprinting, side-stepping, crouch-walking and
 * jumping), steers a character through it by motion matching (the way current AAA games move their
 * characters), keeps its feet planted, and gives you, every frame, the world position and rotation of each of
 * its 28 joints, ready to drive your own skeleton. It is the same controller as the web runtime
 * (runtime/web/humannet.js) frame for frame.
 *
 *   movy_db *db = movy_db_load("models/Movy-Moves.gguf");          // once (builds its search index, ~0.1 s)
 *   movy_char *c = movy_char_new(db, 0, 0, 0);                    // one per character
 *   movy_input in = {0}; in.move[1] = 1; in.gait = MOVY_WALK;     // stick forward
 *   movy_char_update(c, &in, dt);                                 // every frame
 *   float pos[MOVY_MAX_JOINTS * 3], rot[MOVY_MAX_JOINTS * 4];
 *   movy_char_positions(c, pos); movy_char_rotations(c, rot);     // drive your skeleton
 *   movy_char_set_style(c, movy_db_add_style(db, "models/styles/Zombie.gguf"));   // optional: one of 100 styles
 *
 * Units: metres and radians (Unreal axes: centimetres). Axes: glTF / three.js / Godot by default (Y up, right
 * handed, a character facing +Z); MOVY_AXES_UNITY and MOVY_AXES_UNREAL convert everything in and out.
 *
 * Thread safety: a movy_db is read-only once loaded (and its styles added) and may be shared by any number of
 * characters on any threads; each movy_char must be used by one thread at a time. movy_last_error() is per process.
 *
 * Licence: code Apache-2.0 (LICENSE); the motion data in Movy-Moves.gguf has its own terms (MODEL_LICENSE, NOTICE).
 */
#ifndef MOVY_H
#define MOVY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(MOVY_SHARED)
#  ifdef MOVY_BUILD
#    define MOVY_API __declspec(dllexport)
#  else
#    define MOVY_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define MOVY_API __attribute__((visibility("default")))
#else
#  define MOVY_API
#endif

#define MOVY_VERSION "1.0.0"
#define MOVY_MAX_JOINTS 64

typedef struct movy_db movy_db;
typedef struct movy_char movy_char;

/* how the character moves (each a recorded manner of moving, not a speed-up of another) */
enum movy_gait { MOVY_WALK = 0, MOVY_JOG = 1, MOVY_RUN = 2, MOVY_SPRINT = 3, MOVY_CROUCH = 4 };

/* coordinate conventions for everything going in and out */
enum movy_axes {
  MOVY_AXES_GLTF = 0,   /* Y up, right handed, metres (glTF, three.js, Godot, Blender's glTF export, Bevy) */
  MOVY_AXES_UNITY = 1,  /* Y up, left handed (X right, Z forward), metres */
  MOVY_AXES_UNREAL = 2  /* Z up, left handed (X forward, Y right), centimetres */
};

/* what the player (or your AI) asks for this frame */
typedef struct movy_input {
  float move[2];    /* wanted travel on the ground, length 0..1 (a stick): (x, z) for Y-up axes, (x, y) for Unreal */
  float face[2];    /* direction to keep facing while moving (strafing, aiming); 0,0 = face where you go */
  int gait;         /* enum movy_gait */
  int jump;         /* non-zero on the frame a jump is asked (it plays from wind-up to landing) */
  float aim_pitch;  /* first-person view pitch (radians, + down): the upper body follows it. 0 if unused */
} movy_input;

/* tuning, movy_char_set_option */
enum movy_option {
  MOVY_OPT_AXES = 0,          /* enum movy_axes (default MOVY_AXES_GLTF) */
  MOVY_OPT_SCALE = 1,         /* character size, 1 = the recorded ~1.75 m adult (default 1) */
  MOVY_OPT_STYLE = 2,         /* 1: the demo's finish (trunk lean, arm swing, spine dynamics); 0: raw recording */
  MOVY_OPT_FOOT_LOCK = 3,     /* 1: planted feet hold still (two-bone leg IK); 0: off (default 1) */
  MOVY_OPT_SPEED_WALK = 10,   /* m/s for each gait (defaults 1.5, 2.7, 3.3, 4.4, 0.9) */
  MOVY_OPT_SPEED_JOG = 11,
  MOVY_OPT_SPEED_RUN = 12,
  MOVY_OPT_SPEED_SPRINT = 13,
  MOVY_OPT_SPEED_CROUCH = 14,
  MOVY_OPT_ARM_SWING = 20,    /* arm swing gain walking (default 1.7) */
  MOVY_OPT_HIP_YAW_KEEP = 21, /* share of the recorded hip swivel kept (default 0.6) */
  MOVY_OPT_HIP_ROLL_KEEP = 22,/* share of the recorded hip drop kept (default 0.75) */
  MOVY_OPT_CROUCH_DROP = 23,  /* how far the hips sink crouching, m (default 0.18) */
  MOVY_OPT_CROUCH_LEAN = 24   /* torso tip crouching, degrees (default 25) */
};

/* what the character is doing (movy_char_state) */
enum movy_state { MOVY_STATE_MOVING = 0, MOVY_STATE_JUMPING = 1, MOVY_STATE_CROUCHED = 2 };

/* ---- motion database (models/Movy-Moves.gguf) ---- */
MOVY_API movy_db *movy_db_load(const char *path);                       /* NULL on failure: see movy_last_error() */
MOVY_API movy_db *movy_db_load_memory(const void *data, size_t size);   /* the file's bytes (copied) */
MOVY_API void movy_db_free(movy_db *db);
MOVY_API const char *movy_last_error(void);
MOVY_API const char *movy_version(void);

MOVY_API int movy_joint_count(const movy_db *db);                       /* 28 */
MOVY_API const char *movy_joint_name(const movy_db *db, int joint);     /* "Hips", "LeftKnee", ... */
MOVY_API int movy_joint_parent(const movy_db *db, int joint);           /* -1 for the root (Hips) */
MOVY_API int movy_joint_find(const movy_db *db, const char *name);      /* -1 if absent */
MOVY_API int movy_clip_count(const movy_db *db);
MOVY_API int movy_frame_count(const movy_db *db);
/* the standing pose the rotations are measured from: a person standing relaxed, arms hanging, facing +Z at the
   origin (in the given axes; scale 1). Pose your own skeleton like this once to bind it (see movy_char_rotations) */
MOVY_API void movy_stand_pose(const movy_db *db, int axes, float *out_xyz);

/* ---- movement styles: models/styles/<Style>.gguf, 100STYLE's 100 manners of moving (Aeroplane ... Zombie) ----
   A style is added to the database (its frames appended, ~0.1 s); a character set to it stands, walks and runs in it at
   the style's own recorded paces (jumps and crouching stay the base's). Add styles before characters update on other
   threads: adding changes the database. Style 0 is the base motion. */
MOVY_API int movy_db_add_style(movy_db *db, const char *path);                        /* -> style index (>= 1), -1 on failure */
MOVY_API int movy_db_add_style_memory(movy_db *db, const void *data, size_t size);
MOVY_API int movy_style_count(const movy_db *db);                                     /* 1 + styles added */
MOVY_API const char *movy_style_name(const movy_db *db, int style);                   /* "Neutral" (the base), "Zombie", ... */
MOVY_API const char *movy_style_description(const movy_db *db, int style);
MOVY_API int movy_style_find(const movy_db *db, const char *name);                    /* -1 if not added */

/* ---- characters ---- */
MOVY_API movy_char *movy_char_new(const movy_db *db, float x, float z, float yaw); /* ground position, facing */
MOVY_API void movy_char_free(movy_char *c);
MOVY_API void movy_char_teleport(movy_char *c, float x, float z, float yaw);
MOVY_API void movy_char_set_option(movy_char *c, int option, float value);
MOVY_API float movy_char_get_option(const movy_char *c, int option);
/* advance by dt seconds (any frame rate: the motion steps at 60 Hz inside and is interpolated) */
MOVY_API void movy_char_update(movy_char *c, const movy_input *in, float dt);
/* world position of every joint, joint_count * 3 floats */
MOVY_API void movy_char_positions(const movy_char *c, float *out_xyz);
/* world rotation of every joint as a quaternion (x, y, z, w), joint_count * 4 floats: the turn from the stand pose
   (movy_stand_pose) to now, the character's facing included. For a skeleton bound in that pose:
   bone_world_rotation = rot[j] * bone_world_rotation_in_stand_pose. Joint j's rotation turns the bone from j to
   its child (end joints copy their parent's) */
MOVY_API void movy_char_rotations(const movy_char *c, float *out_xyzw);
/* the root on the ground: x, z (Unreal: x, y), facing yaw (radians; 0 = +Z, Unreal and Unity: their own yaw) */
MOVY_API void movy_char_root(const movy_char *c, float out[3]);
/* feet on the ground 0..1: left heel, left ball, right heel, right ball (footstep sounds: a rise past 0.5) */
MOVY_API void movy_char_contacts(const movy_char *c, float out[4]);
MOVY_API float movy_char_speed(const movy_char *c);                     /* ground speed, m/s (smoothed) */
MOVY_API int movy_char_state(const movy_char *c);                       /* enum movy_state */
MOVY_API int movy_char_set_style(movy_char *c, int style);              /* -> the style now set (0 if out of range) */
MOVY_API int movy_char_get_style(const movy_char *c);

#ifdef __cplusplus
}
#endif
#endif
