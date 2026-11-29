/* Movy in C: a character walks, turns, jogs and jumps; prints where it is and where its feet are.
     make && ./movy_walk ../../models/Movy-Moves.gguf                                                        */
#include <stdio.h>
#include "movy.h"

int main(int argc, char **argv) {
  movy_db *db = movy_db_load(argc > 1 ? argv[1] : "models/Movy-Moves.gguf");
  if (!db) { fprintf(stderr, "movy: %s\n", movy_last_error()); return 1; }
  movy_char *hero = movy_char_new(db, 0, 0, 0);            /* at the origin, facing +Z */
  const int lfoot = movy_joint_find(db, "LeftAnkle"), hips = movy_joint_find(db, "Hips");
  float pos[MOVY_MAX_JOINTS * 3], rot[MOVY_MAX_JOINTS * 4], root[3], feet[4];

  for (int frame = 0; frame < 6 * 60; frame++) {          /* 6 seconds at 60 fps */
    const float t = frame / 60.0f;
    movy_input in = {{0}};
    in.move[1] = 1;                                         /* forward... */
    if (t > 2) { in.move[0] = 1; in.move[1] = 0; }          /* ...then turn to +X */
    in.gait = t > 3 ? MOVY_JOG : MOVY_WALK;
    in.jump = frame == 4 * 60;                              /* jump once, at 4 s */
    movy_char_update(hero, &in, 1.0f / 60);

    movy_char_positions(hero, pos);                         /* 28 joints, world space */
    movy_char_rotations(hero, rot);                         /* for your skeleton */
    movy_char_root(hero, root);
    movy_char_contacts(hero, feet);
    if (frame % 30 == 0)
      printf("t=%.1fs root (%5.2f, %5.2f) facing %5.2f rad  speed %.2f m/s  hips %.2f m  left ankle y %.3f  feet [%.0f %.0f %.0f %.0f]%s\n",
             t, root[0], root[1], root[2], movy_char_speed(hero), pos[hips * 3 + 1], pos[lfoot * 3 + 1],
             feet[0], feet[1], feet[2], feet[3], movy_char_state(hero) == MOVY_STATE_JUMPING ? "  (jumping)" : "");
  }
  movy_char_free(hero);
  movy_db_free(db);
  return 0;
}
