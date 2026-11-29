/* dumps the C runtime's undrawn world pose for the scripted input, to compare with the web runtime (tools/parity.cjs):
     cc -O2 -DMOVY_DEBUG_API tests/parity_dump.c movy.c -lm -o parity_dump && ./parity_dump ../../models/Movy-Moves.gguf > c.txt */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "../movy.h"
#include "script.h"
MOVY_API void movy__debug_world(const movy_char *c, float *out);
MOVY_API int movy__debug_frame(const movy_char *c, int *mir);
int main(int argc, char **argv) {
  movy_db *db = movy_db_load(argc > 1 ? argv[1] : "../../models/Movy-Moves.gguf");
  if (!db) { fprintf(stderr, "%s\n", movy_last_error()); return 1; }
  const double dt = argc > 2 ? 1.0 / atof(argv[2]) : 1.0 / 60;
  movy_char *c = movy_char_new(db, 0, 0, 0); movy_char_set_option(c, MOVY_OPT_STYLE, 0);
  float W[MOVY_MAX_JOINTS * 3]; const int P = movy_joint_count(db);
  for (int i = 0; i * dt < 17; i++) {
    movy_input in; script_at(i * dt, &in); movy_char_update(c, &in, (float)dt);
    int mir, f = movy__debug_frame(c, &mir); movy__debug_world(c, W);
    printf("%d %d %d", i, f, mir); for (int k = 0; k < P * 3; k++) printf(" %.6f", W[k]); printf("\n");
  }
  movy_char_free(c); movy_db_free(db); return 0;
}
