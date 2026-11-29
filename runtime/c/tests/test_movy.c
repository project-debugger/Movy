/* Movy C runtime tests: cc -O2 tests/test_movy.c movy.c -lm && ./a.out ../../models/Movy-Moves.gguf */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../movy.h"

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void qrot(const float *q, const double *v, double *o) { /* o = q v q* */
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  const double tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  o[0] = v[0] + w * tx + (y * tz - z * ty); o[1] = v[1] + w * ty + (z * tx - x * tz); o[2] = v[2] + w * tz + (x * ty - y * tx);
}
static double angle(const double *a, const double *b) {
  const double la = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]), lb = sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
  double c = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (la * lb); if (c > 1) c = 1; if (c < -1) c = -1; return acos(c) * 180 / 3.14159265358979;
}
static void walk(movy_char *c, float mx, float mz, int gait, double secs) {
  movy_input in; memset(&in, 0, sizeof in); in.move[0] = mx; in.move[1] = mz; in.gait = gait;
  for (int i = 0; i < secs * 60; i++) movy_char_update(c, &in, 1.0f / 60);
}

int main(int argc, char **argv) {
  const char *path = argc > 1 ? argv[1] : "../../models/Movy-Moves.gguf";
  /* errors */
  CHECK(movy_db_load("/nonexistent/x.gguf") == NULL && strstr(movy_last_error(), "cannot open"), "missing file: %s", movy_last_error());
  CHECK(movy_db_load_memory("GGUF\3\0\0\0garbage-garbage-garbage", 28) == NULL, "garbage accepted");
  CHECK(movy_db_load_memory("nope", 4) == NULL, "non-GGUF accepted");
  CHECK(movy_char_new(NULL, 0, 0, 0) == NULL, "char without db");
  movy_char_update(NULL, NULL, 0.016f); /* no crash */

  clock_t t0 = clock();
  movy_db *db = movy_db_load(path);
  if (!db) { printf("FAIL load: %s\n", movy_last_error()); return 1; }
  printf("loaded %d joints, %d clips, %d frames in %.0f ms\n", movy_joint_count(db), movy_clip_count(db), movy_frame_count(db), (clock() - t0) * 1000.0 / CLOCKS_PER_SEC);
  const int P = movy_joint_count(db);
  CHECK(P == 28, "joints %d", P);
  CHECK(movy_joint_find(db, "Hips") == 0 && movy_joint_parent(db, 0) == -1, "root");
  CHECK(!strcmp(movy_joint_name(db, movy_joint_find(db, "LeftKnee")), "LeftKnee"), "names");
  CHECK(movy_joint_find(db, "Tail") == -1 && movy_joint_name(db, 99) == NULL, "absent joints");

  /* walking forward goes forward at about the walking speed, feet on the ground */
  movy_char *c = movy_char_new(db, 0, 0, 0);
  walk(c, 0, 1, MOVY_WALK, 4);
  float root[3], pos[MOVY_MAX_JOINTS * 3], rot[MOVY_MAX_JOINTS * 4], ct[4];
  movy_char_root(c, root); movy_char_positions(c, pos); movy_char_contacts(c, ct);
  printf("walk 4 s: root (%.2f, %.2f) yaw %.2f, speed %.2f m/s, hips %.2f m\n", root[0], root[1], root[2], movy_char_speed(c), pos[1]);
  CHECK(root[1] > 3.5 && root[1] < 6.5 && fabsf(root[0]) < 0.6, "walked to (%.2f, %.2f)", root[0], root[1]);
  CHECK(movy_char_speed(c) > 1.2 && movy_char_speed(c) < 1.8, "walk speed %.2f", movy_char_speed(c));
  CHECK(pos[1] > 0.85 && pos[1] < 1.05, "hips height %.2f", pos[1]);
  { int la = movy_joint_find(db, "LeftToe"), ra = movy_joint_find(db, "RightToe"); CHECK(pos[la * 3 + 1] >= 0.0039f && pos[ra * 3 + 1] >= 0.0039f, "toes below the floor"); }

  /* rotations carry the stand pose's bones onto the current ones */
  { float st[MOVY_MAX_JOINTS * 3]; movy_stand_pose(db, MOVY_AXES_GLTF, st); movy_char_rotations(c, rot);
    double worst = 0; int wj = -1;
    for (int j = 1; j < P; j++) {
      int ch = -1; for (int k = 1; k < P; k++) if (movy_joint_parent(db, k) == j) { ch = k; break; }
      if (ch < 0) continue;
      const double s[3] = {st[ch * 3] - st[j * 3], st[ch * 3 + 1] - st[j * 3 + 1], st[ch * 3 + 2] - st[j * 3 + 2]}, n[3] = {pos[ch * 3] - pos[j * 3], pos[ch * 3 + 1] - pos[j * 3 + 1], pos[ch * 3 + 2] - pos[j * 3 + 2]};
      double r[3]; qrot(rot + j * 4, s, r); const double a = angle(r, n); if (a > worst) { worst = a; wj = j; }
      const float *q = rot + j * 4; CHECK(fabs(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] - 1) < 1e-4, "quat not unit at %d", j);
    }
    printf("rotations: worst bone direction error %.2f deg (%s)\n", worst, wj >= 0 ? movy_joint_name(db, wj) : "-");
    CHECK(worst < 0.5, "bone direction error %.2f deg at %s", worst, movy_joint_name(db, wj)); }

  /* axes: Unity and Unreal see the same motion, converted */
  { movy_char *u = movy_char_new(db, 0, 0, 0), *e = movy_char_new(db, 0, 0, 0), *g = movy_char_new(db, 0, 0, 0);
    movy_char_set_option(u, MOVY_OPT_AXES, MOVY_AXES_UNITY); movy_char_set_option(e, MOVY_OPT_AXES, MOVY_AXES_UNREAL);
    movy_char_teleport(u, 0, 0, 0); movy_char_teleport(e, 0, 0, 0);
    /* the same world direction (glTF +x = left of a character facing +z) in each convention: Unity -x, Unreal -y */
    walk(g, 1, 0, MOVY_WALK, 3); walk(u, -1, 0, MOVY_WALK, 3); walk(e, 0, -1, MOVY_WALK, 3);
    float pg[MOVY_MAX_JOINTS * 3], pu[MOVY_MAX_JOINTS * 3], pe[MOVY_MAX_JOINTS * 3], rg[MOVY_MAX_JOINTS * 4], ru[MOVY_MAX_JOINTS * 4], re[MOVY_MAX_JOINTS * 4];
    movy_char_positions(g, pg); movy_char_positions(u, pu); movy_char_positions(e, pe); movy_char_rotations(g, rg); movy_char_rotations(u, ru); movy_char_rotations(e, re);
    double dp = 0, dq = 0;
    for (int j = 0; j < P; j++) {
      dp = fmax(dp, fabs(pu[j * 3] + pg[j * 3]) + fabs(pu[j * 3 + 1] - pg[j * 3 + 1]) + fabs(pu[j * 3 + 2] - pg[j * 3 + 2]));
      dp = fmax(dp, fabs(pe[j * 3] / 100 - pg[j * 3 + 2]) + fabs(pe[j * 3 + 1] / 100 + pg[j * 3]) + fabs(pe[j * 3 + 2] / 100 - pg[j * 3 + 1]));
      /* a rotation converted turns converted vectors as the original turns the originals */
      const double v[3] = {0.3, -0.5, 0.8}; double a[3], b[3], vu[3] = {-v[0], v[1], v[2]}, ve[3] = {v[2], -v[0], v[1]};
      qrot(rg + j * 4, v, a); qrot(ru + j * 4, vu, b); dq = fmax(dq, fabs(b[0] + a[0]) + fabs(b[1] - a[1]) + fabs(b[2] - a[2]));
      qrot(re + j * 4, ve, b); dq = fmax(dq, fabs(b[0] - a[2]) + fabs(b[1] + a[0]) + fabs(b[2] - a[1]));
    }
    float r1[3], r2[3]; movy_char_root(g, r1); movy_char_root(e, r2);
    printf("axes: position mismatch %.2e m, rotation mismatch %.2e; root glTF (%.2f, %.2f, yaw %.2f) Unreal (%.0f, %.0f, yaw %.2f)\n", dp, dq, r1[0], r1[1], r1[2], r2[0], r2[1], r2[2]);
    CHECK(dp < 1e-3 && dq < 1e-4, "axes mismatch %g %g", dp, dq);
    CHECK(fabsf(r2[0] - r1[1] * 100) < 0.1f && fabsf(r2[1] + r1[0] * 100) < 0.1f && fabsf(r2[2] + r1[2]) < 1e-4f, "unreal root");
    movy_char_free(u); movy_char_free(e); movy_char_free(g); }

  /* every gait moves at about its speed; crouch is crouched; a jump leaves the ground and lands */
  { const char *names[5] = {"walk", "jog", "run", "sprint", "crouch"}; const float want[5] = {1.5f, 2.7f, 3.3f, 4.4f, 0.9f};
    for (int g = 0; g < 5; g++) {
      movy_char_teleport(c, 0, 0, 0); walk(c, 0, 1, g, 5); movy_char_positions(c, pos);
      printf("  %-6s %.2f m/s (asked %.1f), hips %.2f m, state %d\n", names[g], movy_char_speed(c), want[g], pos[1], movy_char_state(c));
      CHECK(fabsf(movy_char_speed(c) - want[g]) < 0.35f * want[g], "%s speed %.2f", names[g], movy_char_speed(c));
      if (g == MOVY_CROUCH) CHECK(movy_char_state(c) == MOVY_STATE_CROUCHED && pos[1] < 0.8f, "not crouched");
    }
    movy_char_teleport(c, 0, 0, 0); walk(c, 0, 1, MOVY_JOG, 2);
    movy_input in; memset(&in, 0, sizeof in); in.move[1] = 1; in.gait = MOVY_JOG; in.jump = 1;
    float top = 0; int jumped = 0, landed = 0;
    for (int i = 0; i < 150; i++) { movy_char_update(c, &in, 1.0f / 60); in.jump = 0; movy_char_positions(c, pos); if (pos[1] > top) top = pos[1]; if (movy_char_state(c) == MOVY_STATE_JUMPING) jumped = 1; else if (jumped) landed = 1; }
    printf("  jump: hips up to %.2f m, landed %d\n", top, landed);
    CHECK(jumped && landed && top > 1.05f, "jump top %.2f", top); }

  /* determinism: two characters given the same input stay identical; any frame rate gives the same path */
  { movy_char *a = movy_char_new(db, 0, 0, 0), *b = movy_char_new(db, 0, 0, 0);
    walk(a, 0.3f, 1, MOVY_JOG, 3); walk(b, 0.3f, 1, MOVY_JOG, 3);
    float pa[MOVY_MAX_JOINTS * 3], pb[MOVY_MAX_JOINTS * 3]; movy_char_positions(a, pa); movy_char_positions(b, pb);
    CHECK(!memcmp(pa, pb, sizeof(float) * P * 3), "not deterministic");
    movy_char_teleport(b, 0, 0, 0); movy_input in; memset(&in, 0, sizeof in); in.move[0] = 0.3f; in.move[1] = 1; in.gait = MOVY_JOG;
    for (int i = 0; i < 3 * 144; i++) movy_char_update(b, &in, 1.0f / 144);
    float ra[3], rb[3]; movy_char_root(a, ra); movy_char_root(b, rb);
    printf("frame rate: 60 vs 144 fps after 3 s: %.1f cm apart\n", hypot(ra[0] - rb[0], ra[1] - rb[1]) * 100);
    CHECK(hypot(ra[0] - rb[0], ra[1] - rb[1]) < 0.1, "frame-rate dependent");
    movy_char_free(a); movy_char_free(b); }

  /* scale */
  { movy_char *s = movy_char_new(db, 0, 0, 0); movy_char_set_option(s, MOVY_OPT_SCALE, 2); movy_char_teleport(s, 0, 0, 0);
    walk(s, 0, 1, MOVY_WALK, 1); movy_char_positions(s, pos); CHECK(pos[1] > 1.7f && pos[1] < 2.1f, "scaled hips %.2f", pos[1]); movy_char_free(s); }

  /* cost: characters per frame */
  { const int N = getenv("MOVY_FAST") ? 5 : 100; movy_char *many[100]; for (int i = 0; i < N; i++) many[i] = movy_char_new(db, (float)i, 0, 0);
    movy_input in; memset(&in, 0, sizeof in); in.gait = MOVY_JOG;
    clock_t t1 = clock(); const int frames = 600;
    for (int fr = 0; fr < frames; fr++) for (int i = 0; i < N; i++) { in.move[0] = (float)sin(fr * 0.01 + i); in.move[1] = (float)cos(fr * 0.01 + i); movy_char_update(many[i], &in, 1.0f / 60); }
    const double us = (clock() - t1) * 1e6 / CLOCKS_PER_SEC / frames / N;
    printf("cost: %.1f us per character per frame (100 characters, 10 s steering)\n", us);
    for (int i = 0; i < N; i++) movy_char_free(many[i]); }

  /* styles: a style file adds its frames; a character set to it moves at the style's pace, in its frames */
  { char sp[1024]; snprintf(sp, sizeof sp, "%s", path); char *slash = strrchr(sp, '/'); snprintf(slash ? slash + 1 : sp, sizeof sp - (slash ? (size_t)(slash + 1 - sp) : 0), "styles/Old.gguf");
    CHECK(movy_style_count(db) == 1 && !strcmp(movy_style_name(db, 0), "Neutral"), "base style");
    CHECK(movy_db_add_style(db, "/no/such/style.gguf") == -1, "missing style file accepted");
    CHECK(movy_db_add_style_memory(db, "GGUF\3\0\0\0xxxxxxxxxxxxxxxxxxxxxxxx", 32) == -1, "garbage style accepted");
    const int F0 = movy_frame_count(db), old = movy_db_add_style(db, sp);
    CHECK(old == 1 && movy_style_find(db, "Old") == 1 && movy_frame_count(db) > F0 && strlen(movy_style_description(db, 1)) > 3, "add style: %s", movy_last_error());
    movy_char *o = movy_char_new(db, 0, 0, 0);
    CHECK(movy_char_set_style(o, old) == old && movy_char_get_style(o) == old && movy_char_set_style(o, 99) == 0, "set style");
    movy_char_set_style(o, old); walk(o, 0, 1, MOVY_WALK, 5);
    const float vOld = movy_char_speed(o);
    movy_char_set_style(o, 0); walk(o, 0, 1, MOVY_WALK, 4); const float vBase = movy_char_speed(o);
    printf("styles: Old walks at %.2f m/s, the base at %.2f m/s (%d frames added)\n", vOld, vBase, movy_frame_count(db) - F0);
    CHECK(vOld < 0.5f && vBase > 1.2f, "style paces %.2f %.2f", vOld, vBase);
    movy_char_free(o); }

  movy_char_free(c); movy_db_free(db);
  printf(fails ? "%d FAILED\n" : "all tests passed\n", fails);
  return fails ? 1 : 0;
}
