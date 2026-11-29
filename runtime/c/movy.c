/*
 * Movy C runtime: motion matching over models/Movy-Moves.gguf. See movy.h for the API.
 *
 * A port of runtime/web/motionmatch.js (the database: search features, frame kinds, search) and of the motion-
 * matching path of runtime/web/humannet.js (the controller, crouch and hip layers, foot planting), kept frame for
 * frame equal to it: the same float32 rounding where the JavaScript keeps Float32Arrays, doubles elsewhere (tests/
 * compares the two). The "style" pass (trunk lean, arm swing, spine dynamics) carries over in joint positions what
 * the web rig (humanmesh.js) does to its bones.
 */
#ifndef MOVY_BUILD
#define MOVY_BUILD
#endif
#include "movy.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846
#define DEG (PI / 180.0)
#define MJ MOVY_MAX_JOINTS
#define D 27 /* search features: feet pos 6, feet vel 6, hip vel 3, path pos 6, path dir 6 */
enum { LOCO = 0, JUMP = 1, CROUCH = 2 };
static const int HORIZON[3] = {20, 40, 60};

static char g_err[256];
static void set_err(const char *m) { snprintf(g_err, sizeof g_err, "%s", m); }
const char *movy_last_error(void) { return g_err; }
const char *movy_version(void) { return MOVY_VERSION; }

static double clampd(double x, double a, double b) { return x < a ? a : x > b ? b : x; }
static double lerpd(double a, double b, double t) { return a + (b - a) * t; }
static double wrapA(double a) { return atan2(sin(a), cos(a)); }
static double len3(double x, double y, double z) { return sqrt(x * x + y * y + z * z); }
static char *mstrdup(const char *s) { const size_t n = strlen(s) + 1; char *d = (char *)malloc(n); if (d) memcpy(d, s, n); return d; }

/* ------------------------------------------------------------------------------------------------ JSON (meta) */
typedef struct jv {
  int type; /* 0 null, 1 bool, 2 number, 3 string, 4 array, 5 object */
  double num;
  char *str;
  struct jv *items;
  char **keys;
  int n;
} jv;
typedef struct { const char *p, *end; int bad; } jp;

static void jfree(jv *v) {
  if (!v) return;
  free(v->str);
  for (int i = 0; i < v->n; i++) { jfree(&v->items[i]); if (v->keys) free(v->keys[i]); }
  free(v->items); free(v->keys);
}
static void jws(jp *s) { while (s->p < s->end && (*s->p == ' ' || *s->p == '\n' || *s->p == '\r' || *s->p == '\t')) s->p++; }
static void jput(char **b, int *n, int *cap, unsigned c) {
  if (*n + 4 >= *cap) { *cap = *cap * 2 + 16; *b = (char *)realloc(*b, *cap); }
  if (c < 0x80) (*b)[(*n)++] = (char)c;
  else if (c < 0x800) { (*b)[(*n)++] = (char)(0xC0 | (c >> 6)); (*b)[(*n)++] = (char)(0x80 | (c & 63)); }
  else { (*b)[(*n)++] = (char)(0xE0 | (c >> 12)); (*b)[(*n)++] = (char)(0x80 | ((c >> 6) & 63)); (*b)[(*n)++] = (char)(0x80 | (c & 63)); }
}
static char *jstring(jp *s) {
  if (s->p >= s->end || *s->p != '"') { s->bad = 1; return NULL; }
  s->p++;
  char *b = NULL; int n = 0, cap = 0;
  jput(&b, &n, &cap, 0); n = 0;
  while (s->p < s->end && *s->p != '"') {
    unsigned c = (unsigned char)*s->p++;
    if (c == '\\' && s->p < s->end) {
      char e = *s->p++;
      if (e == 'n') c = '\n'; else if (e == 't') c = '\t'; else if (e == 'r') c = '\r'; else if (e == 'b') c = '\b'; else if (e == 'f') c = '\f';
      else if (e == 'u' && s->end - s->p >= 4) { char h[5] = {s->p[0], s->p[1], s->p[2], s->p[3], 0}; c = (unsigned)strtoul(h, NULL, 16); s->p += 4; }
      else c = (unsigned char)e;
      jput(&b, &n, &cap, c);
    } else { if (n + 2 >= cap) { cap = cap * 2 + 16; b = (char *)realloc(b, cap); } b[n++] = (char)c; }
  }
  if (s->p >= s->end) { s->bad = 1; free(b); return NULL; }
  s->p++;
  b[n] = 0; return b;
}
static void jvalue(jp *s, jv *v, int depth) {
  memset(v, 0, sizeof *v);
  jws(s);
  if (s->p >= s->end || depth > 64) { s->bad = 1; return; }
  char c = *s->p;
  if (c == '{' || c == '[') {
    int obj = c == '{', cap = 0; s->p++; v->type = obj ? 5 : 4;
    jws(s);
    if (s->p < s->end && *s->p == (obj ? '}' : ']')) { s->p++; return; }
    for (;;) {
      if (v->n == cap) { cap = cap * 2 + 8; v->items = (jv *)realloc(v->items, cap * sizeof(jv)); if (obj) v->keys = (char **)realloc(v->keys, cap * sizeof(char *)); }
      if (obj) {
        jws(s); v->keys[v->n] = jstring(s); jws(s);
        if (s->bad || s->p >= s->end || *s->p != ':') { free(v->keys[v->n]); s->bad = 1; return; }
        s->p++;
      }
      jvalue(s, &v->items[v->n], depth + 1); v->n++;
      if (s->bad) return;
      jws(s);
      if (s->p < s->end && *s->p == ',') { s->p++; continue; }
      if (s->p < s->end && *s->p == (obj ? '}' : ']')) { s->p++; return; }
      s->bad = 1; return;
    }
  }
  if (c == '"') { v->type = 3; v->str = jstring(s); return; }
  if (!strncmp(s->p, "true", 4)) { v->type = 1; v->num = 1; s->p += 4; return; }
  if (!strncmp(s->p, "false", 5)) { v->type = 1; s->p += 5; return; }
  if (!strncmp(s->p, "null", 4)) { s->p += 4; return; }
  char *e; v->type = 2; v->num = strtod(s->p, &e);
  if (e == s->p) s->bad = 1; else s->p = e;
}
static const jv *jget(const jv *o, const char *k) {
  if (!o || o->type != 5) return NULL;
  for (int i = 0; i < o->n; i++) if (o->keys[i] && !strcmp(o->keys[i], k)) return &o->items[i];
  return NULL;
}

/* ------------------------------------------------------------------------------------------------ database */
enum { J_HIPS, J_CHEST, J_CHEST2, J_CHEST3, J_CHEST4, J_NECK, J_HEAD, J_HEADEND,
       J_LCOLLAR, J_LSHOULDER, J_LELBOW, J_LWRIST, J_LWRISTEND, J_RCOLLAR, J_RSHOULDER, J_RELBOW, J_RWRIST, J_RWRISTEND,
       J_LHIP, J_LKNEE, J_LANKLE, J_LTOE, J_LTOEEND, J_RHIP, J_RKNEE, J_RANKLE, J_RTOE, J_RTOEEND, J_COUNT };
static const char *JNAMES[J_COUNT] = {"Hips", "Chest", "Chest2", "Chest3", "Chest4", "Neck", "Head", "HeadEnd",
  "LeftCollar", "LeftShoulder", "LeftElbow", "LeftWrist", "LeftWristEnd", "RightCollar", "RightShoulder", "RightElbow", "RightWrist", "RightWristEnd",
  "LeftHip", "LeftKnee", "LeftAnkle", "LeftToe", "LeftToeEnd", "RightHip", "RightKnee", "RightAnkle", "RightToe", "RightToeEnd"};

struct movy_db {
  int P, F, fps, nclips, idleClip, canCrouch;
  char **names; int *parent; double *rest; int *swap; int J[J_COUNT];
  int16_t *pose, *root; int8_t *contact;
  int *clipStart, *clipLen; uint8_t *clipKind; char **clipName;
  int *clipOf, *clipEnd;
  float *feat, mean[D], scale[D];
  uint8_t *ok, *tag, *jumpStart; int *landOf; float *futMax;
  float stand[MJ * 3];
  int child[MJ]; /* the joint each joint's bone points to (-1: an end joint) */
  unsigned char *blob; /* the file */
};

int movy_joint_count(const movy_db *db) { return db ? db->P : 0; }
const char *movy_joint_name(const movy_db *db, int j) { return db && j >= 0 && j < db->P ? db->names[j] : NULL; }
int movy_joint_parent(const movy_db *db, int j) { return db && j >= 0 && j < db->P ? db->parent[j] : -1; }
int movy_joint_find(const movy_db *db, const char *n) { if (db && n) for (int j = 0; j < db->P; j++) if (!strcmp(db->names[j], n)) return j; return -1; }
int movy_clip_count(const movy_db *db) { return db ? db->nclips : 0; }
int movy_frame_count(const movy_db *db) { return db ? db->F : 0; }

/* body-frame pose of frame f (metres; x left, y up, z forward), mirrored left-right if mir */
static float *db_pose(const movy_db *db, int f, int mir, float *out) {
  const int P = db->P; const int16_t *src = db->pose; const long o = (long)f * P * 3;
  for (int j = 0; j < P; j++) {
    const int k = (mir ? db->swap[j] : j) * 3;
    out[j * 3] = (float)((double)((mir ? -1 : 1) * src[o + k]) * 1e-3);
    out[j * 3 + 1] = (float)((double)src[o + k + 1] * 1e-3);
    out[j * 3 + 2] = (float)((double)src[o + k + 2] * 1e-3);
  }
  return out;
}
/* root motion from frame f to f+1 in f's body frame: dx, dz (m), dyaw (rad) */
static void db_root(const movy_db *db, int f, int mir, double *dx, double *dz, double *dy) {
  const int16_t *r = db->root;
  *dx = (mir ? -1 : 1) * r[f * 3] * 1e-3; *dz = r[f * 3 + 1] * 1e-3; *dy = (mir ? -1 : 1) * r[f * 3 + 2] * 1e-4;
}
static void db_contacts(const movy_db *db, int f, int mir, int out[4]) {
  const int8_t *c = db->contact + f * 4;
  if (mir) { out[0] = c[2]; out[1] = c[3]; out[2] = c[0]; out[3] = c[1]; } else { out[0] = c[0]; out[1] = c[1]; out[2] = c[2]; out[3] = c[3]; }
}

static void mirror_feat(const float *src, float *dst) {
  memcpy(dst, src, D * sizeof(float));
  for (int k = 0; k < 3; k++) { dst[0 + k] = src[3 + k]; dst[3 + k] = src[0 + k]; dst[6 + k] = src[9 + k]; dst[9 + k] = src[6 + k]; }
  static const int neg[5] = {0, 3, 6, 9, 12};
  for (int i = 0; i < 5; i++) dst[neg[i]] = -dst[neg[i]];
  for (int h = 0; h < 3; h++) { dst[15 + h * 2] = -dst[15 + h * 2]; dst[21 + h * 2] = -dst[21 + h * 2]; }
}

static int build_features(movy_db *db) {
  const int F = db->F, P = db->P, fps = db->fps;
  float *raw = (float *)calloc((size_t)F * D, sizeof(float)), *rx = (float *)malloc(F * sizeof(float)), *rz = (float *)malloc(F * sizeof(float)), *ry = (float *)malloc(F * sizeof(float));
  db->ok = (uint8_t *)calloc(F, 1); db->feat = (float *)malloc((size_t)F * 2 * D * sizeof(float));
  if (!raw || !rx || !rz || !ry || !db->ok || !db->feat) { free(raw); free(rx); free(rz); free(ry); set_err("out of memory"); return 0; }
  float L[MJ * 3];
  /* root path of every recording, integrated from its per-frame motion */
  for (int c = 0; c < db->nclips; c++) {
    double x = 0, z = 0, y = 0;
    for (int f = db->clipStart[c]; f < db->clipStart[c] + db->clipLen[c]; f++) {
      rx[f] = (float)x; rz[f] = (float)z; ry[f] = (float)y;
      double dx, dz, dy; db_root(db, f, 0, &dx, &dz, &dy); const double co = cos(y), si = sin(y);
      x += co * dx + si * dz; z += -si * dx + co * dz; y += dy;
    }
  }
#define WORLD(f_, j_, o_) do { db_pose(db, (f_), 0, L); const double c_ = cos((double)ry[f_]), s_ = sin((double)ry[f_]); const double x_ = L[(j_) * 3], z_ = L[(j_) * 3 + 2]; \
    (o_)[0] = rx[f_] + c_ * x_ + s_ * z_; (o_)[1] = L[(j_) * 3 + 1]; (o_)[2] = rz[f_] - s_ * x_ + c_ * z_; } while (0)
  const int *J = db->J;
  for (int f = 0; f < F; f++) {
    const int s0 = f == 0 || db->clipOf[f - 1] != db->clipOf[f] ? f : f - 1, s1 = f == F - 1 || db->clipOf[f + 1] != db->clipOf[f] ? f : f + 1;
    db->ok[f] = db->clipEnd[f] - f >= HORIZON[2] ? 1 : 0;
    const double c = cos((double)ry[f]), s = sin((double)ry[f]);
    float *q = raw + (size_t)f * D;
    db_pose(db, f, 0, L);
    const int feet[2] = {J[J_LANKLE], J[J_RANKLE]}, vj[3] = {J[J_LANKLE], J[J_RANKLE], J[J_HIPS]};
    for (int i = 0; i < 2; i++) { *q++ = L[feet[i] * 3]; *q++ = L[feet[i] * 3 + 1]; *q++ = L[feet[i] * 3 + 2]; }
    for (int i = 0; i < 3; i++) {
      double a[3], b[3]; WORLD(s1, vj[i], a); WORLD(s0, vj[i], b);
      const double k = (double)fps / (s1 - s0 > 1 ? s1 - s0 : 1), wx = (a[0] - b[0]) * k, wz = (a[2] - b[2]) * k;
      *q++ = (float)(c * wx - s * wz); *q++ = (float)((a[1] - b[1]) * k); *q++ = (float)(s * wx + c * wz);
    }
    for (int h = 0; h < 3; h++) { const int g = f + HORIZON[h] < db->clipEnd[f] ? f + HORIZON[h] : db->clipEnd[f]; const double wx = (double)rx[g] - rx[f], wz = (double)rz[g] - rz[f]; *q++ = (float)(c * wx - s * wz); *q++ = (float)(s * wx + c * wz); }
    for (int h = 0; h < 3; h++) { const int g = f + HORIZON[h] < db->clipEnd[f] ? f + HORIZON[h] : db->clipEnd[f]; const double d = (double)ry[g] - ry[f]; *q++ = (float)sin(d); *q++ = (float)cos(d); }
  }
#undef WORLD
  /* normalise each group by its own spread (over usable frames), then weight it */
  static const int gsize[5] = {6, 6, 3, 6, 6}; static const double gw[5] = {0.75, 1.0, 1.0, 1.4, 1.5};
  int n = 0; memset(db->mean, 0, sizeof db->mean);
  for (int f = 0; f < F; f++) if (db->ok[f]) { n++; for (int d = 0; d < D; d++) db->mean[d] = (float)((double)db->mean[d] + raw[(size_t)f * D + d]); }
  if (!n) { free(raw); free(rx); free(rz); free(ry); set_err("database has no usable frames"); return 0; }
  for (int d = 0; d < D; d++) db->mean[d] = (float)((double)db->mean[d] / n);
  for (int g = 0, d0 = 0; g < 5; d0 += gsize[g], g++) {
    double v = 0;
    for (int f = 0; f < F; f++) if (db->ok[f]) for (int d = d0; d < d0 + gsize[g]; d++) { const double t = (double)raw[(size_t)f * D + d] - db->mean[d]; v += t * t; }
    double sd = sqrt(v / ((double)n * gsize[g])); if (!(sd > 0)) sd = 1;
    for (int d = d0; d < d0 + gsize[g]; d++) db->scale[d] = (float)(gw[g] / sd);
  }
  float m2[D];
  for (int f = 0; f < F; f++) for (int mir = 0; mir < 2; mir++) {
    const float *src = raw + (size_t)f * D; if (mir) { mirror_feat(src, m2); src = m2; }
    float *o = db->feat + ((size_t)f * 2 + mir) * D;
    for (int d = 0; d < D; d++) o[d] = (float)(((double)src[d] - db->mean[d]) * db->scale[d]);
  }
  free(raw); free(rx); free(rz); free(ry);
  (void)P;
  return 1;
}

static int build_tags(movy_db *db) {
  const int F = db->F; float L[MJ * 3];
  float *hy = (float *)malloc(F * sizeof(float)), *sp = (float *)malloc(F * sizeof(float));
  db->tag = (uint8_t *)calloc(F, 1); db->jumpStart = (uint8_t *)calloc(F, 1); db->landOf = (int *)malloc(F * sizeof(int)); db->futMax = (float *)calloc(F, sizeof(float));
  if (!hy || !sp || !db->tag || !db->jumpStart || !db->landOf || !db->futMax) { free(hy); free(sp); set_err("out of memory"); return 0; }
  for (int f = 0; f < F; f++) { db_pose(db, f, 0, L); hy[f] = L[db->J[J_HIPS] * 3 + 1]; db->landOf[f] = -1; }
  float stand = hy[db->clipStart[db->idleClip >= 0 ? db->idleClip : 0]]; if (stand == 0) stand = 0.99f;
  /* the top speed each frame's recording reaches over the next 1.5 s (smoothed over 1/6 s): a walk must not be
     matched to the first steps of a run */
  for (int f = 0; f < F; f++) { double dx, dz, dy; db_root(db, f, 0, &dx, &dz, &dy); sp[f] = (float)(sqrt(dx * dx + dz * dz) * db->fps); }
  for (int c = 0; c < db->nclips; c++) {
    const int s0 = db->clipStart[c], n = db->clipLen[c];
    float *sm = (float *)malloc(n * sizeof(float)); if (!sm) { free(hy); free(sp); set_err("out of memory"); return 0; }
    for (int i = 0; i < n; i++) { double a = 0; int k = 0; for (int j = i - 5 < 0 ? 0 : i - 5; j <= (i + 5 < n - 1 ? i + 5 : n - 1); j++) { a += sp[s0 + j]; k++; } sm[i] = (float)(a / k); }
    for (int i = 0; i < n; i++) { float mx = 0; for (int j = i; j <= (i + 90 < n - 1 ? i + 90 : n - 1); j++) if (sm[j] > mx) mx = sm[j]; db->futMax[s0 + i] = mx; }
    free(sm);
  }
  for (int c = 0; c < db->nclips; c++) {
    const int s = db->clipStart[c], n = db->clipLen[c];
    if (db->clipKind[c] == CROUCH) { memset(db->tag + s, CROUCH, n); db->canCrouch = 1; }
    else if (db->clipKind[c] == JUMP) {
      memset(db->tag + s, JUMP, n);
      /* the jump: the longest stretch with both feet off the ground that lifts the hips well above standing */
      int bu = -1, bd = -1;
      for (int f = s, a = -1; f <= s + n; f++) {
        int air = 0; if (f < s + n) { int ct[4]; db_contacts(db, f, 0, ct); air = !ct[0] && !ct[1] && !ct[2] && !ct[3]; }
        if (air && a < 0) a = f;
        if (!air && a >= 0) { float top = 0; for (int g = a; g < f; g++) if (hy[g] > top) top = hy[g]; if ((double)top > (double)stand + 0.1 && (bu < 0 || f - a > bd - bu)) { bu = a; bd = f; } a = -1; }
      }
      if (bu < 0) continue;
      for (int f = bu - 28 > s ? bu - 28 : s; f <= bu - 10; f++) if (db->ok[f]) db->jumpStart[f] = 1;
      for (int f = s; f < bd; f++) db->landOf[f] = bd;
    }
  }
  free(hy); free(sp);
  return 1;
}

/* best entry for a query (unnormalised features) */
static double db_search(const movy_db *db, const float *q, int banF, int banMir, int want, double maxFut, int *outF, int *outM) {
  float qn[D]; const float *feat = db->feat;
  const uint8_t *allow = want == JUMP ? db->jumpStart : db->tag; const int wv = want == JUMP ? 1 : want;
  for (int d = 0; d < D; d++) qn[d] = (float)(((double)q[d] - db->mean[d]) * db->scale[d]);
  int best = -1, lo = -1, hi = -1, bm = -1; double bc = INFINITY;
  if (banF >= 0) { const int c = db->clipOf[banF], cs = db->clipStart[c], ce = cs + db->clipLen[c] - 1; lo = banF - 45 > cs ? banF - 45 : cs; hi = banF + 15 < ce ? banF + 15 : ce; bm = banMir; }
  for (int e = 0, n = db->F * 2; e < n; e++) {
    const int f = e >> 1;
    if (!db->ok[f] || allow[f] != wv || db->futMax[f] > maxFut || ((e & 1) == bm && f >= lo && f <= hi)) continue;
    double c = 0; const float *o = feat + (size_t)e * D;
    for (int d = 0; d < D && c < bc; d++) { const double t = (double)o[d] - qn[d]; c += t * t; }
    if (c < bc) { bc = c; best = e; }
  }
  *outF = best >> 1; *outM = best & 1;
  if (best < 0) { *outF = -1; *outM = 0; }
  return bc;
}
static double db_cost(const movy_db *db, const float *q, int f, int mir) {
  const float *o = db->feat + ((size_t)f * 2 + mir) * D; double c = 0;
  for (int d = 0; d < D; d++) { const double t = (double)o[d] - ((double)q[d] - db->mean[d]) * db->scale[d]; c += t * t; }
  return c;
}
static void db_feature(const movy_db *db, int f, int mir, float *out) {
  const float *o = db->feat + ((size_t)f * 2 + mir) * D;
  for (int d = 0; d < D; d++) out[d] = (float)((double)o[d] / db->scale[d] + db->mean[d]);
}

static void db_free_parts(movy_db *db) {
  if (!db) return;
  if (db->names) for (int j = 0; j < db->P; j++) free(db->names[j]);
  if (db->clipName) for (int c = 0; c < db->nclips; c++) free(db->clipName[c]);
  free(db->names); free(db->parent); free(db->rest); free(db->swap);
  free(db->clipStart); free(db->clipLen); free(db->clipKind); free(db->clipName); free(db->clipOf); free(db->clipEnd);
  free(db->feat); free(db->ok); free(db->tag); free(db->jumpStart); free(db->landOf); free(db->futMax); free(db->blob);
  free(db);
}
void movy_db_free(movy_db *db) { db_free_parts(db); }

typedef struct { const unsigned char *p, *end; int bad; } rd;
static uint64_t ru(rd *r, int n) { uint64_t v = 0; if (r->end - r->p < n) { r->bad = 1; return 0; } for (int i = 0; i < n; i++) v |= (uint64_t)r->p[i] << (8 * i); r->p += n; return v; }
static int rskip(rd *r, int t, int depth) {
  static const int SZ[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
  if (depth > 4 || t < 0 || t > 12) { r->bad = 1; return 0; }
  if (t == 8) { uint64_t n = ru(r, 8); if ((uint64_t)(r->end - r->p) < n) { r->bad = 1; return 0; } r->p += n; return 1; }
  if (t == 9) { int et = (int)ru(r, 4); uint64_t n = ru(r, 8); for (uint64_t i = 0; i < n && !r->bad; i++) rskip(r, et, depth + 1); return !r->bad; }
  if (r->end - r->p < SZ[t]) { r->bad = 1; return 0; }
  r->p += SZ[t]; return 1;
}

movy_db *movy_db_load_memory(const void *data, size_t size) {
  if (!data || size < 24 || memcmp(data, "GGUF", 4)) { set_err("not a GGUF file"); return NULL; }
  movy_db *db = (movy_db *)calloc(1, sizeof *db);
  if (!db) { set_err("out of memory"); return NULL; }
  db->blob = (unsigned char *)malloc(size + 1); if (!db->blob) { free(db); set_err("out of memory"); return NULL; }
  memcpy(db->blob, data, size);
  rd r = {db->blob + 4, db->blob + size, 0};
  const uint32_t version = (uint32_t)ru(&r, 4); if (version < 2) { set_err("GGUF version unsupported"); db_free_parts(db); return NULL; }
  const uint64_t nT = ru(&r, 8), nKV = ru(&r, 8); uint64_t align = 32;
  const char *meta = NULL; uint64_t metaLen = 0;
  for (uint64_t i = 0; i < nKV && !r.bad; i++) {
    const uint64_t kl = ru(&r, 8); if ((uint64_t)(r.end - r.p) < kl) { r.bad = 1; break; }
    const char *key = (const char *)r.p; r.p += kl;
    const int t = (int)ru(&r, 4);
    if (t == 8 && kl == strlen("movy-moves.meta_json") && !memcmp(key, "movy-moves.meta_json", kl)) { metaLen = ru(&r, 8); if ((uint64_t)(r.end - r.p) < metaLen) { r.bad = 1; break; } meta = (const char *)r.p; r.p += metaLen; }
    else if (t == 4 && kl == strlen("general.alignment") && !memcmp(key, "general.alignment", kl)) align = ru(&r, 4);
    else rskip(&r, t, 0);
  }
  if (r.bad || !meta) { set_err(meta ? "corrupt GGUF header" : "not a Movy motion database (no movy-moves.meta_json)"); db_free_parts(db); return NULL; }
  uint64_t off[3] = {0}, dims[3][2] = {{0}}; int found[3] = {0}, types[3] = {0};
  static const char *TN[3] = {"pose", "root", "contact"};
  for (uint64_t i = 0; i < nT && !r.bad; i++) {
    const uint64_t nl = ru(&r, 8); if ((uint64_t)(r.end - r.p) < nl) { r.bad = 1; break; }
    const char *nm = (const char *)r.p; r.p += nl;
    const uint32_t nd = (uint32_t)ru(&r, 4); uint64_t dd[4] = {1, 1, 1, 1};
    for (uint32_t k = 0; k < nd; k++) { uint64_t v = ru(&r, 8); if (k < 4) dd[k] = v; }
    const int ty = (int)ru(&r, 4); const uint64_t o = ru(&r, 8);
    for (int k = 0; k < 3; k++) if (nl == strlen(TN[k]) && !memcmp(nm, TN[k], nl)) { found[k] = 1; off[k] = o; dims[k][0] = dd[0]; dims[k][1] = dd[1]; types[k] = ty; }
  }
  if (r.bad || !found[0] || !found[1] || !found[2]) { set_err("motion database tensors missing"); db_free_parts(db); return NULL; }
  if (align == 0) align = 32;
  const uint64_t dataStart = ((uint64_t)(r.p - db->blob) + align - 1) / align * align;
  /* meta */
  jv m; jp js = {meta, meta + metaLen, 0}; jvalue(&js, &m, 0);
  if (js.bad || m.type != 5) { jfree(&m); set_err("bad metadata JSON"); db_free_parts(db); return NULL; }
  const jv *pts = jget(&m, "points"), *par = jget(&m, "parents"), *rest = jget(&m, "rest_lengths"), *clips = jget(&m, "clips"), *fps = jget(&m, "fps");
  if (!pts || pts->type != 4 || !par || par->n != pts->n || !rest || rest->n != pts->n || !clips || clips->type != 4 || pts->n > MJ || pts->n < 2) {
    jfree(&m); set_err("metadata incomplete"); db_free_parts(db); return NULL;
  }
  db->P = pts->n; db->fps = fps && fps->type == 2 ? (int)fps->num : 60;
  db->names = (char **)calloc(db->P, sizeof(char *)); db->parent = (int *)malloc(db->P * sizeof(int)); db->rest = (double *)malloc(db->P * sizeof(double)); db->swap = (int *)malloc(db->P * sizeof(int));
  for (int j = 0; j < db->P; j++) { db->names[j] = mstrdup(pts->items[j].str ? pts->items[j].str : "?"); db->parent[j] = (int)par->items[j].num; db->rest[j] = rest->items[j].num; }
  db->nclips = clips->n;
  db->clipStart = (int *)malloc(db->nclips * sizeof(int)); db->clipLen = (int *)malloc(db->nclips * sizeof(int)); db->clipKind = (uint8_t *)calloc(db->nclips, 1); db->clipName = (char **)calloc(db->nclips, sizeof(char *));
  db->idleClip = -1;
  for (int c = 0; c < db->nclips; c++) {
    const jv *e = &clips->items[c];
    if (e->type != 4 || e->n < 3) { jfree(&m); set_err("bad clip table"); db_free_parts(db); return NULL; }
    db->clipStart[c] = (int)e->items[0].num; db->clipLen[c] = (int)e->items[1].num; db->clipName[c] = mstrdup(e->items[2].str ? e->items[2].str : "");
    if (e->n > 3 && e->items[3].str) db->clipKind[c] = !strcmp(e->items[3].str, "jump") ? JUMP : !strcmp(e->items[3].str, "crouch") ? CROUCH : LOCO;
    if (db->idleClip < 0 && !strncmp(db->clipName[c], "Neutral_ID.", 11)) db->idleClip = c;
  }
  jfree(&m);
  /* tensors: pose int16 (P*3 x F), root int16 (3 x F), contact int8 (4 x F) */
  db->F = (int)dims[0][1];
  if (types[0] != 25 || types[1] != 25 || types[2] != 24 || dims[0][0] != (uint64_t)db->P * 3 || dims[1][0] != 3 || dims[2][0] != 4 || dims[1][1] != (uint64_t)db->F || dims[2][1] != (uint64_t)db->F ||
      dataStart + off[0] + (uint64_t)db->F * db->P * 6 > size || dataStart + off[1] + (uint64_t)db->F * 6 > size || dataStart + off[2] + (uint64_t)db->F * 4 > size || ((dataStart + off[0]) & 1) || ((dataStart + off[1]) & 1)) {
    set_err("motion database tensors malformed"); db_free_parts(db); return NULL;
  }
  db->pose = (int16_t *)(db->blob + dataStart + off[0]); db->root = (int16_t *)(db->blob + dataStart + off[1]); db->contact = (int8_t *)(db->blob + dataStart + off[2]);
  for (int c = 0; c < db->nclips; c++) if (db->clipStart[c] < 0 || db->clipLen[c] < 1 || db->clipStart[c] + db->clipLen[c] > db->F) { set_err("clip table out of range"); db_free_parts(db); return NULL; }
  /* joints by name */
  for (int k = 0; k < J_COUNT; k++) { db->J[k] = movy_joint_find(db, JNAMES[k]); if (db->J[k] < 0) { char b[96]; snprintf(b, sizeof b, "joint %s missing", JNAMES[k]); set_err(b); db_free_parts(db); return NULL; } }
  for (int j = 0; j < db->P; j++) {
    char b[128]; const char *n = db->names[j];
    if (!strncmp(n, "Left", 4)) snprintf(b, sizeof b, "Right%s", n + 4); else if (!strncmp(n, "Right", 5)) snprintf(b, sizeof b, "Left%s", n + 5); else snprintf(b, sizeof b, "%s", n);
    db->swap[j] = movy_joint_find(db, b); if (db->swap[j] < 0) db->swap[j] = j;
    db->child[j] = -1;
  }
  for (int j = db->P - 1; j >= 1; j--) if (db->parent[j] >= 0) db->child[db->parent[j]] = j; /* the first child in order */
  db->child[db->J[J_CHEST4]] = db->J[J_NECK]; db->child[db->J[J_HIPS]] = db->J[J_CHEST];
  db->clipOf = (int *)malloc(db->F * sizeof(int)); db->clipEnd = (int *)malloc(db->F * sizeof(int));
  for (int c = 0; c < db->nclips; c++) for (int f = db->clipStart[c]; f < db->clipStart[c] + db->clipLen[c]; f++) { db->clipOf[f] = c; db->clipEnd[f] = db->clipStart[c] + db->clipLen[c] - 1; }
  if (!build_features(db) || !build_tags(db)) { db_free_parts(db); return NULL; }
  const int c0 = db->idleClip >= 0 ? db->idleClip : 0;
  db_pose(db, db->clipStart[c0] + (db->clipLen[c0] > 30 ? 30 : 0), 0, db->stand);
  return db;
}

movy_db *movy_db_load(const char *path) {
  FILE *fp = path ? fopen(path, "rb") : NULL;
  if (!fp) { char b[256]; snprintf(b, sizeof b, "cannot open %s", path ? path : "(null)"); set_err(b); return NULL; }
  fseek(fp, 0, SEEK_END); const long n = ftell(fp); fseek(fp, 0, SEEK_SET);
  if (n <= 0) { fclose(fp); set_err("empty file"); return NULL; }
  void *buf = malloc((size_t)n);
  if (!buf || fread(buf, 1, (size_t)n, fp) != (size_t)n) { fclose(fp); free(buf); set_err("read failed"); return NULL; }
  fclose(fp);
  movy_db *db = movy_db_load_memory(buf, (size_t)n); free(buf);
  return db;
}

/* ------------------------------------------------------------------------------------------------ axes */
/* positions: Movy (x left, y up, z forward) -> the chosen axes */
static void axes_pos(int axes, const double *v, float *o) {
  if (axes == MOVY_AXES_UNITY) { o[0] = (float)-v[0]; o[1] = (float)v[1]; o[2] = (float)v[2]; }
  else if (axes == MOVY_AXES_UNREAL) { o[0] = (float)(v[2] * 100); o[1] = (float)(-v[0] * 100); o[2] = (float)(v[1] * 100); }
  else { o[0] = (float)v[0]; o[1] = (float)v[1]; o[2] = (float)v[2]; }
}
/* rotations: both axis maps are reflections, so q' = (-M v, w) (M R M^T = M2 R M2^T with M2 = -M a rotation) */
static void axes_rot(int axes, const double *q, float *o) {
  if (axes == MOVY_AXES_UNITY) { o[0] = (float)q[0]; o[1] = (float)-q[1]; o[2] = (float)-q[2]; o[3] = (float)q[3]; }
  else if (axes == MOVY_AXES_UNREAL) { o[0] = (float)-q[2]; o[1] = (float)q[0]; o[2] = (float)-q[1]; o[3] = (float)q[3]; }
  else { o[0] = (float)q[0]; o[1] = (float)q[1]; o[2] = (float)q[2]; o[3] = (float)q[3]; }
}
/* a ground vector in the chosen axes -> Movy (x, z) */
static void axes_ground_in(int axes, double a, double b, double *x, double *z) {
  if (axes == MOVY_AXES_UNITY) { *x = -a; *z = b; }
  else if (axes == MOVY_AXES_UNREAL) { *x = -b; *z = a; }
  else { *x = a; *z = b; }
}
static double axes_scale(int axes) { return axes == MOVY_AXES_UNREAL ? 100.0 : 1.0; }

void movy_stand_pose(const movy_db *db, int axes, float *out) {
  if (!db || !out) return;
  for (int j = 0; j < db->P; j++) { const double v[3] = {db->stand[j * 3], db->stand[j * 3 + 1], db->stand[j * 3 + 2]}; axes_pos(axes, v, out + j * 3); }
}

/* ------------------------------------------------------------------------------------------------ character */
typedef struct { int on; double a[2], t[2], off[2], gx, gz; } footlock;

struct movy_char {
  const movy_db *db;
  /* options */
  int axes, style, footLock; double scale, speeds[5], armSwing, hipYawKeep, hipRollKeep, crouchDrop, crouchLean;
  /* controller */
  movy_input cmd; int act, gait;
  double pos[2], yaw, faceYaw, rootVel[2], speed, speedAvg, clock, acc, prevPos[2], prevYaw, rXZ[2], ryaw, runDir, aimYaw; int hasRunDir;
  /* motion matching */
  int f, mir, lock; double t, hl, rv[2], lastV[2], lastYaw, lastSwitch;
  double sx, sz, svx, svz, sax, saz, syaw;
  float q[D], off[MJ * 3], offV[MJ * 3], out[MJ * 3], outV[MJ * 3], tmp[MJ * 3], tmp2[MJ * 3], pose[MJ * 3];
  float world[MJ * 3], prevWorld[MJ * 3], prev2World[MJ * 3], Wi[MJ * 3];
  int contacts[4]; double cS[4], heelS[2]; footlock locks[2];
  double crouchW, hipYaw, hipRoll; int hasHip;
  uint32_t seed;
  /* style (drawn) */
  double grip, spP, spPV, spR, spRV, spAX, spAZ, spV[2], aimYawS, armS[2], armM[2]; int hasSpV, hasArm[2];
  double drawn[MJ * 3], rot[MJ * 4], standF[MJ][9];
  int haveDrawn;
};

static void ch_toWorld(movy_char *c) {
  const int P = c->db->P; const double co = cos(c->yaw), s = sin(c->yaw), wx = c->pos[0], wz = c->pos[1];
  for (int j = 0; j < P; j++) { const double x = c->pose[j * 3], z = c->pose[j * 3 + 2]; c->world[j * 3] = (float)(wx + co * x + s * z); c->world[j * 3 + 1] = c->pose[j * 3 + 1]; c->world[j * 3 + 2] = (float)(wz - s * x + co * z); }
}

/* Foot planting (recorded motion): while the heel or ball of a foot is down it eases toward the recording's foot over
   ~0.4 s instead of following blends and steering; heel up, the ankle rolls about the planted ball; the leg is re-solved
   with two-bone IK, the knee bending toward the recorded knee (plus a little forward; out over the toes crouched) */
static void ch_plantFeet(movy_char *c, float *w, double dt) {
  const movy_db *db = c->db; const int *J = db->J;
  { const double kh = 1 - exp(-dt / 0.06); for (int k = 0; k < 2; k++) c->heelS[k] += (c->contacts[k * 2] - c->heelS[k]) * kh; }
  for (int side = 0; side < 2; side++) {
    const int h = J[side ? J_RHIP : J_LHIP], k = J[side ? J_RKNEE : J_LKNEE], a = J[side ? J_RANKLE : J_LANKLE], t = J[side ? J_RTOE : J_LTOE], e = J[side ? J_RTOEEND : J_LTOEEND];
    footlock *L = &c->locks[side];
    const int heel = c->contacts[side * 2], ball = c->contacts[side * 2 + 1], on = heel > ball ? heel : ball;
    const double Ax = w[a * 3], Ay = w[a * 3 + 1], Az = w[a * 3 + 2], Tx = w[t * 3], Tz = w[t * 3 + 2];
    if (!L->on && on > 0.5) { L->on = 1; L->a[0] = Ax; L->a[1] = Az; L->t[0] = Tx; L->t[1] = Tz; }
    else if (L->on && on < 0.3) { L->on = 0; L->off[0] = L->gx - Ax; L->off[1] = L->gz - Az; }
    double gx, gz;
    if (L->on) {
      if (ball < 0.5) { L->t[0] = L->a[0] + (Tx - Ax); L->t[1] = L->a[1] + (Tz - Az); }
      const double kk = 1 - exp(-dt / 0.4);
      L->a[0] += (Ax - L->a[0]) * kk; L->a[1] += (Az - L->a[1]) * kk; L->t[0] += (Tx - L->t[0]) * kk; L->t[1] += (Tz - L->t[1]) * kk;
      const double hw = clampd((c->heelS[side] - 0.3) / 0.4, 0, 1), px = L->t[0] + (Ax - Tx), pz = L->t[1] + (Az - Tz);
      gx = lerpd(px, L->a[0], hw); gz = lerpd(pz, L->a[1], hw); L->a[0] = gx; L->a[1] = gz;
    } else { const double fade = exp(-dt / 0.08); L->off[0] *= fade; L->off[1] *= fade; gx = Ax + L->off[0]; gz = Az + L->off[1]; }
    L->gx = gx; L->gz = gz;
    if (!c->footLock) continue;
    const double Hx = w[h * 3], Hy = w[h * 3 + 1], Hz = w[h * 3 + 2], Kx = w[k * 3], Ky = w[k * 3 + 1], Kz = w[k * 3 + 2];
    const double l1 = db->rest[k], l2 = db->rest[a], reach = l1 + l2;
    const double netDist = len3(Ax - Hx, Ay - Hy, Az - Hz), hard = fmin(reach * 0.995, fmax(netDist, reach * 0.97)), soft = reach - hard;
    double nx = gx - Hx, ny = Ay - Hy, nz = gz - Hz; double dist = len3(nx, ny, nz); if (!(dist > 0)) dist = 1e-6;
    const double dd = dist > hard ? hard + soft * (1 - exp(-(dist - hard) / soft)) : dist; nx /= dist; ny /= dist; nz /= dist;
    const double Ex = Hx + nx * dd, Ey = Hy + ny * dd, Ez = Hz + nz * dd, sx = Ex - Ax, sy = Ey - Ay, sz = Ez - Az;
    const int fj[3] = {a, t, e};
    for (int i = 0; i < 3; i++) { const int j = fj[i]; w[j * 3] = (float)(w[j * 3] + sx); w[j * 3 + 1] = (float)(w[j * 3 + 1] + sy); w[j * 3 + 2] = (float)(w[j * 3 + 2] + sz); }
    const double cl = clampd(dd, fabs(l1 - l2) + 1e-4, l1 + l2 - 1e-4), aa = (l1 * l1 - l2 * l2 + cl * cl) / (2 * cl), hh = sqrt(fmax(0, l1 * l1 - aa * aa));
    const double fb = 0.15 * l1, ko = c->crouchW * 0.2 * l1 * (side ? -1 : 1);
    const double px = Kx - Hx + sin(c->yaw) * fb + cos(c->yaw) * ko, py = Ky - Hy, pz = Kz - Hz + cos(c->yaw) * fb - sin(c->yaw) * ko;
    const double pd = px * nx + py * ny + pz * nz, qx = px - nx * pd, qy = py - ny * pd, qz = pz - nz * pd; double qn = len3(qx, qy, qz); if (!(qn > 0)) qn = 1;
    w[k * 3] = (float)(Hx + nx * aa + qx / qn * hh); w[k * 3 + 1] = (float)(Hy + ny * aa + qy / qn * hh); w[k * 3 + 2] = (float)(Hz + nz * aa + qz / qn * hh);
  }
  const int toes[4] = {J[J_LTOEEND], J[J_RTOEEND], J[J_LTOE], J[J_RTOE]};
  for (int i = 0; i < 4; i++) if (w[toes[i] * 3 + 1] < 0.004) w[toes[i] * 3 + 1] = 0.004f;
}

/* A game's crouch is deeper than the recorded bent-knee walk: the hips sink crouchDrop and the torso tips crouchLean
   about them, eased over ~0.2 s; the arms hang (forward and out a little, nearly straight); the feet stay */
static void ch_crouchDeep(movy_char *c, float *out, int on, double dt) {
  c->crouchW += ((on ? 1 : 0) - c->crouchW) * (1 - exp(-dt / 0.2));
  const double w = c->crouchW; if (w < 1e-3) return;
  const movy_db *db = c->db; const int *J = db->J, P = db->P;
  const double drop = c->crouchDrop * w, th = c->crouchLean * w * DEG;
  const int h = J[J_HIPS] * 3; const double hy = out[h + 1] - drop, hz = out[h + 2], co = cos(th), sn = sin(th);
  for (int j = 0; j < P; j++) {
    if (j == J[J_LKNEE] || j == J[J_LANKLE] || j == J[J_LTOE] || j == J[J_LTOEEND] || j == J[J_RKNEE] || j == J[J_RANKLE] || j == J[J_RTOE] || j == J[J_RTOEEND]) continue;
    out[j * 3 + 1] = (float)(out[j * 3 + 1] - drop);
    if (j == J[J_HIPS] || j == J[J_LHIP] || j == J[J_RHIP]) continue;
    const double y = out[j * 3 + 1] - hy, z = out[j * 3 + 2] - hz;
    out[j * 3 + 1] = (float)(hy + y * co - z * sn); out[j * 3 + 2] = (float)(hz + z * co + y * sn);
  }
  for (int sd = 0; sd < 2; sd++) {
    const int sh = J[sd ? J_RSHOULDER : J_LSHOULDER] * 3; const double sy = out[sh + 1], sz = out[sh + 2], sx = out[sh];
    const double fa = 18 * w * DEG, oa = 12 * w * DEG * (sd ? -1 : 1), c2 = cos(fa), s2 = sin(fa), c3 = cos(oa), s3 = sin(oa);
    const int ch[3] = {J[sd ? J_RELBOW : J_LELBOW], J[sd ? J_RWRIST : J_LWRIST], J[sd ? J_RWRISTEND : J_LWRISTEND]};
    for (int i = 0; i < 3; i++) {
      const int j = ch[i] * 3; double y = out[j + 1] - sy, z = out[j + 2] - sz, x = out[j] - sx, y2, z2, x2;
      y2 = y * co + z * sn; z2 = z * co - y * sn; y = y2; z = z2;
      y2 = y * c2 - z * s2; z2 = z * c2 + y * s2; y = y2; z = z2;
      x2 = x * c3 - y * s3; y2 = y * c3 + x * s3; x = x2; y = y2;
      out[j] = (float)(sx + x); out[j + 1] = (float)(sy + y); out[j + 2] = (float)(sz + z);
    }
    const int e = ch[0] * 3; const double ue[3] = {out[e] - out[sh], out[e + 1] - out[sh + 1], out[e + 2] - out[sh + 2]}; double ul = len3(ue[0], ue[1], ue[2]); if (!(ul > 0)) ul = 1;
    for (int i = 1; i < 3; i++) {
      const int j = ch[i] * 3; const double v[3] = {out[j] - out[e], out[j + 1] - out[e + 1], out[j + 2] - out[e + 2]}; double vl = len3(v[0], v[1], v[2]); if (!(vl > 0)) vl = 1;
      const double k = 0.8 * w; double d[3]; for (int q = 0; q < 3; q++) d[q] = v[q] / vl * (1 - k) + ue[q] / ul * k;
      double dl = len3(d[0], d[1], d[2]); if (!(dl > 0)) dl = 1;
      for (int q = 0; q < 3; q++) out[j + q] = (float)(out[e + q] + d[q] / dl * vl);
    }
  }
}

/* A man's walk: the hip joints turn back about their midpoint by a share of their swivel and drop about the slow mean
   (at most a few degrees, so a pelvis leading a quick turn is left alone); the legs follow through the foot solver */
static void ch_gaitTone(movy_char *c, float *out, double dt) {
  const int *J = c->db->J, lh = J[J_LHIP] * 3, rh = J[J_RHIP] * 3;
  const double mx = ((double)out[lh] + out[rh]) / 2, my = ((double)out[lh + 1] + out[rh + 1]) / 2, mz = ((double)out[lh + 2] + out[rh + 2]) / 2;
  const double vx = out[lh] - mx, vy = out[lh + 1] - my, vz = out[lh + 2] - mz, len = len3(vx, vy, vz);
  const double yaw = atan2(vz, vx), roll = atan2(vy, sqrt(vx * vx + vz * vz));
  if (!c->hasHip) { c->hasHip = 1; c->hipYaw = yaw; c->hipRoll = roll; }
  const double k = 1 - exp(-dt / 0.6); c->hipYaw += (yaw - c->hipYaw) * k; c->hipRoll += (roll - c->hipRoll) * k;
#define LIM(x, m) ((m) * tanh((x) / (m)))
  const double ny = yaw - LIM((1 - c->hipYawKeep) * (yaw - c->hipYaw), 4 * DEG), nr = roll - LIM((1 - c->hipRollKeep) * (roll - c->hipRoll), 5 * DEG);
#undef LIM
  const double ux = cos(nr) * cos(ny) * len, uz = cos(nr) * sin(ny) * len, uy = sin(nr) * len;
  out[lh] = (float)(mx + ux); out[lh + 1] = (float)(my + uy); out[lh + 2] = (float)(mz + uz); out[rh] = (float)(mx - ux); out[rh + 1] = (float)(my - uy); out[rh + 2] = (float)(mz - uz);
}

typedef struct { double v[2], yaw; int moving; } desired_t;

static desired_t ch_desired(movy_char *c) {
  desired_t r; const movy_input *in = &c->cmd; const int g = c->gait;
  double mvx, mvz, fx, fz; axes_ground_in(c->axes, in->move[0], in->move[1], &mvx, &mvz); axes_ground_in(c->axes, in->face[0], in->face[1], &fx, &fz);
  double mag = sqrt(mvx * mvx + mvz * mvz); if (mag > 1) mag = 1;
  const int hasFace = sqrt(fx * fx + fz * fz) > 1e-3; const double face = hasFace ? atan2(fx, fz) : 0;
  if (mag < 0.05) { r.v[0] = r.v[1] = 0; r.yaw = hasFace ? face : c->faceYaw; r.moving = 0; c->aimYaw = 0; return r; }
  const double gs = c->speeds[g >= 0 && g <= 4 ? g : 0]; const int fast = g == MOVY_JOG || g == MOVY_RUN || g == MOVY_SPRINT;
  double sp = g == MOVY_WALK || g == MOVY_CROUCH ? fmax(c->speeds[MOVY_CROUCH], gs * fmax(0.7, mag)) : gs * (mag > 0.6 ? 1 : 0.6);
  double dir = atan2(mvx, mvz);
  if (hasFace) {
    const double off = fabs(wrapA(dir - face)), k = clampd((off - 0.5) / 0.7, 0, 1), back = clampd((off - 2.0) / 0.6, 0, 1);
    const double cap = lerpd(fast ? 1.6 : 1.0, fast ? 1.25 : 0.85, back); sp = lerpd(sp, fmin(sp, cap), k);
  }
  if (fast && !hasFace) {
    const double cur = c->hasRunDir ? c->runDir : c->yaw, d = wrapA(dir - cur), mx = 3.0 / 60;
    dir = cur + clampd(d, -mx, mx); c->runDir = dir; c->hasRunDir = 1;
  } else c->hasRunDir = 0;
  double yaw = hasFace ? face : dir; c->aimYaw = 0;
  if (hasFace) { const double off = wrapA(dir - face), w = clampd((1.25 - fabs(off)) / 0.35, 0, 1) * clampd(fabs(off) / 0.15, 0, 1); yaw = face + off * 0.7 * w; c->aimYaw = -off * 0.7 * w; }
  r.v[0] = sin(dir) * sp; r.v[1] = cos(dir) * sp; r.yaw = yaw; r.moving = 1;
  return r;
}

static double ch_rnd(movy_char *c) { c->seed = c->seed * 1664525u + 1013904223u; return c->seed / 4294967296.0; }

static void springV(double *vx, double *vz, double *ax, double *az, const double tv[2], double hl, double h) {
  const double om = 2 / hl, e = exp(-om * h), jx = *vx - tv[0], jz = *vz - tv[1], j1x = *ax + jx * om, j1z = *az + jz * om;
  *vx = e * (jx + j1x * h) + tv[0]; *vz = e * (jz + j1z * h) + tv[1]; *ax = e * (*ax - j1x * om * h); *az = e * (*az - j1z * om * h);
}
static void decay(double *x, double *v, double halfLife, double dt) {
  const double y = (4 * 0.69314718) / (halfLife + 1e-5) / 2, j1 = *v + *x * y, e = exp(-y * dt);
  const double nx = e * (*x + j1 * dt), nv = e * (*v - j1 * y * dt); *x = nx; *v = nv;
}

/* searchVaried: the best entry of each recording of the wanted kind, then one at random among those near the best */
static void ch_searchVaried(movy_char *c, int want, int *bf, int *bm) {
  const movy_db *db = c->db; const int NK = db->nclips * 2;
  double *best = (double *)malloc(NK * sizeof(double)); int *bfr = (int *)malloc(NK * sizeof(int)), *order = (int *)malloc(NK * sizeof(int)), no = 0;
  float qn[D]; *bf = -1; *bm = 0;
  if (!best || !bfr || !order) { free(best); free(bfr); free(order); return; }
  for (int k = 0; k < NK; k++) best[k] = -1;
  for (int d = 0; d < D; d++) qn[d] = (float)(((double)c->q[d] - db->mean[d]) * db->scale[d]);
  const uint8_t *allow = want == JUMP ? db->jumpStart : db->tag; const int wv = want == JUMP ? 1 : want;
  for (int e = 0, n = db->F * 2; e < n; e++) {
    const int f = e >> 1; if (!db->ok[f] || allow[f] != wv) continue;
    double cc = 0; const float *o = db->feat + (size_t)e * D; for (int d = 0; d < D; d++) { const double t = (double)o[d] - qn[d]; cc += t * t; }
    const int k = db->clipOf[f] * 2 + (e & 1);
    if (best[k] < 0) { order[no++] = k; best[k] = cc; bfr[k] = f; } else if (cc < best[k]) { best[k] = cc; bfr[k] = f; }
  }
  if (no) {
    for (int i = 1; i < no; i++) { const int x = order[i]; int j = i - 1; while (j >= 0 && best[order[j]] > best[x]) { order[j + 1] = order[j]; j--; } order[j + 1] = x; } /* stable */
    int ng = 0; const double lim = best[order[0]] * 1.35 + 0.05; while (ng < no && best[order[ng]] <= lim) ng++;
    const int pick = order[(int)floor(ch_rnd(c) * ng) % ng];
    *bf = bfr[pick]; *bm = pick & 1;
  }
  free(best); free(bfr); free(order);
}

static void ch_mmStep(movy_char *c, double dt) {
  const movy_db *db = c->db; const int P = db->P;
  c->clock += dt;
  c->speedAvg += (c->speed - c->speedAvg) * (1 - exp(-dt / 0.35));
  c->gait = c->cmd.gait >= 0 && c->cmd.gait <= 4 ? c->cmd.gait : MOVY_WALK;
  const desired_t des = ch_desired(c); c->faceYaw = des.yaw;
  const double hl = des.moving ? 0.22 : 0.3, yawK = 1 - exp(-dt * 6), yawK60 = 1 - exp(-(1.0 / 60) * 6);
  const int want = c->gait == MOVY_CROUCH && db->canCrouch ? CROUCH : LOCO, jump = c->act && c->lock < 0; c->act = 0;
  if (c->lock < 0) {
    springV(&c->svx, &c->svz, &c->sax, &c->saz, des.v, hl, dt); c->sx += c->svx * dt; c->sz += c->svz * dt; c->syaw += wrapA(des.yaw - c->syaw) * yawK;
    const double dx = c->sx - c->pos[0], dz = c->sz - c->pos[1], d = sqrt(dx * dx + dz * dz), mx = 0.25;
    if (d > mx) { c->sx = c->pos[0] + dx / d * mx; c->sz = c->pos[1] + dz / d * mx; }
  }
  c->t += dt;
  const int sharp = sqrt((des.v[0] - c->lastV[0]) * (des.v[0] - c->lastV[0]) + (des.v[1] - c->lastV[1]) * (des.v[1] - c->lastV[1])) > 0.4 || fabs(wrapA(des.yaw - c->lastYaw)) > 0.35;
  if (jump || (c->lock < 0 && (c->t >= 0.1 || c->f >= db->clipEnd[c->f] - 1 || sharp))) {
    c->t = 0; c->lastV[0] = des.v[0]; c->lastV[1] = des.v[1]; c->lastYaw = des.yaw;
    db_feature(db, c->f < db->F - 1 ? c->f : db->F - 1, c->mir, c->q);
    /* the wanted path, from the simulation's predicted future, in the character's frame */
    const double co = cos(c->yaw), s = sin(c->yaw);
    double x = c->sx, z = c->sz, vx = c->svx, vz = c->svz, ax = c->sax, az = c->saz, yw = c->syaw; int h = 0;
    for (int k = 0; k < 3; k++) {
      for (; h < HORIZON[k]; h++) { springV(&vx, &vz, &ax, &az, des.v, hl, 1.0 / 60); x += vx / 60; z += vz / 60; yw += wrapA(des.yaw - yw) * yawK60; }
      const double px = x - c->pos[0], pz = z - c->pos[1], d = yw - c->yaw;
      c->q[15 + k * 2] = (float)(co * px - s * pz); c->q[16 + k * 2] = (float)(s * px + co * pz); c->q[21 + k * 2] = (float)sin(d); c->q[22 + k * 2] = (float)cos(d);
    }
    const double maxFut = c->gait == MOVY_WALK ? 2.0 : c->gait == MOVY_CROUCH ? 1.7 : c->gait == MOVY_JOG ? 3.6 : INFINITY;
    int bf, bm; double bc;
    if (jump) { ch_searchVaried(c, JUMP, &bf, &bm); bc = 0; } else bc = db_search(db, c->q, c->f, c->mir, want, maxFut, &bf, &bm);
    const int kind = db->tag[c->f], fits = (kind == want || (kind == JUMP && want == LOCO)) && db->futMax[c->f] <= maxFut;
    const double cur = db->ok[c->f] && fits && !jump ? db_cost(db, c->q, c->f, c->mir) : INFINITY;
    if (bf >= 0 && (jump || cur == INFINITY || (bc < cur * 0.85 - 0.05 && c->clock - c->lastSwitch >= 0.2))) {
      c->lastSwitch = c->clock;
      /* inertialization: carry the old pose's offset and velocity from the new one; both decay over ~0.1 s */
      db_pose(db, bf, bm, c->tmp); db_pose(db, bf + 1 < db->clipEnd[bf] ? bf + 1 : db->clipEnd[bf], bm, c->tmp2);
      for (int i = 0; i < P * 3; i++) { c->off[i] = c->out[i] - c->tmp[i]; c->offV[i] = (float)((double)c->outV[i] - ((double)c->tmp2[i] - c->tmp[i]) * 60); }
      c->hl = (db->tag[bf] == CROUCH) != (kind == CROUCH) ? 0.2 : 0.1;
      if (jump) {
        c->lock = db->landOf[bf] + 6 < db->clipEnd[bf] ? db->landOf[bf] + 6 : db->clipEnd[bf];
        double rx, rz, ry; db_root(db, bf, bm, &rx, &rz, &ry);
        c->rv[0] = c->rootVel[0] - (co * rx + s * rz) * 60; c->rv[1] = c->rootVel[1] - (-s * rx + co * rz) * 60;
      }
      c->f = bf; c->mir = bm;
    }
  }
  /* play on */
  double dx, dz, dy; db_root(db, c->f, c->mir, &dx, &dz, &dy);
  const double co = cos(c->yaw), s = sin(c->yaw), ox = c->pos[0], oz = c->pos[1];
  c->pos[0] += co * dx + s * dz; c->pos[1] += -s * dx + co * dz; c->yaw = wrapA(c->yaw + dy);
  if (c->rv[0] != 0 || c->rv[1] != 0) {
    const double k = exp(-dt / 0.06); c->pos[0] += c->rv[0] * dt; c->pos[1] += c->rv[1] * dt; c->rv[0] *= k; c->rv[1] *= k;
    if (sqrt(c->rv[0] * c->rv[0] + c->rv[1] * c->rv[1]) < 1e-3) c->rv[0] = c->rv[1] = 0;
  }
  if (c->lock >= 0) {
    c->svx = (c->pos[0] - ox) / dt; c->svz = (c->pos[1] - oz) / dt; c->sax = c->saz = 0; c->sx = c->pos[0]; c->sz = c->pos[1]; c->syaw = c->yaw;
    if (c->f >= c->lock) { c->lock = -1; c->t = 1; }
  } else {
    const double kp = 1 - exp(-dt / 0.2), ky = 1 - exp(-dt / 0.15);
    c->pos[0] += (c->sx - c->pos[0]) * kp; c->pos[1] += (c->sz - c->pos[1]) * kp; c->yaw = wrapA(c->yaw + wrapA(c->syaw - c->yaw) * ky);
  }
  if (c->f < db->clipEnd[c->f]) c->f++;
  db_pose(db, c->f, c->mir, c->tmp);
  for (int i = 0; i < P * 3; i++) { double x = c->off[i], v = c->offV[i]; decay(&x, &v, c->hl, dt); c->off[i] = (float)x; c->offV[i] = (float)v; }
  float out[MJ * 3];
  for (int i = 0; i < P * 3; i++) out[i] = (float)((double)c->tmp[i] + c->off[i]);
  for (int j = 1; j < P; j++) { /* the actor's bone lengths */
    const int p = db->parent[j]; const double L = db->rest[j], ax = (double)out[j * 3] - out[p * 3], ay = (double)out[j * 3 + 1] - out[p * 3 + 1], az = (double)out[j * 3 + 2] - out[p * 3 + 2], d = len3(ax, ay, az);
    if (d > 1e-6) { out[j * 3] = (float)(out[p * 3] + ax / d * L); out[j * 3 + 1] = (float)(out[p * 3 + 1] + ay / d * L); out[j * 3 + 2] = (float)(out[p * 3 + 2] + az / d * L); }
  }
  for (int i = 0; i < P * 3; i++) c->outV[i] = (float)(((double)out[i] - c->out[i]) / dt);
  memcpy(c->out, out, sizeof(float) * P * 3);
  memcpy(c->pose, out, sizeof(float) * P * 3);
  ch_crouchDeep(c, c->pose, db->tag[c->f] == CROUCH, dt);
  ch_gaitTone(c, c->pose, dt);
  db_contacts(db, c->f, c->mir, c->contacts);
  for (int k = 0; k < 4; k++) c->cS[k] += (c->contacts[k] - c->cS[k]) * (1 - exp(-dt / 0.03));
  c->rootVel[0] = (c->pos[0] - ox) / dt; c->rootVel[1] = (c->pos[1] - oz) / dt; c->speed = sqrt(c->rootVel[0] * c->rootVel[0] + c->rootVel[1] * c->rootVel[1]);
  ch_toWorld(c);
  ch_plantFeet(c, c->world, dt);
}

static void ch_reset(movy_char *c, double x, double z, double yaw) {
  const movy_db *db = c->db; const int P = db->P;
  c->pos[0] = x; c->pos[1] = z; c->yaw = yaw; c->rootVel[0] = c->rootVel[1] = 0; c->faceYaw = yaw; c->prevPos[0] = x; c->prevPos[1] = z; c->prevYaw = yaw;
  c->speed = c->speedAvg = c->acc = c->clock = 0; c->hasRunDir = 0; c->aimYaw = 0; c->act = 0;
  for (int k = 0; k < 4; k++) c->cS[k] = 1;
  c->heelS[0] = c->heelS[1] = 1; memset(c->locks, 0, sizeof c->locks);
  c->crouchW = 0; c->hasHip = 0;
  /* motion matching starts standing in the idle recording */
  const int c0 = db->idleClip >= 0 ? db->idleClip : 0;
  c->f = db->clipStart[c0] + (db->clipLen[c0] > 30 ? 30 : 0); c->mir = 0; c->t = 1; c->lock = -1; c->hl = 0.1; c->rv[0] = c->rv[1] = 0; c->lastSwitch = -1;
  memset(c->off, 0, sizeof c->off); memset(c->offV, 0, sizeof c->offV); memset(c->outV, 0, sizeof c->outV); memset(c->q, 0, sizeof c->q);
  c->sx = x; c->sz = z; c->svx = c->svz = c->sax = c->saz = 0; c->syaw = yaw; c->lastV[0] = c->lastV[1] = 0; c->lastYaw = yaw;
  db_pose(db, c->f, 0, c->out); memcpy(c->pose, c->out, sizeof(float) * P * 3);
  db_contacts(db, c->f, 0, c->contacts);
  ch_toWorld(c); ch_plantFeet(c, c->world, 1.0 / 60);
  memcpy(c->prevWorld, c->world, sizeof c->world); memcpy(c->prev2World, c->world, sizeof c->world); memcpy(c->Wi, c->world, sizeof c->world);
  c->rXZ[0] = x; c->rXZ[1] = z; c->ryaw = yaw;
  c->seed = 20251;
  c->grip = 0; c->spP = c->spPV = c->spR = c->spRV = c->spAX = c->spAZ = 0; c->hasSpV = 0; c->aimYawS = 0; c->hasArm[0] = c->hasArm[1] = 0;
  c->haveDrawn = 0;
}

/* ---- the drawn pose: the web rig's finish carried over to joint positions ---- */
static void rot_axis(double *v, const double *ax, double ang) { /* Rodrigues, unit axis */
  const double co = cos(ang), s = sin(ang), d = ax[0] * v[0] + ax[1] * v[1] + ax[2] * v[2];
  const double cx = ax[1] * v[2] - ax[2] * v[1], cy = ax[2] * v[0] - ax[0] * v[2], cz = ax[0] * v[1] - ax[1] * v[0];
  for (int i = 0; i < 3; i++) v[i] = v[i] * co + (i == 0 ? cx : i == 1 ? cy : cz) * s + ax[i] * d * (1 - co);
}
static void rot_about(double *W, int j, const double *pivot, const double *ax, double ang) {
  double v[3] = {W[j * 3] - pivot[0], W[j * 3 + 1] - pivot[1], W[j * 3 + 2] - pivot[2]}; rot_axis(v, ax, ang);
  W[j * 3] = pivot[0] + v[0]; W[j * 3 + 1] = pivot[1] + v[1]; W[j * 3 + 2] = pivot[2] + v[2];
}
static int is_below(const movy_db *db, int j, int anc) { for (int p = db->parent[j]; p >= 0; p = db->parent[p]) if (p == anc) return 1; return 0; }
static void norm3(double *v) { double l = len3(v[0], v[1], v[2]); if (l > 1e-12) { v[0] /= l; v[1] /= l; v[2] /= l; } }
static void cross3(const double *a, const double *b, double *o) { o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0]; }
static double dot3(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
#define JV(W, j, o) double o[3] = {(W)[(j) * 3], (W)[(j) * 3 + 1], (W)[(j) * 3 + 2]}

static void ch_style(movy_char *c, double *W, double dt) {
  const movy_db *db = c->db; const int *J = db->J, P = db->P;
  const double v = c->speedAvg;
  c->grip += (clampd((v - 1.8) / 1.2, 0, 1) - c->grip) * (1 - exp(-dt / 0.325));
  const double grip = c->grip, mv = clampd((v - 0.2) / 0.9, 0, 1), sprint = clampd((v - 3.4) / 1.0, 0, 1), runLean = 4 * clampd((v - 2.0) / 0.8, 0, 1) + 7 * sprint;
  /* the spine's own dynamics: the chest leans into speeding up and slowing down and into a turn, on an underdamped
     spring (~2.2 Hz, damping 0.45) */
  { const double h = fmax(dt, 1e-3), pv0 = c->hasSpV ? c->spV[0] : c->rootVel[0], pv1 = c->hasSpV ? c->spV[1] : c->rootVel[1];
    c->spV[0] = c->rootVel[0]; c->spV[1] = c->rootVel[1]; c->hasSpV = 1;
    const double k = 1 - exp(-h / 0.08); c->spAX += ((c->rootVel[0] - pv0) / h - c->spAX) * k; c->spAZ += ((c->rootVel[1] - pv1) / h - c->spAZ) * k;
    const double f = c->yaw, aF = c->spAX * sin(f) + c->spAZ * cos(f), aL = c->spAX * cos(f) - c->spAZ * sin(f);
    const double tp = clampd(aF * 0.025, -0.14, 0.14), tr = clampd(-aL * 0.025, -0.16, 0.16), w = 2 * PI * 2.2, z = 0.45;
    c->spPV += (w * w * (tp - c->spP) - 2 * z * w * c->spPV) * h; c->spP += c->spPV * h; c->spRV += (w * w * (tr - c->spR) - 2 * z * w * c->spRV) * h; c->spR += c->spRV * h; }
  c->aimYawS += (c->aimYaw - c->aimYawS) * (1 - exp(-dt / 0.15));
  const double f = c->yaw, left[3] = {cos(f), 0, -sin(f)}, fwd[3] = {sin(f), 0, cos(f)}, up[3] = {0, 1, 0};
  const double lean = (1.5 * mv * (1 - 0.5 * grip) + runLean) * DEG;
  /* twist: the chest turns against the hips x1.25 walking (from shoulder and hip lines, against the stand pose's) */
  double tw;
  { JV(W, J[J_LHIP], lh); JV(W, J[J_RHIP], rh); JV(W, J[J_LSHOULDER], ls); JV(W, J[J_RSHOULDER], rs);
    const float *st = db->stand; const int a = J[J_LHIP] * 3, b = J[J_RHIP] * 3, e = J[J_LSHOULDER] * 3, g = J[J_RSHOULDER] * 3;
    const double yh = atan2(-(lh[2] - rh[2]), lh[0] - rh[0]), ys = atan2(-(ls[2] - rs[2]), ls[0] - rs[0]);
    const double y0 = atan2(-(st[e + 2] - st[g + 2]), st[e] - st[g]) - atan2(-(st[a + 2] - st[b + 2]), st[a] - st[b]);
    tw = wrapA(ys - yh - y0) * (1.25 - 1) * mv; }
  /* shared up the spine: pivot joint, then weights for lean, pitch/roll, twist, aim yaw, aim pitch */
  static const double WT[5][5] = {{0.45, 0.25, 0.25, 0.20, 0}, {0.30, 0.30, 0.30, 0.25, 0.10}, {0.25, 0.30, 0.30, 0.30, 0.12}, {0, 0.05, 0, 0.15, 0.28}, {0, -0.20, -0.15, 0.10, 0.50}};
  const int piv[5] = {J[J_CHEST], J[J_CHEST2], J[J_CHEST3], J[J_NECK], J[J_HEAD]};
  const double aimP = c->cmd.aim_pitch;
  for (int i = 0; i < 5; i++) {
    JV(W, piv[i], p);
    const double aL = WT[i][0] * lean + WT[i][1] * c->spP + WT[i][4] * aimP, aF = WT[i][1] * c->spR, aU = WT[i][2] * tw + WT[i][3] * c->aimYawS;
    if (fabs(aL) + fabs(aF) + fabs(aU) < 1e-9) continue;
    for (int j = 0; j < P; j++) if (is_below(db, j, piv[i])) { rot_about(W, j, p, up, aU); rot_about(W, j, p, left, aL); rot_about(W, j, p, fwd, aF); }
  }
  /* arms: in the chest's frame */
  JV(W, J[J_CHEST3], c3); JV(W, J[J_NECK], nk); JV(W, J[J_LSHOULDER], lsh); JV(W, J[J_RSHOULDER], rsh);
  double cu[3] = {nk[0] - c3[0], nk[1] - c3[1], nk[2] - c3[2]}; norm3(cu);
  double cl[3] = {lsh[0] - rsh[0], lsh[1] - rsh[1], lsh[2] - rsh[2]}; { const double d = dot3(cl, cu); for (int i = 0; i < 3; i++) cl[i] -= cu[i] * d; } norm3(cl);
  double cf[3]; cross3(cl, cu, cf);
  const double swing = 1 - 0.25 * grip;
  for (int sd = 0; sd < 2; sd++) {
    const int jS = J[sd ? J_RSHOULDER : J_LSHOULDER], jE = J[sd ? J_RELBOW : J_LELBOW], jW = J[sd ? J_RWRIST : J_LWRIST], jH = J[sd ? J_RWRISTEND : J_LWRISTEND];
    JV(W, jS, sh);
    const int arm[3] = {jE, jW, jH};
    if (swing < 1) { /* running: the arms pump in a tighter arc (75% of the recorded swing about hanging down) */
      JV(W, jE, el); double ua[3] = {el[0] - sh[0], el[1] - sh[1], el[2] - sh[2]}; norm3(ua);
      double tg[3]; for (int i = 0; i < 3; i++) tg[i] = -cu[i] + (ua[i] + cu[i]) * swing; norm3(tg);
      double ax[3]; cross3(ua, tg, ax); const double sl = len3(ax[0], ax[1], ax[2]);
      if (sl > 1e-9) { const double ang = atan2(sl, dot3(ua, tg)); for (int i = 0; i < 3; i++) ax[i] /= sl; for (int i = 0; i < 3; i++) rot_about(W, arm[i], sh, ax, ang); }
      /* and the elbows bend at most ~95 degrees, so the forearms pump forward rather than up to the chin */
      JV(W, jE, e2); JV(W, jW, w2); double u[3] = {e2[0] - sh[0], e2[1] - sh[1], e2[2] - sh[2]}, fa[3] = {w2[0] - e2[0], w2[1] - e2[1], w2[2] - e2[2]}; norm3(u); norm3(fa);
      const double flex = acos(clampd(dot3(u, fa), -1, 1)), mx = (95 + 85 * (1 - grip)) * DEG;
      if (flex > mx) { double ax2[3]; cross3(u, fa, ax2); norm3(ax2); rot_about(W, jW, e2, ax2, mx - flex); rot_about(W, jH, e2, ax2, mx - flex); }
    }
    { JV(W, jE, el); double ua[3] = {el[0] - sh[0], el[1] - sh[1], el[2] - sh[2]}; norm3(ua);
      const double ang0 = atan2(dot3(ua, cf), -dot3(ua, cu));
      if (!c->hasArm[sd]) { c->hasArm[sd] = 1; c->armS[sd] = ang0; c->armM[sd] = ang0; }
      c->armS[sd] += (ang0 - c->armS[sd]) * (1 - exp(-dt / 0.06)); const double ang = c->armS[sd];
      c->armM[sd] += (ang - c->armM[sd]) * (1 - exp(-dt / 0.8));
      if (mv > 0 || grip > 0) {
        const double k = mv * (1 - grip);
        double d = (c->armSwing - 1) * (ang - c->armM[sd]) * k + 2 * k * DEG;
        d += grip * mv * ((1.9 + 1.3 * sprint - 1) * (ang - c->armM[sd]) - (18 + 12 * sprint) * DEG);
        for (int i = 0; i < 3; i++) rot_about(W, arm[i], sh, cl, -d);
        JV(W, jE, e3); rot_about(W, jW, e3, cl, 5 * k * DEG); rot_about(W, jH, e3, cl, 5 * k * DEG);
      }
    }
    /* the hand in line with the forearm (the recorded hands flop, the wrist cocking back on every forward swing) */
    { JV(W, jE, el); JV(W, jW, wr); double d[3] = {wr[0] - el[0], wr[1] - el[1], wr[2] - el[2]}; norm3(d); const double hl = db->rest[jH];
      for (int i = 0; i < 3; i++) W[jH * 3 + i] = wr[i] + d[i] * hl; }
  }
}

/* frame (3x3, columns x, y, z) from a primary direction p (y) and a side reference s (x, made square to y) */
static void frame_of(const double *p, const double *s, double *m) {
  double y[3] = {p[0], p[1], p[2]}; norm3(y);
  double x[3] = {s[0], s[1], s[2]}; const double d = dot3(x, y); for (int i = 0; i < 3; i++) x[i] -= y[i] * d; norm3(x);
  double z[3]; cross3(x, y, z);
  for (int i = 0; i < 3; i++) { m[i * 3 + 0] = x[i]; m[i * 3 + 1] = y[i]; m[i * 3 + 2] = z[i]; }
}
static void joint_frame(const movy_db *db, const double *W, int j, double *m) {
  const int *J = db->J; const int ch = db->child[j];
  JV(W, J[J_LHIP], lh); JV(W, J[J_RHIP], rh); JV(W, J[J_LSHOULDER], ls); JV(W, J[J_RSHOULDER], rs);
  double ah[3] = {lh[0] - rh[0], lh[1] - rh[1], lh[2] - rh[2]}, as[3] = {ls[0] - rs[0], ls[1] - rs[1], ls[2] - rs[2]}; norm3(ah); norm3(as);
  double p[3], s[3];
  JV(W, j, a); JV(W, ch >= 0 ? ch : j, b); for (int i = 0; i < 3; i++) p[i] = b[i] - a[i];
  if (j == J[J_HIPS]) { const double d = dot3(p, ah); for (int i = 0; i < 3; i++) { s[i] = ah[i]; p[i] -= ah[i] * d; } } /* hip line exact */
  else if (j == J[J_CHEST]) { for (int i = 0; i < 3; i++) s[i] = ah[i] * 0.67 + as[i] * 0.33; }
  else if (j == J[J_CHEST2]) { for (int i = 0; i < 3; i++) s[i] = ah[i] * 0.34 + as[i] * 0.66; }
  else if (j == J[J_LCOLLAR] || j == J[J_RCOLLAR]) { JV(W, J[J_CHEST4], c4); JV(W, J[J_NECK], nk); for (int i = 0; i < 3; i++) s[i] = nk[i] - c4[i]; }
  else if (is_below(db, j, J[J_LHIP]) || is_below(db, j, J[J_RHIP]) || j == J[J_LHIP] || j == J[J_RHIP]) { for (int i = 0; i < 3; i++) s[i] = ah[i]; }
  else { for (int i = 0; i < 3; i++) s[i] = as[i]; }
  /* (a bone lying along its side reference - an arm raised sideways - takes the body's forward instead) */
  { double pn[3] = {p[0], p[1], p[2]}, sn[3] = {s[0], s[1], s[2]}; norm3(pn); norm3(sn);
    if (fabs(dot3(pn, sn)) > 0.97) { const double up[3] = {0, 1, 0}; cross3(ah, up, s); } }
  frame_of(p, s, m);
}
static void mat_to_quat(const double *m, double *q) { /* m row-major 3x3 */
  const double tr = m[0] + m[4] + m[8];
  if (tr > 0) { const double s = sqrt(tr + 1.0) * 2; q[3] = 0.25 * s; q[0] = (m[7] - m[5]) / s; q[1] = (m[2] - m[6]) / s; q[2] = (m[3] - m[1]) / s; }
  else if (m[0] > m[4] && m[0] > m[8]) { const double s = sqrt(1.0 + m[0] - m[4] - m[8]) * 2; q[3] = (m[7] - m[5]) / s; q[0] = 0.25 * s; q[1] = (m[1] + m[3]) / s; q[2] = (m[2] + m[6]) / s; }
  else if (m[4] > m[8]) { const double s = sqrt(1.0 + m[4] - m[0] - m[8]) * 2; q[3] = (m[2] - m[6]) / s; q[0] = (m[1] + m[3]) / s; q[1] = 0.25 * s; q[2] = (m[5] + m[7]) / s; }
  else { const double s = sqrt(1.0 + m[8] - m[0] - m[4]) * 2; q[3] = (m[3] - m[1]) / s; q[0] = (m[2] + m[6]) / s; q[1] = (m[5] + m[7]) / s; q[2] = 0.25 * s; }
}

static void ch_draw(movy_char *c, double dt) {
  const movy_db *db = c->db; const int P = db->P;
  for (int i = 0; i < P * 3; i++) c->drawn[i] = c->Wi[i];
  if (c->style) ch_style(c, c->drawn, dt);
  if (c->scale != 1) for (int i = 0; i < P * 3; i++) c->drawn[i] *= c->scale; /* the whole motion scaled: a bigger body takes bigger steps */
  /* rotations: each joint's frame now, against the same frame in the stand pose */
  double st[MJ * 3]; for (int i = 0; i < P * 3; i++) st[i] = db->stand[i];
  for (int j = 0; j < P; j++) {
    double mc[9], ms[9], r[9];
    const int src = db->child[j] >= 0 ? j : db->parent[j]; /* end joints: their parent's */
    joint_frame(db, c->drawn, src, mc); joint_frame(db, st, src, ms);
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) r[a * 3 + b] = mc[a * 3 + 0] * ms[b * 3 + 0] + mc[a * 3 + 1] * ms[b * 3 + 1] + mc[a * 3 + 2] * ms[b * 3 + 2];
    mat_to_quat(r, c->rot + j * 4);
    double *q = c->rot + j * 4; const double l = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]); for (int i = 0; i < 4; i++) q[i] /= l;
  }
  c->haveDrawn = 1;
}

movy_char *movy_char_new(const movy_db *db, float x, float z, float yaw) {
  if (!db) { set_err("no database"); return NULL; }
  movy_char *c = (movy_char *)calloc(1, sizeof *c);
  if (!c) { set_err("out of memory"); return NULL; }
  c->db = db; c->axes = MOVY_AXES_GLTF; c->style = 1; c->footLock = 1; c->scale = 1;
  c->speeds[MOVY_WALK] = 1.5; c->speeds[MOVY_JOG] = 2.7; c->speeds[MOVY_RUN] = 3.3; c->speeds[MOVY_SPRINT] = 4.4; c->speeds[MOVY_CROUCH] = 0.9;
  c->armSwing = 1.7; c->hipYawKeep = 0.6; c->hipRollKeep = 0.75; c->crouchDrop = 0.18; c->crouchLean = 25;
  movy_char_teleport(c, x, z, yaw);
  return c;
}
void movy_char_free(movy_char *c) { free(c); }

void movy_char_teleport(movy_char *c, float x, float z, float yaw) {
  if (!c) return;
  double mx, mz; axes_ground_in(c->axes, x, z, &mx, &mz); const double k = axes_scale(c->axes) * c->scale;
  ch_reset(c, mx / k, mz / k, c->axes == MOVY_AXES_GLTF ? yaw : -yaw);
  memset(&c->cmd, 0, sizeof c->cmd);
  ch_draw(c, 1.0 / 60);
}

void movy_char_set_option(movy_char *c, int o, float v) {
  if (!c) return;
  switch (o) {
    case MOVY_OPT_AXES: c->axes = (int)v; break;
    case MOVY_OPT_SCALE: if (v > 0) c->scale = v; break;
    case MOVY_OPT_STYLE: c->style = v != 0; break;
    case MOVY_OPT_FOOT_LOCK: c->footLock = v != 0; break;
    case MOVY_OPT_SPEED_WALK: case MOVY_OPT_SPEED_JOG: case MOVY_OPT_SPEED_RUN: case MOVY_OPT_SPEED_SPRINT: case MOVY_OPT_SPEED_CROUCH: if (v > 0) c->speeds[o - MOVY_OPT_SPEED_WALK] = v; break;
    case MOVY_OPT_ARM_SWING: c->armSwing = v; break;
    case MOVY_OPT_HIP_YAW_KEEP: c->hipYawKeep = v; break;
    case MOVY_OPT_HIP_ROLL_KEEP: c->hipRollKeep = v; break;
    case MOVY_OPT_CROUCH_DROP: c->crouchDrop = v; break;
    case MOVY_OPT_CROUCH_LEAN: c->crouchLean = v; break;
    default: break;
  }
}
float movy_char_get_option(const movy_char *c, int o) {
  if (!c) return 0;
  switch (o) {
    case MOVY_OPT_AXES: return (float)c->axes;
    case MOVY_OPT_SCALE: return (float)c->scale;
    case MOVY_OPT_STYLE: return (float)c->style;
    case MOVY_OPT_FOOT_LOCK: return (float)c->footLock;
    case MOVY_OPT_SPEED_WALK: case MOVY_OPT_SPEED_JOG: case MOVY_OPT_SPEED_RUN: case MOVY_OPT_SPEED_SPRINT: case MOVY_OPT_SPEED_CROUCH: return (float)c->speeds[o - MOVY_OPT_SPEED_WALK];
    case MOVY_OPT_ARM_SWING: return (float)c->armSwing;
    case MOVY_OPT_HIP_YAW_KEEP: return (float)c->hipYawKeep;
    case MOVY_OPT_HIP_ROLL_KEEP: return (float)c->hipRollKeep;
    case MOVY_OPT_CROUCH_DROP: return (float)c->crouchDrop;
    case MOVY_OPT_CROUCH_LEAN: return (float)c->crouchLean;
    default: return 0;
  }
}

void movy_char_update(movy_char *c, const movy_input *in, float dtf) {
  if (!c || !(dtf > 0)) return;
  const double dt = dtf, step = 1.0 / 60; const int P = c->db->P;
  if (in) { c->cmd = *in; if (in->jump) c->act = 1; } else memset(&c->cmd, 0, sizeof c->cmd);
  c->acc += dt; int n = 0;
  while (c->acc >= step && n < 4) {
    memcpy(c->prev2World, c->prevWorld, sizeof(float) * P * 3); memcpy(c->prevWorld, c->world, sizeof(float) * P * 3);
    c->prevPos[0] = c->pos[0]; c->prevPos[1] = c->pos[1]; c->prevYaw = c->yaw;
    ch_mmStep(c, step); c->acc -= step; n++;
  }
  if (n == 4) c->acc = 0;
  /* drawn between the last two steps (C1 Hermite: velocities do not jump at 60 Hz) */
  const double f = clampd(c->acc / step, 0, 1), f2 = f * f, f3 = f2 * f, h00 = 2 * f3 - 3 * f2 + 1, h10 = f3 - 2 * f2 + f, h01 = 3 * f2 - 2 * f3, h11 = f3 - f2;
  c->rXZ[0] = lerpd(c->prevPos[0], c->pos[0], f); c->rXZ[1] = lerpd(c->prevPos[1], c->pos[1], f); c->ryaw = c->prevYaw + wrapA(c->yaw - c->prevYaw) * f;
  for (int i = 0; i < P * 3; i++) { const double a = c->prevWorld[i], b = c->world[i]; c->Wi[i] = (float)(h00 * a + h10 * (a - c->prev2World[i]) + h01 * b + h11 * (b - a)); }
  ch_draw(c, dt);
}

void movy_char_positions(const movy_char *c, float *out) {
  if (!c || !out) return;
  for (int j = 0; j < c->db->P; j++) axes_pos(c->axes, c->drawn + j * 3, out + j * 3);
}
void movy_char_rotations(const movy_char *c, float *out) {
  if (!c || !out) return;
  for (int j = 0; j < c->db->P; j++) axes_rot(c->axes, c->rot + j * 4, out + j * 4);
}
void movy_char_root(const movy_char *c, float out[3]) {
  if (!c || !out) return;
  const double v[3] = {c->rXZ[0] * c->scale, 0, c->rXZ[1] * c->scale}; float o[3]; axes_pos(c->axes, v, o);
  if (c->axes == MOVY_AXES_UNREAL) { out[0] = o[0]; out[1] = o[1]; } else { out[0] = o[0]; out[1] = o[2]; }
  out[2] = (float)(c->axes == MOVY_AXES_GLTF ? c->ryaw : -c->ryaw);
}
void movy_char_contacts(const movy_char *c, float out[4]) { if (c && out) for (int k = 0; k < 4; k++) out[k] = (float)c->cS[k]; }
float movy_char_speed(const movy_char *c) { return c ? (float)(c->speedAvg * c->scale) : 0; }
int movy_char_state(const movy_char *c) {
  if (!c) return 0;
  const int t = c->db->tag[c->f];
  return c->lock >= 0 ? MOVY_STATE_JUMPING : t == CROUCH ? MOVY_STATE_CROUCHED : MOVY_STATE_MOVING;
}

/* ---- testing hooks (not in movy.h; built with -DMOVY_DEBUG_API): the undrawn world pose, for comparing with the
   web runtime (tests/parity_dump.c) ---- */
#ifdef MOVY_DEBUG_API
MOVY_API void movy__debug_world(const movy_char *c, float *out) { if (c && out) memcpy(out, c->Wi, sizeof(float) * c->db->P * 3); }
MOVY_API int movy__debug_frame(const movy_char *c, int *mir) { if (mir) *mir = c->mir; return c->f; }
#endif
