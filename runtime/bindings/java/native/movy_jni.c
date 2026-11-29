/* JNI glue for dev.movy.Movy (Java, Kotlin, Android). Build with the C core into one library, e.g.
     cc -O2 -shared -fPIC -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -I../../../c native/movy_jni.c ../../../c/movy.c -lm -o libmovyjni.so
   Android: add native/movy_jni.c and runtime/c/movy.c to your CMakeLists (add_library(movyjni SHARED ...)). */
#include <jni.h>
#include <stdint.h>
#include "movy.h"

#define FN(name) JNICALL Java_dev_movy_Movy_##name
#define DB(h) ((movy_db *)(intptr_t)(h))
#define CH(h) ((movy_char *)(intptr_t)(h))

JNIEXPORT jlong FN(dbLoad)(JNIEnv *e, jclass k, jstring path) {
  (void)k; const char *p = (*e)->GetStringUTFChars(e, path, NULL); if (!p) return 0;
  movy_db *db = movy_db_load(p); (*e)->ReleaseStringUTFChars(e, path, p); return (jlong)(intptr_t)db;
}
JNIEXPORT jlong FN(dbLoadBytes)(JNIEnv *e, jclass k, jbyteArray data) {
  (void)k; const jsize n = (*e)->GetArrayLength(e, data); jbyte *b = (*e)->GetByteArrayElements(e, data, NULL); if (!b) return 0;
  movy_db *db = movy_db_load_memory(b, (size_t)n); (*e)->ReleaseByteArrayElements(e, data, b, JNI_ABORT); return (jlong)(intptr_t)db;
}
JNIEXPORT void FN(dbFree)(JNIEnv *e, jclass k, jlong h) { (void)e; (void)k; movy_db_free(DB(h)); }
JNIEXPORT jstring FN(lastError)(JNIEnv *e, jclass k) { (void)k; return (*e)->NewStringUTF(e, movy_last_error()); }
JNIEXPORT jstring FN(version)(JNIEnv *e, jclass k) { (void)k; return (*e)->NewStringUTF(e, movy_version()); }
JNIEXPORT jint FN(jointCount)(JNIEnv *e, jclass k, jlong h) { (void)e; (void)k; return movy_joint_count(DB(h)); }
JNIEXPORT jstring FN(jointName)(JNIEnv *e, jclass k, jlong h, jint j) { (void)k; const char *n = movy_joint_name(DB(h), j); return n ? (*e)->NewStringUTF(e, n) : NULL; }
JNIEXPORT jint FN(jointParent)(JNIEnv *e, jclass k, jlong h, jint j) { (void)e; (void)k; return movy_joint_parent(DB(h), j); }
JNIEXPORT jint FN(jointFind)(JNIEnv *e, jclass k, jlong h, jstring name) {
  (void)k; const char *n = (*e)->GetStringUTFChars(e, name, NULL); if (!n) return -1;
  const int j = movy_joint_find(DB(h), n); (*e)->ReleaseStringUTFChars(e, name, n); return j;
}
JNIEXPORT void FN(standPose)(JNIEnv *e, jclass k, jlong h, jint axes, jfloatArray out) {
  (void)k; float buf[MOVY_MAX_JOINTS * 3]; movy_stand_pose(DB(h), axes, buf); (*e)->SetFloatArrayRegion(e, out, 0, movy_joint_count(DB(h)) * 3, buf);
}
JNIEXPORT jlong FN(charNew)(JNIEnv *e, jclass k, jlong db, jfloat x, jfloat z, jfloat yaw) { (void)e; (void)k; return (jlong)(intptr_t)movy_char_new(DB(db), x, z, yaw); }
JNIEXPORT void FN(charFree)(JNIEnv *e, jclass k, jlong h) { (void)e; (void)k; movy_char_free(CH(h)); }
JNIEXPORT void FN(charTeleport)(JNIEnv *e, jclass k, jlong h, jfloat x, jfloat z, jfloat yaw) { (void)e; (void)k; movy_char_teleport(CH(h), x, z, yaw); }
JNIEXPORT void FN(charSetOption)(JNIEnv *e, jclass k, jlong h, jint o, jfloat v) { (void)e; (void)k; movy_char_set_option(CH(h), o, v); }
JNIEXPORT jfloat FN(charGetOption)(JNIEnv *e, jclass k, jlong h, jint o) { (void)e; (void)k; return movy_char_get_option(CH(h), o); }
JNIEXPORT void FN(charUpdate)(JNIEnv *e, jclass k, jlong h, jfloat mx, jfloat mz, jfloat fx, jfloat fz, jint gait, jboolean jump, jfloat aim, jfloat dt) {
  (void)e; (void)k; movy_input in; in.move[0] = mx; in.move[1] = mz; in.face[0] = fx; in.face[1] = fz; in.gait = gait; in.jump = jump ? 1 : 0; in.aim_pitch = aim;
  movy_char_update(CH(h), &in, dt);
}
/* outputs: one JNI copy per array per frame */
JNIEXPORT void FN(charPositions)(JNIEnv *e, jclass k, jlong h, jint n, jfloatArray out) { (void)k; float b[MOVY_MAX_JOINTS * 3]; movy_char_positions(CH(h), b); (*e)->SetFloatArrayRegion(e, out, 0, n * 3, b); }
JNIEXPORT void FN(charRotations)(JNIEnv *e, jclass k, jlong h, jint n, jfloatArray out) { (void)k; float b[MOVY_MAX_JOINTS * 4]; movy_char_rotations(CH(h), b); (*e)->SetFloatArrayRegion(e, out, 0, n * 4, b); }
JNIEXPORT void FN(charRoot)(JNIEnv *e, jclass k, jlong h, jfloatArray out) { (void)k; float b[3]; movy_char_root(CH(h), b); (*e)->SetFloatArrayRegion(e, out, 0, 3, b); }
JNIEXPORT void FN(charContacts)(JNIEnv *e, jclass k, jlong h, jfloatArray out) { (void)k; float b[4]; movy_char_contacts(CH(h), b); (*e)->SetFloatArrayRegion(e, out, 0, 4, b); }
JNIEXPORT jfloat FN(charSpeed)(JNIEnv *e, jclass k, jlong h) { (void)e; (void)k; return movy_char_speed(CH(h)); }
JNIEXPORT jint FN(charState)(JNIEnv *e, jclass k, jlong h) { (void)e; (void)k; return movy_char_state(CH(h)); }
JNIEXPORT jint FN(dbAddStyle)(JNIEnv *e, jclass k, jlong h, jstring path) {
  (void)k; const char *p = (*e)->GetStringUTFChars(e, path, NULL); if (!p) return -1;
  const int i = movy_db_add_style(DB(h), p); (*e)->ReleaseStringUTFChars(e, path, p); return i;
}
JNIEXPORT jint FN(dbAddStyleBytes)(JNIEnv *e, jclass k, jlong h, jbyteArray data) {
  (void)k; const jsize n = (*e)->GetArrayLength(e, data); jbyte *b = (*e)->GetByteArrayElements(e, data, NULL); if (!b) return -1;
  const int i = movy_db_add_style_memory(DB(h), b, (size_t)n); (*e)->ReleaseByteArrayElements(e, data, b, JNI_ABORT); return i;
}
JNIEXPORT jint FN(styleCount)(JNIEnv *e, jclass k, jlong h) { (void)e; (void)k; return movy_style_count(DB(h)); }
JNIEXPORT jstring FN(styleName)(JNIEnv *e, jclass k, jlong h, jint i) { (void)k; const char *n = movy_style_name(DB(h), i); return n ? (*e)->NewStringUTF(e, n) : NULL; }
JNIEXPORT jstring FN(styleDescription)(JNIEnv *e, jclass k, jlong h, jint i) { (void)k; const char *n = movy_style_description(DB(h), i); return n ? (*e)->NewStringUTF(e, n) : NULL; }
JNIEXPORT jint FN(charSetStyle)(JNIEnv *e, jclass k, jlong h, jint i) { (void)e; (void)k; return movy_char_set_style(CH(h), i); }
JNIEXPORT jint FN(charGetStyle)(JNIEnv *e, jclass k, jlong h) { (void)e; (void)k; return movy_char_get_style(CH(h)); }
