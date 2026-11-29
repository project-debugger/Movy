// Movy for C++ (header-only wrapper over runtime/c): RAII, exceptions, std::array outputs.
//
//   #include "movy.hpp"                         // and compile runtime/c/movy.c into your project (or link libmovy)
//   movy::Database db("models/Movy-Moves.gguf");
//   movy::Character hero(db);
//   hero.update({ .move = {0, 1}, .gait = MOVY_JOG }, dt);
//   hero.setStyle(db.addStyle("models/styles/Zombie.gguf"));   // optional: one of 100 movement styles
//   for (int j = 0; j < db.jointCount(); j++) { auto p = hero.position(j); auto q = hero.rotation(j); ... }
#pragma once
#include <array>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../c/movy.h"

namespace movy {

using Vec3 = std::array<float, 3>;
using Quat = std::array<float, 4>; // x, y, z, w

enum class Gait { Walk = MOVY_WALK, Jog = MOVY_JOG, Run = MOVY_RUN, Sprint = MOVY_SPRINT, Crouch = MOVY_CROUCH };
enum class Axes { GLTF = MOVY_AXES_GLTF, Unity = MOVY_AXES_UNITY, Unreal = MOVY_AXES_UNREAL };
enum class State { Moving = MOVY_STATE_MOVING, Jumping = MOVY_STATE_JUMPING, Crouched = MOVY_STATE_CROUCHED };

struct Input {
  std::array<float, 2> move{0, 0}; // wanted travel on the ground, length 0..1
  std::array<float, 2> face{0, 0}; // direction to keep facing (strafe / aim), 0,0 = where you go
  int gait = MOVY_WALK;
  bool jump = false;
  float aimPitch = 0;
};

class Database {
 public:
  explicit Database(const std::string &path) : db_(movy_db_load(path.c_str())) { check(); }
  Database(const void *data, size_t size) : db_(movy_db_load_memory(data, size)) { check(); }
  ~Database() { movy_db_free(db_); }
  Database(const Database &) = delete;
  Database &operator=(const Database &) = delete;
  Database(Database &&o) noexcept : db_(std::exchange(o.db_, nullptr)) {}
  Database &operator=(Database &&o) noexcept { std::swap(db_, o.db_); return *this; }

  int jointCount() const { return movy_joint_count(db_); }
  std::string jointName(int j) const { const char *n = movy_joint_name(db_, j); return n ? n : ""; }
  int jointParent(int j) const { return movy_joint_parent(db_, j); }
  int joint(const std::string &name) const { return movy_joint_find(db_, name.c_str()); }
  std::vector<Vec3> standPose(Axes axes = Axes::GLTF) const {
    std::vector<Vec3> out(jointCount()); movy_stand_pose(db_, static_cast<int>(axes), out[0].data()); return out;
  }
  /** Adds a movement style (models/styles/<Style>.gguf); returns its index for Character::setStyle */
  int addStyle(const std::string &path) { int i = movy_db_add_style(db_, path.c_str()); if (i < 0) throw std::runtime_error(std::string("movy: ") + movy_last_error()); return i; }
  int addStyle(const void *data, size_t size) { int i = movy_db_add_style_memory(db_, data, size); if (i < 0) throw std::runtime_error(std::string("movy: ") + movy_last_error()); return i; }
  int styleCount() const { return movy_style_count(db_); }
  std::string styleName(int i) const { const char *n = movy_style_name(db_, i); return n ? n : ""; }
  std::string styleDescription(int i) const { const char *n = movy_style_description(db_, i); return n ? n : ""; }
  int style(const std::string &name) const { return movy_style_find(db_, name.c_str()); }
  const movy_db *get() const { return db_; }

 private:
  void check() { if (!db_) throw std::runtime_error(std::string("movy: ") + movy_last_error()); }
  movy_db *db_;
};

class Character {
 public:
  explicit Character(const Database &db, float x = 0, float z = 0, float yaw = 0, Axes axes = Axes::GLTF)
      : c_(movy_char_new(db.get(), 0, 0, 0)), n_(db.jointCount()) {
    if (!c_) throw std::runtime_error(std::string("movy: ") + movy_last_error());
    movy_char_set_option(c_, MOVY_OPT_AXES, static_cast<float>(axes));
    teleport(x, z, yaw);
  }
  ~Character() { movy_char_free(c_); }
  Character(const Character &) = delete;
  Character &operator=(const Character &) = delete;
  Character(Character &&o) noexcept : c_(std::exchange(o.c_, nullptr)), n_(o.n_), pos_(std::move(o.pos_)), rot_(std::move(o.rot_)) {}

  void teleport(float x, float z, float yaw) { movy_char_teleport(c_, x, z, yaw); refresh(); }
  void setOption(int option, float value) { movy_char_set_option(c_, option, value); }
  float option(int option) const { return movy_char_get_option(c_, option); }

  void update(const Input &in, float dt) {
    movy_input i{};
    i.move[0] = in.move[0]; i.move[1] = in.move[1]; i.face[0] = in.face[0]; i.face[1] = in.face[1];
    i.gait = in.gait; i.jump = in.jump ? 1 : 0; i.aim_pitch = in.aimPitch;
    movy_char_update(c_, &i, dt);
    refresh();
  }

  int jointCount() const { return n_; }
  Vec3 position(int j) const { return {pos_[j * 3], pos_[j * 3 + 1], pos_[j * 3 + 2]}; }
  Quat rotation(int j) const { return {rot_[j * 4], rot_[j * 4 + 1], rot_[j * 4 + 2], rot_[j * 4 + 3]}; }
  const std::vector<float> &positions() const { return pos_; } // joint_count * 3
  const std::vector<float> &rotations() const { return rot_; } // joint_count * 4
  Vec3 root() const { Vec3 r; movy_char_root(c_, r.data()); return r; } // x, z (Unreal: x, y), yaw
  std::array<float, 4> contacts() const { std::array<float, 4> c; movy_char_contacts(c_, c.data()); return c; }
  float speed() const { return movy_char_speed(c_); }
  State state() const { return static_cast<State>(movy_char_state(c_)); }
  /** 0: the base motion; else a style index from Database::addStyle */
  int setStyle(int style) { return movy_char_set_style(c_, style); }
  int style() const { return movy_char_get_style(c_); }
  movy_char *get() { return c_; }

 private:
  void refresh() { pos_.resize(n_ * 3); rot_.resize(n_ * 4); movy_char_positions(c_, pos_.data()); movy_char_rotations(c_, rot_.data()); }
  movy_char *c_;
  int n_;
  std::vector<float> pos_, rot_;
};

} // namespace movy
