# Movy for Ruby (Fiddle, in the standard library): realistic human locomotion from real motion capture.
#
#   require_relative "movy"
#   db = Movy::Database.new("models/Movy-Moves.gguf")
#   hero = Movy::Character.new(db)
#   hero.update(move: [0, 1], gait: Movy::JOG, dt: 1.0 / 60)
#   hero.positions   # => [[x, y, z], ...] 28 joints, world space
#
# Needs the shared library (runtime/c: `make`); looked for in $MOVY_LIB, next to this file, then runtime/c.
require "fiddle"
require "fiddle/import"

module Movy
  WALK, JOG, RUN, SPRINT, CROUCH = 0, 1, 2, 3, 4
  AXES_GLTF, AXES_UNITY, AXES_UNREAL = 0, 1, 2
  MOVING, JUMPING, CROUCHED = 0, 1, 2
  OPT_AXES = 0

  module C
    extend Fiddle::Importer
    here = File.dirname(File.expand_path(__FILE__))
    names = RUBY_PLATFORM =~ /darwin/ ? ["libmovy.dylib"] : RUBY_PLATFORM =~ /mswin|mingw/ ? ["movy.dll"] : ["libmovy.so"]
    cands = [ENV["MOVY_LIB"]].compact + names.flat_map { |n| [File.join(here, n), File.join(here, "..", "..", "c", n)] } + names
    lib = cands.find { |c| File.exist?(c) } || names.first
    dlload lib
    typealias "size_t", "unsigned long"
    Input = struct ["float move[2]", "float face[2]", "int gait", "int jump", "float aim_pitch"]
    extern "void* movy_db_load(const char*)"
    extern "void* movy_db_load_memory(const void*, size_t)"
    extern "void movy_db_free(void*)"
    extern "const char* movy_last_error()"
    extern "int movy_joint_count(void*)"
    extern "const char* movy_joint_name(void*, int)"
    extern "int movy_joint_parent(void*, int)"
    extern "int movy_joint_find(void*, const char*)"
    extern "int movy_db_add_style(void*, const char*)"
    extern "int movy_style_count(void*)"
    extern "const char* movy_style_name(void*, int)"
    extern "const char* movy_style_description(void*, int)"
    extern "int movy_style_find(void*, const char*)"
    extern "int movy_char_set_style(void*, int)"
    extern "int movy_char_get_style(void*)"
    extern "void* movy_char_new(void*, float, float, float)"
    extern "void movy_char_free(void*)"
    extern "void movy_char_teleport(void*, float, float, float)"
    extern "void movy_char_set_option(void*, int, float)"
    extern "void movy_char_update(void*, void*, float)"
    extern "void movy_char_positions(void*, void*)"
    extern "void movy_char_rotations(void*, void*)"
    extern "void movy_char_root(void*, void*)"
    extern "void movy_char_contacts(void*, void*)"
    extern "float movy_char_speed(void*)"
    extern "int movy_char_state(void*)"
  end

  class Error < StandardError; end

  class Database
    attr_reader :ptr, :joint_count
    def initialize(path)
      @ptr = C.movy_db_load(path)
      raise Error, "movy: #{C.movy_last_error}" if @ptr.null?
      @joint_count = C.movy_joint_count(@ptr)
      ObjectSpace.define_finalizer(self, Database.release(@ptr))
    end
    def self.release(ptr) = proc { C.movy_db_free(ptr) }
    def joint(name) = C.movy_joint_find(@ptr, name)
    # adds a movement style (models/styles/<Style>.gguf); returns its index
    def add_style(path)
      i = C.movy_db_add_style(@ptr, path)
      raise Error, "movy: #{C.movy_last_error}" if i < 0
      i
    end
    def styles = (0...C.movy_style_count(@ptr)).map { |i| C.movy_style_name(@ptr, i).to_s }
    def style(name) = C.movy_style_find(@ptr, name)
    def joint_name(j) = C.movy_joint_name(@ptr, j).to_s
    def joint_parent(j) = C.movy_joint_parent(@ptr, j)
  end

  class Character
    def initialize(db, x: 0.0, z: 0.0, yaw: 0.0, axes: AXES_GLTF)
      @db = db # keeps the database alive
      @ptr = C.movy_char_new(db.ptr, 0, 0, 0)
      @n = db.joint_count
      @pos = Fiddle::Pointer.malloc(@n * 12, Fiddle::RUBY_FREE)
      @rot = Fiddle::Pointer.malloc(@n * 16, Fiddle::RUBY_FREE)
      @out = Fiddle::Pointer.malloc(16, Fiddle::RUBY_FREE)
      @in = C::Input.malloc(Fiddle::RUBY_FREE)
      C.movy_char_set_option(@ptr, OPT_AXES, axes)
      teleport(x, z, yaw)
      ObjectSpace.define_finalizer(self, Character.release(@ptr))
    end
    def self.release(ptr) = proc { C.movy_char_free(ptr) }
    def teleport(x, z, yaw = 0.0) = C.movy_char_teleport(@ptr, x, z, yaw)
    def set_option(option, value) = C.movy_char_set_option(@ptr, option, value)
    # move: wanted travel on the ground, length 0..1; face: direction to keep facing (strafe)
    def update(move: [0, 0], gait: WALK, dt: 1.0 / 60, face: [0, 0], jump: false, aim_pitch: 0.0)
      @in.move = move.map(&:to_f); @in.face = face.map(&:to_f); @in.gait = gait; @in.jump = jump ? 1 : 0; @in.aim_pitch = aim_pitch
      C.movy_char_update(@ptr, @in, dt)
    end
    def positions
      C.movy_char_positions(@ptr, @pos); @pos[0, @n * 12].unpack("e*").each_slice(3).to_a
    end
    def rotations
      C.movy_char_rotations(@ptr, @rot); @rot[0, @n * 16].unpack("e*").each_slice(4).to_a
    end
    def root
      C.movy_char_root(@ptr, @out); @out[0, 12].unpack("e*")
    end
    def contacts
      C.movy_char_contacts(@ptr, @out); @out[0, 16].unpack("e*")
    end
    def speed = C.movy_char_speed(@ptr)
    def style = C.movy_char_get_style(@ptr)
    def style=(i)
      C.movy_char_set_style(@ptr, i)
    end
    def state = C.movy_char_state(@ptr)
  end
end

if __FILE__ == $0 # ruby movy.rb ../../../models/Movy-Moves.gguf
  db = Movy::Database.new(ARGV[0] || "models/Movy-Moves.gguf")
  hero = Movy::Character.new(db)
  head = db.joint("Head")
  (6 * 60).times do |frame|
    t = frame / 60.0
    hero.update(move: t < 2 ? [0, 1] : [1, 0], gait: t < 3 ? Movy::WALK : Movy::JOG, jump: frame == 240)
    next unless frame % 60 == 0
    x, z, yaw = hero.root
    printf("t=%.0fs root (%5.2f, %5.2f) yaw %5.2f  %.2f m/s  head y %.2f\n", t, x, z, yaw, hero.speed, hero.positions[head][1])
  end
  begin
    Movy::Database.new("/no/such.gguf"); raise "no error"
  rescue Movy::Error => e
    puts "error ok: #{e.message}"
  end
  raise "did not move" unless hero.root[0] > 3
  old = db.add_style(File.join(File.dirname(ARGV[0] || "models/x"), "styles", "Old.gguf"))
  hero.style = old
  300.times { hero.update(move: [0, 1]) }
  raise "style" unless db.styles == %w[Neutral Old] && hero.style == old && hero.speed < 0.5
  puts "style ok: #{db.styles[old]} walks at #{hero.speed.round(2)} m/s"
  puts "ruby: all checks passed"
end
