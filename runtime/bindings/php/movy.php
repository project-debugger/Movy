<?php
// Movy for PHP (FFI extension, PHP 7.4+; enable ffi.enable=1 or run from the CLI): realistic human locomotion.
//
//   require 'movy.php';
//   $db = new Movy\Database('models/Movy-Moves.gguf');
//   $hero = new Movy\Character($db);
//   $hero->update([0, 1], Movy\JOG, 1 / 60);
//   $hero->positions();   // [[x, y, z], ...] 28 joints
//
// Needs the shared library (runtime/c: `make`); looked for in $MOVY_LIB, next to this file, then runtime/c.
namespace Movy;

const WALK = 0, JOG = 1, RUN = 2, SPRINT = 3, CROUCH = 4;
const AXES_GLTF = 0, AXES_UNITY = 1, AXES_UNREAL = 2;
const MOVING = 0, JUMPING = 1, CROUCHED = 2;

final class Lib {
    private static $ffi = null;
    public static function get(): \FFI {
        if (self::$ffi) return self::$ffi;
        $name = PHP_OS_FAMILY === 'Darwin' ? 'libmovy.dylib' : (PHP_OS_FAMILY === 'Windows' ? 'movy.dll' : 'libmovy.so');
        $cands = array_filter([getenv('MOVY_LIB') ?: null, __DIR__ . "/$name", __DIR__ . "/../../c/$name", $name]);
        $lib = $name; foreach ($cands as $c) if (is_file($c)) { $lib = $c; break; }
        return self::$ffi = \FFI::cdef('
            typedef struct movy_db movy_db; typedef struct movy_char movy_char;
            typedef struct { float move[2]; float face[2]; int gait; int jump; float aim_pitch; } movy_input;
            movy_db *movy_db_load(const char *path); void movy_db_free(movy_db *db); const char *movy_last_error(void);
            int movy_joint_count(const movy_db *db); const char *movy_joint_name(const movy_db *db, int j); int movy_joint_find(const movy_db *db, const char *n);
            movy_char *movy_char_new(const movy_db *db, float x, float z, float yaw); void movy_char_free(movy_char *c);
            void movy_char_teleport(movy_char *c, float x, float z, float yaw); void movy_char_set_option(movy_char *c, int o, float v);
            void movy_char_update(movy_char *c, const movy_input *in, float dt);
            void movy_char_positions(const movy_char *c, float *out); void movy_char_rotations(const movy_char *c, float *out);
            void movy_char_root(const movy_char *c, float *out); void movy_char_contacts(const movy_char *c, float *out);
            float movy_char_speed(const movy_char *c); int movy_char_state(const movy_char *c);
            int movy_db_add_style(movy_db *db, const char *path); int movy_style_count(const movy_db *db);
            const char *movy_style_name(const movy_db *db, int i); int movy_style_find(const movy_db *db, const char *n);
            int movy_char_set_style(movy_char *c, int i); int movy_char_get_style(const movy_char *c);', $lib);
    }
}

final class Database {
    public $ptr; public int $jointCount;
    public function __construct(string $path) {
        $f = Lib::get(); $this->ptr = $f->movy_db_load($path);
        if ($this->ptr === null) throw new \RuntimeException('movy: ' . $f->movy_last_error());
        $this->jointCount = $f->movy_joint_count($this->ptr);
    }
    public function joint(string $name): int { return Lib::get()->movy_joint_find($this->ptr, $name); }
    /** adds a movement style (models/styles/<Style>.gguf); returns its index */
    public function addStyle(string $path): int { $f = Lib::get(); $i = $f->movy_db_add_style($this->ptr, $path); if ($i < 0) throw new \RuntimeException('movy: ' . $f->movy_last_error()); return $i; }
    public function styles(): array { $f = Lib::get(); $o = []; for ($i = 0; $i < $f->movy_style_count($this->ptr); $i++) $o[] = $f->movy_style_name($this->ptr, $i); return $o; }
    public function style(string $name): int { return Lib::get()->movy_style_find($this->ptr, $name); }
    public function __destruct() { if ($this->ptr) Lib::get()->movy_db_free($this->ptr); }
}

final class Character {
    private $ptr, $db, $pos, $rot, $out, $in; private int $n;
    public function __construct(Database $db, float $x = 0, float $z = 0, float $yaw = 0, int $axes = AXES_GLTF) {
        $f = Lib::get(); $this->db = $db; $this->n = $db->jointCount;
        $this->ptr = $f->movy_char_new($db->ptr, 0, 0, 0);
        $this->pos = $f->new("float[" . ($this->n * 3) . "]"); $this->rot = $f->new("float[" . ($this->n * 4) . "]");
        $this->out = $f->new('float[4]'); $this->in = $f->new('movy_input');
        $f->movy_char_set_option($this->ptr, 0, $axes); $this->teleport($x, $z, $yaw);
    }
    public function teleport(float $x, float $z, float $yaw = 0): void { Lib::get()->movy_char_teleport($this->ptr, $x, $z, $yaw); }
    public function setOption(int $o, float $v): void { Lib::get()->movy_char_set_option($this->ptr, $o, $v); }
    /** $move: wanted travel on the ground, length 0..1; $face: direction to keep facing (strafe) */
    public function update(array $move, int $gait = WALK, float $dt = 1 / 60, array $face = [0, 0], bool $jump = false, float $aimPitch = 0): void {
        $i = $this->in; $i->move[0] = $move[0]; $i->move[1] = $move[1]; $i->face[0] = $face[0]; $i->face[1] = $face[1];
        $i->gait = $gait; $i->jump = $jump ? 1 : 0; $i->aim_pitch = $aimPitch;
        Lib::get()->movy_char_update($this->ptr, \FFI::addr($i), $dt);
    }
    public function positions(): array { Lib::get()->movy_char_positions($this->ptr, $this->pos); $o = []; for ($j = 0; $j < $this->n; $j++) $o[] = [$this->pos[$j * 3], $this->pos[$j * 3 + 1], $this->pos[$j * 3 + 2]]; return $o; }
    public function rotations(): array { Lib::get()->movy_char_rotations($this->ptr, $this->rot); $o = []; for ($j = 0; $j < $this->n; $j++) $o[] = [$this->rot[$j * 4], $this->rot[$j * 4 + 1], $this->rot[$j * 4 + 2], $this->rot[$j * 4 + 3]]; return $o; }
    public function root(): array { Lib::get()->movy_char_root($this->ptr, $this->out); return [$this->out[0], $this->out[1], $this->out[2]]; }
    public function contacts(): array { Lib::get()->movy_char_contacts($this->ptr, $this->out); return [$this->out[0], $this->out[1], $this->out[2], $this->out[3]]; }
    public function speed(): float { return Lib::get()->movy_char_speed($this->ptr); }
    public function setStyle(int $i): int { return Lib::get()->movy_char_set_style($this->ptr, $i); }
    public function style(): int { return Lib::get()->movy_char_get_style($this->ptr); }
    public function state(): int { return Lib::get()->movy_char_state($this->ptr); }
    public function __destruct() { if ($this->ptr) Lib::get()->movy_char_free($this->ptr); }
}

if (PHP_SAPI === 'cli' && realpath($argv[0] ?? '') === __FILE__) { // php movy.php ../../../models/Movy-Moves.gguf
    $db = new Database($argv[1] ?? 'models/Movy-Moves.gguf');
    $hero = new Character($db); $head = $db->joint('Head');
    for ($frame = 0; $frame < 6 * 60; $frame++) {
        $t = $frame / 60;
        $hero->update($t < 2 ? [0, 1] : [1, 0], $t < 3 ? WALK : JOG, 1 / 60, [0, 0], $frame === 240);
        if ($frame % 60 === 0) { [$x, $z, $yaw] = $hero->root(); printf("t=%.0fs root (%5.2f, %5.2f) yaw %5.2f  %.2f m/s  head y %.2f\n", $t, $x, $z, $yaw, $hero->speed(), $hero->positions()[$head][1]); }
    }
    try { new Database('/no/such.gguf'); throw new \Exception('no error'); } catch (\RuntimeException $e) { echo 'error ok: ', $e->getMessage(), "\n"; }
    if ($hero->root()[0] < 3) throw new \Exception('did not move');
    $old = $db->addStyle(dirname($argv[1] ?? 'models/x') . '/styles/Old.gguf'); $hero->setStyle($old);
    for ($i = 0; $i < 300; $i++) $hero->update([0, 1]);
    if ($db->styles() !== ['Neutral', 'Old'] || $hero->style() !== $old || $hero->speed() > 0.5) throw new \Exception('style');
    printf("style ok: Old walks at %.2f m/s\n", $hero->speed());
    echo "php: all checks passed\n";
}
