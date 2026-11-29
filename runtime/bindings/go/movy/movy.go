// Package movy: realistic human locomotion from real motion capture (motion matching) for Go games
// (Ebitengine, raylib-go, g3n, your own engine). The portable C core is compiled in by cgo.
//
//	db, err := movy.Load("models/Movy-Moves.gguf")
//	hero := db.NewCharacter(0, 0, 0)
//	hero.Update(movy.Input{Move: [2]float32{0, 1}, Gait: movy.Jog}, dt)
//	joints := hero.Positions() // [][3]float32, world space
package movy

/*
#cgo CFLAGS: -O2 -std=c99 -I${SRCDIR}/../../../c
#cgo !windows LDFLAGS: -lm
#include <stdlib.h>
#include "movy.h"
*/
import "C"

import (
	"errors"
	"runtime"
	"unsafe"
)

type Gait int32

const (
	Walk   Gait = C.MOVY_WALK
	Jog    Gait = C.MOVY_JOG
	Run    Gait = C.MOVY_RUN
	Sprint Gait = C.MOVY_SPRINT
	Crouch Gait = C.MOVY_CROUCH
)

type Axes int32

const (
	AxesGLTF   Axes = C.MOVY_AXES_GLTF   // Y up, right handed, metres
	AxesUnity  Axes = C.MOVY_AXES_UNITY  // Y up, left handed, metres
	AxesUnreal Axes = C.MOVY_AXES_UNREAL // Z up, left handed, centimetres
)

type State int32

const (
	Moving   State = C.MOVY_STATE_MOVING
	Jumping  State = C.MOVY_STATE_JUMPING
	Crouched State = C.MOVY_STATE_CROUCHED
)

// Option ids for Character.SetOption.
const (
	OptAxes        = 0
	OptScale       = 1
	OptStyle       = 2
	OptFootLock    = 3
	OptSpeedWalk   = 10
	OptSpeedJog    = 11
	OptSpeedRun    = 12
	OptSpeedSprint = 13
	OptSpeedCrouch = 14
	OptArmSwing    = 20
	OptHipYawKeep  = 21
	OptHipRollKeep = 22
	OptCrouchDrop  = 23
	OptCrouchLean  = 24
)

// Input is what the player (or your AI) asks for this frame.
type Input struct {
	Move     [2]float32 // wanted travel on the ground, length 0..1: (x, z) for Y-up axes, (x, y) for Unreal
	Face     [2]float32 // direction to keep facing (strafe / aim); zero = face where you go
	Gait     Gait
	Jump     bool    // true on the frame a jump is asked
	AimPitch float32 // first-person view pitch (radians, + down)
}

// Database is the motion database (models/Movy-Moves.gguf); read-only once loaded, safe to share between goroutines.
type Database struct{ p *C.movy_db }

func lastError() error { return errors.New("movy: " + C.GoString(C.movy_last_error())) }

// Version of the C core.
func Version() string { return C.GoString(C.movy_version()) }

// Load reads a motion database file.
func Load(path string) (*Database, error) {
	cs := C.CString(path)
	defer C.free(unsafe.Pointer(cs))
	p := C.movy_db_load(cs)
	if p == nil {
		return nil, lastError()
	}
	db := &Database{p}
	runtime.SetFinalizer(db, (*Database).Close)
	return db, nil
}

// LoadBytes reads a motion database from memory (e.g. go:embed); the bytes are copied.
func LoadBytes(b []byte) (*Database, error) {
	if len(b) == 0 {
		return nil, errors.New("movy: empty data")
	}
	p := C.movy_db_load_memory(unsafe.Pointer(&b[0]), C.size_t(len(b)))
	if p == nil {
		return nil, lastError()
	}
	db := &Database{p}
	runtime.SetFinalizer(db, (*Database).Close)
	return db, nil
}

// Close frees the database (after all its characters are closed). Called by the finalizer otherwise.
func (d *Database) Close() {
	if d.p != nil {
		C.movy_db_free(d.p)
		d.p = nil
	}
}

func (d *Database) JointCount() int        { return int(C.movy_joint_count(d.p)) }
func (d *Database) JointName(j int) string { return C.GoString(C.movy_joint_name(d.p, C.int(j))) }
func (d *Database) JointParent(j int) int  { return int(C.movy_joint_parent(d.p, C.int(j))) }
func (d *Database) ClipCount() int         { return int(C.movy_clip_count(d.p)) }
func (d *Database) FrameCount() int        { return int(C.movy_frame_count(d.p)) }

// Joint returns a joint's index by name ("Hips", "LeftKnee", ...), or -1.
func (d *Database) Joint(name string) int {
	cs := C.CString(name)
	defer C.free(unsafe.Pointer(cs))
	return int(C.movy_joint_find(d.p, cs))
}

// AddStyle adds a movement style (models/styles/<Style>.gguf, one of 100STYLE's 100) and returns its index for
// Character.SetStyle. Add styles before characters update on other goroutines.
func (d *Database) AddStyle(path string) (int, error) {
	cs := C.CString(path)
	defer C.free(unsafe.Pointer(cs))
	i := int(C.movy_db_add_style(d.p, cs))
	if i < 0 {
		return -1, lastError()
	}
	return i, nil
}

// StyleCount is 1 + the styles added (style 0 is the base motion).
func (d *Database) StyleCount() int        { return int(C.movy_style_count(d.p)) }
func (d *Database) StyleName(i int) string { return C.GoString(C.movy_style_name(d.p, C.int(i))) }
func (d *Database) StyleDescription(i int) string {
	return C.GoString(C.movy_style_description(d.p, C.int(i)))
}

// Style returns an added style's index by name, or -1.
func (d *Database) Style(name string) int {
	cs := C.CString(name)
	defer C.free(unsafe.Pointer(cs))
	return int(C.movy_style_find(d.p, cs))
}

// StandPose is the pose rotations are measured from.
func (d *Database) StandPose(axes Axes) [][3]float32 {
	out := make([][3]float32, d.JointCount())
	C.movy_stand_pose(d.p, C.int(axes), (*C.float)(unsafe.Pointer(&out[0][0])))
	return out
}

// Character is one character steered through the database (use from one goroutine at a time).
type Character struct {
	p   *C.movy_char
	db  *Database // keeps the database alive
	pos [][3]float32
	rot [][4]float32
}

// NewCharacter places a character at (x, z) facing yaw (glTF axes; SetAxes to change).
func (d *Database) NewCharacter(x, z, yaw float32) *Character {
	c := &Character{p: C.movy_char_new(d.p, C.float(x), C.float(z), C.float(yaw)), db: d}
	n := d.JointCount()
	c.pos = make([][3]float32, n)
	c.rot = make([][4]float32, n)
	runtime.SetFinalizer(c, (*Character).Close)
	c.refresh()
	return c
}

func (c *Character) Close() {
	if c.p != nil {
		C.movy_char_free(c.p)
		c.p = nil
	}
}

// SetAxes switches the coordinate convention, then places the character at (x, z, yaw) in it.
func (c *Character) SetAxes(a Axes, x, z, yaw float32) {
	C.movy_char_set_option(c.p, OptAxes, C.float(a))
	c.Teleport(x, z, yaw)
}
func (c *Character) Teleport(x, z, yaw float32) {
	C.movy_char_teleport(c.p, C.float(x), C.float(z), C.float(yaw))
	c.refresh()
}
func (c *Character) SetOption(opt int, v float32) {
	C.movy_char_set_option(c.p, C.int(opt), C.float(v))
}
func (c *Character) Option(opt int) float32 { return float32(C.movy_char_get_option(c.p, C.int(opt))) }

// Update advances by dt seconds (any frame rate).
func (c *Character) Update(in Input, dt float32) {
	var ci C.movy_input
	ci.move[0], ci.move[1] = C.float(in.Move[0]), C.float(in.Move[1])
	ci.face[0], ci.face[1] = C.float(in.Face[0]), C.float(in.Face[1])
	ci.gait = C.int(in.Gait)
	if in.Jump {
		ci.jump = 1
	}
	ci.aim_pitch = C.float(in.AimPitch)
	C.movy_char_update(c.p, &ci, C.float(dt))
	c.refresh()
}

// Positions: world position of every joint (valid until the next Update).
func (c *Character) Positions() [][3]float32 { return c.pos }

// Rotations: world rotation (x, y, z, w) of every joint, the turn from the stand pose to now.
func (c *Character) Rotations() [][4]float32 { return c.rot }

// Root: x, z (Unreal: x, y) on the ground and facing yaw.
func (c *Character) Root() (x, z, yaw float32) {
	var r [3]C.float
	C.movy_char_root(c.p, &r[0])
	return float32(r[0]), float32(r[1]), float32(r[2])
}

// Contacts: feet on the ground 0..1 (left heel, left ball, right heel, right ball).
func (c *Character) Contacts() [4]float32 {
	var r [4]C.float
	C.movy_char_contacts(c.p, &r[0])
	return [4]float32{float32(r[0]), float32(r[1]), float32(r[2]), float32(r[3])}
}
func (c *Character) Speed() float32 { return float32(C.movy_char_speed(c.p)) }

// SetStyle moves in a style from Database.AddStyle (0: the base motion); returns the style now set.
func (c *Character) SetStyle(i int) int { return int(C.movy_char_set_style(c.p, C.int(i))) }
func (c *Character) Style() int         { return int(C.movy_char_get_style(c.p)) }
func (c *Character) State() State       { return State(C.movy_char_state(c.p)) }

func (c *Character) refresh() {
	C.movy_char_positions(c.p, (*C.float)(unsafe.Pointer(&c.pos[0][0])))
	C.movy_char_rotations(c.p, (*C.float)(unsafe.Pointer(&c.rot[0][0])))
}
