//! # Movy for Rust
//!
//! Realistic human locomotion from real motion capture: walking, jogging, running, sprinting, side-stepping,
//! crouch-walking and jumping, by motion matching (the way current AAA games move their characters), with
//! planted feet. Every frame you get the world position and rotation of each of the character's 28 joints to drive
//! your own skeleton. A safe wrapper over the portable C core (`runtime/c`), which this crate compiles.
//!
//! ```no_run
//! use movy::{Database, Character, Input, Gait};
//! let db = Database::load("models/Movy-Moves.gguf")?;
//! let mut hero = Character::new(&db);
//! let input = Input { movement: [0.0, 1.0], gait: Gait::Jog, ..Default::default() };
//! hero.update(&input, 1.0 / 60.0);
//! for (j, p) in hero.positions().iter().enumerate() {
//!     println!("{} at {:?}", db.joint_name(j).unwrap(), p);
//! }
//! # Ok::<(), movy::Error>(())
//! ```
//!
//! A [`Database`] is read-only once loaded and can be shared between threads (`Sync`); each [`Character`] borrows
//! it, so the database outlives its characters, and is `Send` (move it to the thread that updates it).

use std::ffi::{c_char, c_float, c_int, c_void, CStr, CString};
use std::marker::PhantomData;
use std::path::Path;
use std::ptr::NonNull;

/// The raw C API (`runtime/c/movy.h`).
pub mod sys {
    use super::*;
    #[repr(C)]
    pub struct movy_db { _p: [u8; 0] }
    #[repr(C)]
    pub struct movy_char { _p: [u8; 0] }
    #[repr(C)]
    #[derive(Clone, Copy, Default, Debug)]
    pub struct movy_input { pub move_: [c_float; 2], pub face: [c_float; 2], pub gait: c_int, pub jump: c_int, pub aim_pitch: c_float }
    pub const MOVY_MAX_JOINTS: usize = 64;
    extern "C" {
        pub fn movy_db_load(path: *const c_char) -> *mut movy_db;
        pub fn movy_db_load_memory(data: *const c_void, size: usize) -> *mut movy_db;
        pub fn movy_db_free(db: *mut movy_db);
        pub fn movy_last_error() -> *const c_char;
        pub fn movy_version() -> *const c_char;
        pub fn movy_joint_count(db: *const movy_db) -> c_int;
        pub fn movy_joint_name(db: *const movy_db, joint: c_int) -> *const c_char;
        pub fn movy_joint_parent(db: *const movy_db, joint: c_int) -> c_int;
        pub fn movy_joint_find(db: *const movy_db, name: *const c_char) -> c_int;
        pub fn movy_clip_count(db: *const movy_db) -> c_int;
        pub fn movy_frame_count(db: *const movy_db) -> c_int;
        pub fn movy_stand_pose(db: *const movy_db, axes: c_int, out_xyz: *mut c_float);
        pub fn movy_db_add_style(db: *mut movy_db, path: *const c_char) -> c_int;
        pub fn movy_db_add_style_memory(db: *mut movy_db, data: *const c_void, size: usize) -> c_int;
        pub fn movy_style_count(db: *const movy_db) -> c_int;
        pub fn movy_style_name(db: *const movy_db, style: c_int) -> *const c_char;
        pub fn movy_style_description(db: *const movy_db, style: c_int) -> *const c_char;
        pub fn movy_style_find(db: *const movy_db, name: *const c_char) -> c_int;
        pub fn movy_char_set_style(c: *mut movy_char, style: c_int) -> c_int;
        pub fn movy_char_get_style(c: *const movy_char) -> c_int;
        pub fn movy_char_new(db: *const movy_db, x: c_float, z: c_float, yaw: c_float) -> *mut movy_char;
        pub fn movy_char_free(c: *mut movy_char);
        pub fn movy_char_teleport(c: *mut movy_char, x: c_float, z: c_float, yaw: c_float);
        pub fn movy_char_set_option(c: *mut movy_char, option: c_int, value: c_float);
        pub fn movy_char_get_option(c: *const movy_char, option: c_int) -> c_float;
        pub fn movy_char_update(c: *mut movy_char, input: *const movy_input, dt: c_float);
        pub fn movy_char_positions(c: *const movy_char, out_xyz: *mut c_float);
        pub fn movy_char_rotations(c: *const movy_char, out_xyzw: *mut c_float);
        pub fn movy_char_root(c: *const movy_char, out: *mut c_float);
        pub fn movy_char_contacts(c: *const movy_char, out: *mut c_float);
        pub fn movy_char_speed(c: *const movy_char) -> c_float;
        pub fn movy_char_state(c: *const movy_char) -> c_int;
    }
}

/// Loading failed (the C core's message).
#[derive(Debug, Clone)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "movy: {}", self.0) }
}
impl std::error::Error for Error {}
fn last_error() -> Error { Error(unsafe { CStr::from_ptr(sys::movy_last_error()) }.to_string_lossy().into_owned()) }

/// The C core's version.
pub fn version() -> &'static str { unsafe { CStr::from_ptr(sys::movy_version()) }.to_str().unwrap_or("?") }

/// How the character moves: each a recorded manner of moving.
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Gait { #[default] Walk = 0, Jog = 1, Run = 2, Sprint = 3, Crouch = 4 }

/// Coordinate conventions for everything going in and out.
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Axes {
    /// Y up, right handed, metres (glTF, Bevy, Fyrox, three.js, Godot).
    #[default]
    Gltf = 0,
    /// Y up, left handed (X right, Z forward), metres.
    Unity = 1,
    /// Z up, left handed (X forward, Y right), centimetres.
    Unreal = 2,
}

/// What the character is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State { Moving, Jumping, Crouched }

/// Tuning knobs ([`Character::set_option`]).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opt {
    Scale = 1, Style = 2, FootLock = 3,
    SpeedWalk = 10, SpeedJog = 11, SpeedRun = 12, SpeedSprint = 13, SpeedCrouch = 14,
    ArmSwing = 20, HipYawKeep = 21, HipRollKeep = 22, CrouchDrop = 23, CrouchLean = 24,
}

/// What the player (or your AI) asks for this frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct Input {
    /// Wanted travel on the ground, length 0..=1 (a stick): (x, z) for Y-up axes, (x, y) for Unreal.
    pub movement: [f32; 2],
    /// Direction to keep facing while moving (strafing, aiming); zero = face where you go.
    pub face: [f32; 2],
    pub gait: Gait,
    /// True on the frame a jump is asked.
    pub jump: bool,
    /// First-person view pitch (radians, + down): the upper body follows it.
    pub aim_pitch: f32,
}

/// The root on the ground.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Root { pub x: f32, pub z: f32, pub yaw: f32 }

/// The motion database (`models/Movy-Moves.gguf`).
pub struct Database { ptr: NonNull<sys::movy_db> }
unsafe impl Send for Database {}
unsafe impl Sync for Database {} // read-only once loaded

impl Database {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        let p = CString::new(path.as_ref().to_string_lossy().as_bytes()).map_err(|_| Error("path contains a NUL byte".into()))?;
        NonNull::new(unsafe { sys::movy_db_load(p.as_ptr()) }).map(|ptr| Database { ptr }).ok_or_else(last_error)
    }
    /// From the file's bytes (copied), e.g. `include_bytes!`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        NonNull::new(unsafe { sys::movy_db_load_memory(bytes.as_ptr().cast(), bytes.len()) }).map(|ptr| Database { ptr }).ok_or_else(last_error)
    }
    pub fn joint_count(&self) -> usize { unsafe { sys::movy_joint_count(self.ptr.as_ptr()) as usize } }
    pub fn joint_name(&self, joint: usize) -> Option<&str> {
        let p = unsafe { sys::movy_joint_name(self.ptr.as_ptr(), joint as c_int) };
        if p.is_null() { None } else { unsafe { CStr::from_ptr(p) }.to_str().ok() }
    }
    pub fn joint_parent(&self, joint: usize) -> Option<usize> {
        let p = unsafe { sys::movy_joint_parent(self.ptr.as_ptr(), joint as c_int) };
        if p < 0 { None } else { Some(p as usize) }
    }
    /// Index of a joint by name ("Hips", "LeftKnee", ...).
    pub fn joint(&self, name: &str) -> Option<usize> {
        let n = CString::new(name).ok()?;
        let j = unsafe { sys::movy_joint_find(self.ptr.as_ptr(), n.as_ptr()) };
        if j < 0 { None } else { Some(j as usize) }
    }
    pub fn clip_count(&self) -> usize { unsafe { sys::movy_clip_count(self.ptr.as_ptr()) as usize } }
    pub fn frame_count(&self) -> usize { unsafe { sys::movy_frame_count(self.ptr.as_ptr()) as usize } }
    /// Adds a movement style (`models/styles/<Style>.gguf`, one of 100STYLE's 100); returns its index for
    /// [`Character::set_style`]. Needs `&mut`: add styles before sharing the database between threads.
    pub fn add_style<P: AsRef<Path>>(&mut self, path: P) -> Result<usize, Error> {
        let p = CString::new(path.as_ref().to_string_lossy().as_bytes()).map_err(|_| Error("path contains a NUL byte".into()))?;
        let i = unsafe { sys::movy_db_add_style(self.ptr.as_ptr(), p.as_ptr()) };
        if i < 0 { Err(last_error()) } else { Ok(i as usize) }
    }
    /// A style from the file's bytes.
    pub fn add_style_bytes(&mut self, bytes: &[u8]) -> Result<usize, Error> {
        let i = unsafe { sys::movy_db_add_style_memory(self.ptr.as_ptr(), bytes.as_ptr().cast(), bytes.len()) };
        if i < 0 { Err(last_error()) } else { Ok(i as usize) }
    }
    /// 1 + the styles added (style 0 is the base motion).
    pub fn style_count(&self) -> usize { unsafe { sys::movy_style_count(self.ptr.as_ptr()) as usize } }
    pub fn style_name(&self, style: usize) -> Option<&str> {
        let p = unsafe { sys::movy_style_name(self.ptr.as_ptr(), style as c_int) };
        if p.is_null() { None } else { unsafe { CStr::from_ptr(p) }.to_str().ok() }
    }
    pub fn style_description(&self, style: usize) -> Option<&str> {
        let p = unsafe { sys::movy_style_description(self.ptr.as_ptr(), style as c_int) };
        if p.is_null() { None } else { unsafe { CStr::from_ptr(p) }.to_str().ok() }
    }
    /// Index of an added style by name ("Zombie", ...).
    pub fn style(&self, name: &str) -> Option<usize> {
        let n = CString::new(name).ok()?;
        let i = unsafe { sys::movy_style_find(self.ptr.as_ptr(), n.as_ptr()) };
        if i < 0 { None } else { Some(i as usize) }
    }
    /// The stand pose rotations are measured from (pose your skeleton like this once to bind it).
    pub fn stand_pose(&self, axes: Axes) -> Vec<[f32; 3]> {
        let mut v = vec![[0.0f32; 3]; self.joint_count()];
        unsafe { sys::movy_stand_pose(self.ptr.as_ptr(), axes as c_int, v.as_mut_ptr().cast()) };
        v
    }
}
impl Drop for Database {
    fn drop(&mut self) { unsafe { sys::movy_db_free(self.ptr.as_ptr()) } }
}

/// One character steered through the database.
pub struct Character<'db> {
    ptr: NonNull<sys::movy_char>,
    pos: Vec<[f32; 3]>,
    rot: Vec<[f32; 4]>,
    _db: PhantomData<&'db Database>,
}
unsafe impl Send for Character<'_> {}

impl<'db> Character<'db> {
    /// At the origin facing +Z, in glTF axes.
    pub fn new(db: &'db Database) -> Self { Self::with_axes(db, Axes::Gltf, 0.0, 0.0, 0.0) }
    /// At (x, z) (Unreal: (x, y)) facing yaw, in the given axes.
    pub fn with_axes(db: &'db Database, axes: Axes, x: f32, z: f32, yaw: f32) -> Self {
        let ptr = NonNull::new(unsafe { sys::movy_char_new(db.ptr.as_ptr(), 0.0, 0.0, 0.0) }).expect("movy: out of memory");
        unsafe { sys::movy_char_set_option(ptr.as_ptr(), 0, axes as i32 as f32) };
        let n = db.joint_count();
        let mut c = Character { ptr, pos: vec![[0.0; 3]; n], rot: vec![[0.0, 0.0, 0.0, 1.0]; n], _db: PhantomData };
        c.teleport(x, z, yaw);
        c
    }
    pub fn teleport(&mut self, x: f32, z: f32, yaw: f32) { unsafe { sys::movy_char_teleport(self.ptr.as_ptr(), x, z, yaw) }; self.refresh(); }
    pub fn set_option(&mut self, opt: Opt, value: f32) { unsafe { sys::movy_char_set_option(self.ptr.as_ptr(), opt as c_int, value) } }
    pub fn option(&self, opt: Opt) -> f32 { unsafe { sys::movy_char_get_option(self.ptr.as_ptr(), opt as c_int) } }
    /// Advance by `dt` seconds (any frame rate).
    pub fn update(&mut self, input: &Input, dt: f32) {
        let i = sys::movy_input { move_: input.movement, face: input.face, gait: input.gait as c_int, jump: input.jump as c_int, aim_pitch: input.aim_pitch };
        unsafe { sys::movy_char_update(self.ptr.as_ptr(), &i, dt) };
        self.refresh();
    }
    /// World position of every joint.
    pub fn positions(&self) -> &[[f32; 3]] { &self.pos }
    /// World rotation (x, y, z, w) of every joint: the turn from the stand pose to now.
    /// For a skeleton bound in the stand pose: `bone_world = rotations()[j] * bone_world_in_stand_pose`.
    pub fn rotations(&self) -> &[[f32; 4]] { &self.rot }
    pub fn root(&self) -> Root { let mut r = [0.0f32; 3]; unsafe { sys::movy_char_root(self.ptr.as_ptr(), r.as_mut_ptr()) }; Root { x: r[0], z: r[1], yaw: r[2] } }
    /// Feet on the ground 0..=1: left heel, left ball, right heel, right ball.
    pub fn contacts(&self) -> [f32; 4] { let mut c = [0.0f32; 4]; unsafe { sys::movy_char_contacts(self.ptr.as_ptr(), c.as_mut_ptr()) }; c }
    /// Ground speed, m/s (smoothed).
    pub fn speed(&self) -> f32 { unsafe { sys::movy_char_speed(self.ptr.as_ptr()) } }
    /// Moves in a style from [`Database::add_style`] (0: the base motion); returns the style now set.
    pub fn set_style(&mut self, style: usize) -> usize { unsafe { sys::movy_char_set_style(self.ptr.as_ptr(), style as c_int) as usize } }
    pub fn style(&self) -> usize { unsafe { sys::movy_char_get_style(self.ptr.as_ptr()) as usize } }
    pub fn state(&self) -> State {
        match unsafe { sys::movy_char_state(self.ptr.as_ptr()) } { 1 => State::Jumping, 2 => State::Crouched, _ => State::Moving }
    }
    fn refresh(&mut self) {
        unsafe {
            sys::movy_char_positions(self.ptr.as_ptr(), self.pos.as_mut_ptr().cast());
            sys::movy_char_rotations(self.ptr.as_ptr(), self.rot.as_mut_ptr().cast());
        }
    }
}
impl Drop for Character<'_> {
    fn drop(&mut self) { unsafe { sys::movy_char_free(self.ptr.as_ptr()) } }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn db() -> Database { Database::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../models/Movy-Moves.gguf")).expect("load") }

    #[test]
    fn walks_forward() {
        let db = db();
        assert_eq!(db.joint_count(), 28);
        assert_eq!(db.joint("Hips"), Some(0));
        assert_eq!(db.joint_parent(0), None);
        let mut c = Character::new(&db);
        let input = Input { movement: [0.0, 1.0], ..Default::default() };
        for _ in 0..240 { c.update(&input, 1.0 / 60.0); }
        let r = c.root();
        assert!(r.z > 3.5 && r.x.abs() < 0.6, "{r:?}");
        assert!((c.speed() - 1.5).abs() < 0.4);
        let hips = c.positions()[0];
        assert!(hips[1] > 0.85 && hips[1] < 1.05);
        for q in c.rotations() { assert!(((q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) - 1.0).abs() < 1e-3); }
    }

    #[test]
    fn errors_and_threads() {
        assert!(Database::load("/no/such/file.gguf").is_err());
        assert!(Database::from_bytes(b"not a database").is_err());
        let db = std::sync::Arc::new(db());
        let handles: Vec<_> = (0..4).map(|i| {
            let db = db.clone();
            std::thread::spawn(move || {
                let mut c = Character::new(&db);
                let input = Input { movement: [0.0, 1.0], gait: if i % 2 == 0 { Gait::Jog } else { Gait::Walk }, ..Default::default() };
                for _ in 0..120 { c.update(&input, 1.0 / 60.0); }
                c.root().z
            })
        }).collect();
        let z: Vec<f32> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(z[0], z[2]);
        assert!(z[0] > z[1]);
    }

    #[test]
    fn styles() {
        let mut db = db();
        let old = db.add_style(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../models/styles/Old.gguf")).expect("style");
        assert_eq!(db.style_name(old), Some("Old"));
        assert_eq!(db.style("Old"), Some(old));
        assert!(db.add_style("/no/such.gguf").is_err());
        let mut c = Character::new(&db);
        assert_eq!(c.set_style(old), old);
        for _ in 0..300 { c.update(&Input { movement: [0.0, 1.0], ..Default::default() }, 1.0 / 60.0); }
        assert!(c.speed() < 0.5, "an old man's walk: {}", c.speed());
    }

    #[test]
    fn unreal_axes() {
        let db = db();
        let mut c = Character::with_axes(&db, Axes::Unreal, 0.0, 0.0, 0.0);
        let input = Input { movement: [1.0, 0.0], ..Default::default() }; // Unreal +X: forward
        for _ in 0..180 { c.update(&input, 1.0 / 60.0); }
        let r = c.root();
        assert!(r.x > 250.0 && r.z.abs() < 60.0, "{r:?}"); // (Root.z holds Unreal's y)
        assert!(c.positions()[0][2] > 85.0); // hips ~95 cm up (Z)
    }
}
