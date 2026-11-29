"""Movy for Python: realistic human locomotion from real motion capture (motion matching), over the C core.

    import movy
    db = movy.Database("models/Movy-Moves.gguf")
    hero = movy.Character(db)
    hero.update(move=(0, 1), gait=movy.JOG, dt=1/60)
    hero.positions()   # 28 (x, y, z) tuples, world space;  hero.positions_np() -> (28, 3) numpy array
    hero.rotations()   # 28 (x, y, z, w) quaternions

Needs the shared library (runtime/c: `make` builds libmovy.so / libmovy.dylib; or movy.dll). It is looked for in
$MOVY_LIB, next to this file, then in runtime/c of the Movy repository, then on the system's library path.
No other dependencies (numpy only for the *_np helpers). Works in Blender's Python too (bake to an armature).
"""
import ctypes as C
import os
import sys

WALK, JOG, RUN, SPRINT, CROUCH = range(5)
AXES_GLTF, AXES_UNITY, AXES_UNREAL = range(3)
MOVING, JUMPING, CROUCHED = range(3)
OPT_AXES, OPT_SCALE, OPT_STYLE, OPT_FOOT_LOCK = 0, 1, 2, 3
OPT_SPEED_WALK, OPT_SPEED_JOG, OPT_SPEED_RUN, OPT_SPEED_SPRINT, OPT_SPEED_CROUCH = 10, 11, 12, 13, 14
OPT_ARM_SWING, OPT_HIP_YAW_KEEP, OPT_HIP_ROLL_KEEP, OPT_CROUCH_DROP, OPT_CROUCH_LEAN = 20, 21, 22, 23, 24
MAX_JOINTS = 64
__version__ = "1.0.0"


class _Input(C.Structure):
    _fields_ = [("move", C.c_float * 2), ("face", C.c_float * 2), ("gait", C.c_int), ("jump", C.c_int), ("aim_pitch", C.c_float)]


def _load_library():
    names = {"win32": ["movy.dll", "libmovy.dll"], "darwin": ["libmovy.dylib"]}.get(sys.platform, ["libmovy.so"])
    here = os.path.dirname(os.path.abspath(__file__))
    tried = []
    for cand in ([os.environ["MOVY_LIB"]] if os.environ.get("MOVY_LIB") else []) + [os.path.join(d, n) for d in (here, os.path.join(here, "..", "..", "c")) for n in names] + names:
        try:
            return C.CDLL(cand)
        except OSError as e:
            tried.append(f"{cand}: {e}")
    raise OSError("movy: shared library not found (build runtime/c with `make`, or set MOVY_LIB)\n  " + "\n  ".join(tried))


_lib = _load_library()
_P, _F = C.c_void_p, C.POINTER(C.c_float)
for name, res, args in [
    ("movy_db_load", _P, [C.c_char_p]), ("movy_db_load_memory", _P, [C.c_void_p, C.c_size_t]), ("movy_db_free", None, [_P]),
    ("movy_last_error", C.c_char_p, []), ("movy_version", C.c_char_p, []),
    ("movy_joint_count", C.c_int, [_P]), ("movy_joint_name", C.c_char_p, [_P, C.c_int]), ("movy_joint_parent", C.c_int, [_P, C.c_int]),
    ("movy_joint_find", C.c_int, [_P, C.c_char_p]), ("movy_clip_count", C.c_int, [_P]), ("movy_frame_count", C.c_int, [_P]),
    ("movy_stand_pose", None, [_P, C.c_int, _F]),
    ("movy_db_add_style", C.c_int, [_P, C.c_char_p]), ("movy_db_add_style_memory", C.c_int, [_P, C.c_void_p, C.c_size_t]),
    ("movy_style_count", C.c_int, [_P]), ("movy_style_name", C.c_char_p, [_P, C.c_int]), ("movy_style_description", C.c_char_p, [_P, C.c_int]),
    ("movy_style_find", C.c_int, [_P, C.c_char_p]), ("movy_char_set_style", C.c_int, [_P, C.c_int]), ("movy_char_get_style", C.c_int, [_P]),
    ("movy_char_new", _P, [_P, C.c_float, C.c_float, C.c_float]), ("movy_char_free", None, [_P]),
    ("movy_char_teleport", None, [_P, C.c_float, C.c_float, C.c_float]),
    ("movy_char_set_option", None, [_P, C.c_int, C.c_float]), ("movy_char_get_option", C.c_float, [_P, C.c_int]),
    ("movy_char_update", None, [_P, C.POINTER(_Input), C.c_float]),
    ("movy_char_positions", None, [_P, _F]), ("movy_char_rotations", None, [_P, _F]), ("movy_char_root", None, [_P, _F]),
    ("movy_char_contacts", None, [_P, _F]), ("movy_char_speed", C.c_float, [_P]), ("movy_char_state", C.c_int, [_P]),
]:
    fn = getattr(_lib, name); fn.restype = res; fn.argtypes = args


def version():
    return _lib.movy_version().decode()


class MovyError(RuntimeError):
    pass


def _err():
    return MovyError("movy: " + (_lib.movy_last_error() or b"").decode())


class Database:
    """The motion database (models/Movy-Moves.gguf). Read-only once loaded: share it between characters."""

    def __init__(self, path=None, data=None):
        if data is not None:
            buf = bytes(data)
            self._p = _lib.movy_db_load_memory(buf, len(buf))
        else:
            self._p = _lib.movy_db_load(os.fsencode(path))
        if not self._p:
            raise _err()
        self.joint_count = _lib.movy_joint_count(self._p)
        self.joint_names = [_lib.movy_joint_name(self._p, j).decode() for j in range(self.joint_count)]
        self.joint_parents = [_lib.movy_joint_parent(self._p, j) for j in range(self.joint_count)]
        self.clip_count = _lib.movy_clip_count(self._p)
        self.frame_count = _lib.movy_frame_count(self._p)

    def joint(self, name):
        """index of a joint by name ("Hips", "LeftKnee", ...), or -1"""
        return _lib.movy_joint_find(self._p, name.encode())

    def add_style(self, path=None, data=None):
        """adds a movement style (models/styles/<Style>.gguf, one of 100STYLE's 100); returns its index"""
        if data is not None:
            buf = bytes(data); i = _lib.movy_db_add_style_memory(self._p, buf, len(buf))
        else:
            i = _lib.movy_db_add_style(self._p, os.fsencode(path))
        if i < 0:
            raise _err()
        self.frame_count = _lib.movy_frame_count(self._p)
        return i

    @property
    def styles(self):
        """names of the styles added, index 0 the base motion"""
        return [_lib.movy_style_name(self._p, i).decode() for i in range(_lib.movy_style_count(self._p))]

    def style(self, name):
        return _lib.movy_style_find(self._p, name.encode())

    def style_description(self, i):
        d = _lib.movy_style_description(self._p, i); return d.decode() if d else ""

    def stand_pose(self, axes=AXES_GLTF):
        out = (C.c_float * (self.joint_count * 3))()
        _lib.movy_stand_pose(self._p, axes, out)
        return [tuple(out[j * 3:j * 3 + 3]) for j in range(self.joint_count)]

    def close(self):
        if getattr(self, "_p", None):
            _lib.movy_db_free(self._p); self._p = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class Character:
    """One character steered through the database."""

    def __init__(self, db, x=0.0, z=0.0, yaw=0.0, axes=AXES_GLTF):
        self.db = db  # keeps the database alive
        self._p = _lib.movy_char_new(db._p, 0, 0, 0)
        if not self._p:
            raise _err()
        self._n = db.joint_count
        self._pos = (C.c_float * (self._n * 3))()
        self._rot = (C.c_float * (self._n * 4))()
        self._in = _Input()
        _lib.movy_char_set_option(self._p, OPT_AXES, axes)
        self.teleport(x, z, yaw)

    def teleport(self, x, z, yaw=0.0):
        _lib.movy_char_teleport(self._p, x, z, yaw)

    def set_option(self, option, value):
        _lib.movy_char_set_option(self._p, option, value)

    def option(self, option):
        return _lib.movy_char_get_option(self._p, option)

    def update(self, move=(0.0, 0.0), gait=WALK, dt=1 / 60, face=(0.0, 0.0), jump=False, aim_pitch=0.0):
        """move: wanted travel on the ground, length 0..1 ((x, z) Y-up, (x, y) Unreal); face: direction to keep facing"""
        i = self._in
        i.move[0], i.move[1] = move; i.face[0], i.face[1] = face; i.gait = gait; i.jump = 1 if jump else 0; i.aim_pitch = aim_pitch
        _lib.movy_char_update(self._p, C.byref(i), dt)

    def positions(self):
        """world position of every joint: [(x, y, z), ...]"""
        _lib.movy_char_positions(self._p, self._pos)
        p = self._pos
        return [(p[j * 3], p[j * 3 + 1], p[j * 3 + 2]) for j in range(self._n)]

    def rotations(self):
        """world rotation of every joint, (x, y, z, w): the turn from the stand pose to now"""
        _lib.movy_char_rotations(self._p, self._rot)
        r = self._rot
        return [(r[j * 4], r[j * 4 + 1], r[j * 4 + 2], r[j * 4 + 3]) for j in range(self._n)]

    def positions_np(self):
        import numpy as np
        _lib.movy_char_positions(self._p, self._pos)
        return np.ctypeslib.as_array(self._pos).reshape(self._n, 3).copy()

    def rotations_np(self):
        import numpy as np
        _lib.movy_char_rotations(self._p, self._rot)
        return np.ctypeslib.as_array(self._rot).reshape(self._n, 4).copy()

    def root(self):
        """(x, z, yaw) on the ground (Unreal: (x, y, yaw))"""
        out = (C.c_float * 3)(); _lib.movy_char_root(self._p, out); return tuple(out)

    def contacts(self):
        """feet on the ground 0..1: left heel, left ball, right heel, right ball"""
        out = (C.c_float * 4)(); _lib.movy_char_contacts(self._p, out); return tuple(out)

    @property
    def speed(self):
        return _lib.movy_char_speed(self._p)

    @property
    def style(self):
        """the movement style (0: the base motion); set it to an index from Database.add_style"""
        return _lib.movy_char_get_style(self._p)

    @style.setter
    def style(self, i):
        _lib.movy_char_set_style(self._p, i)

    @property
    def state(self):
        return _lib.movy_char_state(self._p)

    def close(self):
        if getattr(self, "_p", None):
            _lib.movy_char_free(self._p); self._p = None

    def __del__(self):
        self.close()
