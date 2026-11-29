// Movy for Dart / Flutter (dart:ffi; package:ffi for allocation). Ship libmovy (runtime/c) with your app:
// Android jniLibs, iOS/macOS framework, Windows movy.dll, Linux libmovy.so.
//
//   final db = MovyDatabase('models/Movy-Moves.gguf');
//   final hero = MovyCharacter(db);
//   hero.update(moveX: 0, moveZ: 1, gait: MovyGait.jog, dt: 1 / 60);
//   hero.positions;   // Float32List, joints * (x, y, z)
import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';
import 'package:ffi/ffi.dart';

enum MovyGait { walk, jog, run, sprint, crouch }

final class _Input extends Struct {
  @Array(2) external Array<Float> move;
  @Array(2) external Array<Float> face;
  @Int32() external int gait;
  @Int32() external int jump;
  @Float() external double aimPitch;
}

final DynamicLibrary _lib = Platform.environment['MOVY_LIB'] != null
    ? DynamicLibrary.open(Platform.environment['MOVY_LIB']!)
    : Platform.isWindows ? DynamicLibrary.open('movy.dll')
    : Platform.isMacOS || Platform.isIOS ? DynamicLibrary.open('libmovy.dylib')
    : DynamicLibrary.open('libmovy.so');

final _dbLoad = _lib.lookupFunction<Pointer<Void> Function(Pointer<Utf8>), Pointer<Void> Function(Pointer<Utf8>)>('movy_db_load');
final _dbFree = _lib.lookupFunction<Void Function(Pointer<Void>), void Function(Pointer<Void>)>('movy_db_free');
final _lastError = _lib.lookupFunction<Pointer<Utf8> Function(), Pointer<Utf8> Function()>('movy_last_error');
final _jointCount = _lib.lookupFunction<Int32 Function(Pointer<Void>), int Function(Pointer<Void>)>('movy_joint_count');
final _jointFind = _lib.lookupFunction<Int32 Function(Pointer<Void>, Pointer<Utf8>), int Function(Pointer<Void>, Pointer<Utf8>)>('movy_joint_find');
final _charNew = _lib.lookupFunction<Pointer<Void> Function(Pointer<Void>, Float, Float, Float), Pointer<Void> Function(Pointer<Void>, double, double, double)>('movy_char_new');
final _charFree = _lib.lookupFunction<Void Function(Pointer<Void>), void Function(Pointer<Void>)>('movy_char_free');
final _charUpdate = _lib.lookupFunction<Void Function(Pointer<Void>, Pointer<_Input>, Float), void Function(Pointer<Void>, Pointer<_Input>, double)>('movy_char_update');
final _charPositions = _lib.lookupFunction<Void Function(Pointer<Void>, Pointer<Float>), void Function(Pointer<Void>, Pointer<Float>)>('movy_char_positions');
final _charRotations = _lib.lookupFunction<Void Function(Pointer<Void>, Pointer<Float>), void Function(Pointer<Void>, Pointer<Float>)>('movy_char_rotations');
final _charRoot = _lib.lookupFunction<Void Function(Pointer<Void>, Pointer<Float>), void Function(Pointer<Void>, Pointer<Float>)>('movy_char_root');
final _charSpeed = _lib.lookupFunction<Float Function(Pointer<Void>), double Function(Pointer<Void>)>('movy_char_speed');
final _addStyle = _lib.lookupFunction<Int32 Function(Pointer<Void>, Pointer<Utf8>), int Function(Pointer<Void>, Pointer<Utf8>)>('movy_db_add_style');
final _setStyle = _lib.lookupFunction<Int32 Function(Pointer<Void>, Int32), int Function(Pointer<Void>, int)>('movy_char_set_style');

class MovyDatabase {
  final Pointer<Void> ptr;
  late final int jointCount = _jointCount(ptr);
  MovyDatabase._(this.ptr);
  factory MovyDatabase(String path) {
    final p = path.toNativeUtf8();
    final db = _dbLoad(p);
    malloc.free(p);
    if (db == nullptr) throw StateError('movy: ${_lastError().toDartString()}');
    return MovyDatabase._(db);
  }
  int joint(String name) { final p = name.toNativeUtf8(); final j = _jointFind(ptr, p); malloc.free(p); return j; }
  /// adds a movement style (models/styles/<Style>.gguf, one of 100STYLE's 100); returns its index
  int addStyle(String path) { final p = path.toNativeUtf8(); final i = _addStyle(ptr, p); malloc.free(p); if (i < 0) throw StateError('movy: ${_lastError().toDartString()}'); return i; }
  void dispose() => _dbFree(ptr);
}

class MovyCharacter {
  final MovyDatabase db;
  final Pointer<Void> ptr;
  final Pointer<_Input> _in = calloc<_Input>();
  final Pointer<Float> _pos, _rot, _root = calloc<Float>(3);
  MovyCharacter(this.db, {double x = 0, double z = 0, double yaw = 0})
      : ptr = _charNew(db.ptr, x, z, yaw), _pos = calloc<Float>(db.jointCount * 3), _rot = calloc<Float>(db.jointCount * 4);

  void update({double moveX = 0, double moveZ = 0, MovyGait gait = MovyGait.walk, required double dt, double faceX = 0, double faceZ = 0, bool jump = false}) {
    final i = _in.ref;
    i.move[0] = moveX; i.move[1] = moveZ; i.face[0] = faceX; i.face[1] = faceZ; i.gait = gait.index; i.jump = jump ? 1 : 0; i.aimPitch = 0;
    _charUpdate(ptr, _in, dt);
  }
  /// joints * (x, y, z), world space (a view: copy it to keep it past the next update)
  Float32List get positions { _charPositions(ptr, _pos); return _pos.asTypedList(db.jointCount * 3); }
  /// joints * (x, y, z, w): the turn from the stand pose to now
  Float32List get rotations { _charRotations(ptr, _rot); return _rot.asTypedList(db.jointCount * 4); }
  List<double> get root { _charRoot(ptr, _root); return [_root[0], _root[1], _root[2]]; }
  double get speed => _charSpeed(ptr);
  /// moves in a style from MovyDatabase.addStyle (0: the base motion)
  set style(int i) => _setStyle(ptr, i);
  void dispose() { _charFree(ptr); calloc.free(_in); calloc.free(_pos); calloc.free(_rot); calloc.free(_root); }
}
