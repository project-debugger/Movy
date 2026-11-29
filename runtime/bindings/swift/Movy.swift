// Movy for Swift (iOS, macOS, visionOS: SceneKit, RealityKit, Metal engines). Add runtime/c/movy.c to your target
// (or link libmovy) and this folder's module.modulemap to "Import Paths" (SWIFT_INCLUDE_PATHS), then:
//
//   let db = try MovyDatabase(path: Bundle.main.path(forResource: "Movy-Moves", ofType: "gguf")!)
//   let hero = MovyCharacter(db)
//   hero.update(move: SIMD2(0, 1), gait: .jog, dt: 1.0 / 60)
//   hero.positions   // [SIMD3<Float>], world space (glTF / SceneKit / RealityKit axes)
import CMovy
import simd

public enum MovyGait: Int32 { case walk = 0, jog, run, sprint, crouch }

public struct MovyError: Error, CustomStringConvertible { public let description: String }

public final class MovyDatabase {
    let ptr: OpaquePointer
    public let jointCount: Int
    public init(path: String) throws {
        guard let p = movy_db_load(path) else { throw MovyError(description: "movy: " + String(cString: movy_last_error())) }
        ptr = p; jointCount = Int(movy_joint_count(p))
    }
    deinit { movy_db_free(ptr) }
    public func joint(_ name: String) -> Int? { let j = movy_joint_find(ptr, name); return j < 0 ? nil : Int(j) }
    public func jointName(_ j: Int) -> String { String(cString: movy_joint_name(ptr, Int32(j))) }
    /// adds a movement style (models/styles/<Style>.gguf, one of 100STYLE's 100); returns its index
    public func addStyle(path: String) throws -> Int {
        let i = movy_db_add_style(ptr, path)
        if i < 0 { throw MovyError(description: "movy: " + String(cString: movy_last_error())) }
        return Int(i)
    }
    public func styleName(_ i: Int) -> String { movy_style_name(ptr, Int32(i)).map { String(cString: $0) } ?? "" }
}

public final class MovyCharacter {
    let ptr: OpaquePointer
    let db: MovyDatabase // keeps the database alive
    public private(set) var positions: [SIMD3<Float>]
    public private(set) var rotations: [simd_quatf]
    private var pbuf: [Float], rbuf: [Float]

    public init(_ db: MovyDatabase, x: Float = 0, z: Float = 0, yaw: Float = 0) {
        self.db = db; ptr = movy_char_new(db.ptr, x, z, yaw)! // (fails only out of memory)
        pbuf = [Float](repeating: 0, count: db.jointCount * 3); rbuf = [Float](repeating: 0, count: db.jointCount * 4)
        positions = []; rotations = []
        refresh()
    }
    deinit { movy_char_free(ptr) }

    /// move: wanted travel on the ground (x, z), length 0...1; face: direction to keep facing (strafe)
    public func update(move: SIMD2<Float>, gait: MovyGait = .walk, dt: Float, face: SIMD2<Float> = .zero, jump: Bool = false) {
        var input = movy_input()
        input.move = (move.x, move.y); input.face = (face.x, face.y)
        input.gait = gait.rawValue; input.jump = jump ? 1 : 0; input.aim_pitch = 0
        movy_char_update(ptr, &input, dt)
        refresh()
    }
    public var root: (x: Float, z: Float, yaw: Float) { var r = [Float](repeating: 0, count: 3); movy_char_root(ptr, &r); return (r[0], r[1], r[2]) }
    public var speed: Float { movy_char_speed(ptr) }
    /// the movement style (0: the base motion; else an index from MovyDatabase.addStyle)
    public var style: Int { get { Int(movy_char_get_style(ptr)) } set { _ = movy_char_set_style(ptr, Int32(newValue)) } }

    private func refresh() {
        movy_char_positions(ptr, &pbuf); movy_char_rotations(ptr, &rbuf)
        let n = db.jointCount
        positions = (0..<n).map { SIMD3(pbuf[$0 * 3], pbuf[$0 * 3 + 1], pbuf[$0 * 3 + 2]) }
        rotations = (0..<n).map { simd_quatf(ix: rbuf[$0 * 4], iy: rbuf[$0 * 4 + 1], iz: rbuf[$0 * 4 + 2], r: rbuf[$0 * 4 + 3]) }
    }
}
