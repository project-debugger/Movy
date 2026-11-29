// Movy for Kotlin (JVM and Android) uses the Java binding (runtime/bindings/java: dev.movy.Movy + native/movy_jni.c).
// Android: add movy_jni.c and runtime/c/movy.c to app/src/main/cpp/CMakeLists.txt as add_library(movyjni SHARED ...),
// put Movy-Moves.gguf in assets/ and copy it to filesDir on first run (or read the bytes: Movy.Database(bytes)).
import dev.movy.Movy

fun main(args: Array<String>) {
    Movy.Database(args.getOrElse(0) { "models/Movy-Moves.gguf" }).use { db ->
        Movy.Character(db).use { hero ->
            val input = Movy.Input()
            val head = db.joint("Head")
            for (frame in 0 until 6 * 60) {
                val t = frame / 60f
                input.moveX = if (t < 2) 0f else 1f; input.moveZ = if (t < 2) 1f else 0f
                input.gait = if (t < 3) Movy.WALK else Movy.JOG
                input.jump = frame == 240
                hero.update(input, 1f / 60)
                if (frame % 60 == 0) {
                    val (x, z, yaw) = hero.root()
                    println("t=${t.toInt()}s root ($x, $z) yaw $yaw  ${hero.speed()} m/s  head y ${hero.positions()[head * 3 + 1]}")
                }
            }
        }
    }
}
