// Movy in C++:  g++ -std=c++17 -O2 example.cpp ../../c/movy.c -o example && ./example ../../../models/Movy-Moves.gguf
#include <cstdio>
#include "movy.hpp"

int main(int argc, char **argv) {
  try {
    movy::Database db(argc > 1 ? argv[1] : "models/Movy-Moves.gguf");
    movy::Character hero(db);
    const int head = db.joint("Head");
    // a movement style, if the style files are next to the database (models/styles/)
    std::string dbPath = argc > 1 ? argv[1] : "models/Movy-Moves.gguf", dir = dbPath.substr(0, dbPath.find_last_of('/') + 1);
    try { const int old = db.addStyle(dir + "styles/Old.gguf"); std::printf("style %d: %s (%s)\n", old, db.styleName(old).c_str(), db.styleDescription(old).c_str()); } catch (const std::exception &e) { std::printf("%s\n", e.what()); }
    for (int frame = 0; frame < 5 * 60; frame++) {
      movy::Input in;
      in.move = {0, 1};
      in.gait = frame < 120 ? MOVY_WALK : MOVY_JOG;
      in.jump = frame == 200;
      if (frame == 4 * 60 && db.styleCount() > 1) hero.setStyle(1); // the last second as an old man
      hero.update(in, 1.0f / 60);
      if (frame % 60 == 59) {
        auto r = hero.root(); auto h = hero.position(head); auto q = hero.rotation(head);
        std::printf("t=%.0fs root (%.2f, %.2f) speed %.2f m/s head (%.2f, %.2f, %.2f) head rot (%.2f %.2f %.2f %.2f)\n",
                    (frame + 1) / 60.0, r[0], r[1], hero.speed(), h[0], h[1], h[2], q[0], q[1], q[2], q[3]);
      }
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
