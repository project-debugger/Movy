#!/usr/bin/env bash
# Runs every binding's example / tests whose toolchain is installed, and prints a summary.
#   runtime/bindings/test_all.sh            (from anywhere; needs a C compiler)
set -u
here="$(cd "$(dirname "$0")" && pwd)"; core="$here/../c"; db="$here/../../models/Movy-Moves.gguf"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
declare -a rows; fails=0
run() { # name, check-tool, command...
  local name="$1" tool="$2"; shift 2
  if ! command -v "$tool" > /dev/null 2>&1; then rows+=("$(printf '%-8s skipped (no %s)' "$name" "$tool")"); return; fi
  if out="$("$@" 2>&1)"; then rows+=("$(printf '%-8s passed' "$name")")
  else rows+=("$(printf '%-8s FAILED' "$name")"); fails=$((fails + 1)); printf '%s\n' "--- $name ---" "$out" | tail -20; fi
}
(cd "$core" && make -s libmovy.so > /dev/null) || { echo "could not build runtime/c"; exit 1; }
export LD_LIBRARY_PATH="$core${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" DYLD_LIBRARY_PATH="$core" MOVY_LIB="$core/libmovy.so"
run C        cc      sh -c "cc -O2 '$core/tests/test_movy.c' '$core/movy.c' -lm -o '$tmp/t' && MOVY_FAST=1 '$tmp/t' '$db'"
run C++      c++     sh -c "cc -O2 -c '$core/movy.c' -o '$tmp/m.o' && c++ -std=c++17 -O2 '$here/cpp/example.cpp' '$tmp/m.o' -o '$tmp/cpp' && '$tmp/cpp' '$db'"
run Rust     cargo   sh -c "cd '$here/rust' && cargo test --release -q"
run Python   python3 sh -c "cd '$here/python' && python3 test_movy.py"
run Go       go      sh -c "cd '$here/go' && go test ./..."
run Java     javac   sh -c "JH=\$(dirname \$(dirname \$(readlink -f \$(command -v javac)))) && cc -O2 -shared -fPIC -I\$JH/include -I\$JH/include/linux -I'$core' '$here/java/native/movy_jni.c' '$core/movy.c' -lm -o '$tmp/libmovyjni.so' && javac -d '$tmp/j' '$here/java/src/dev/movy/Movy.java' '$here/java/src/Example.java' && java -Dmovy.lib='$tmp/libmovyjni.so' -cp '$tmp/j' Example '$db' | grep -q 'all checks passed'"
run C#       dotnet  sh -c "cd '$here/csharp' && DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 dotnet run -c Release -- '$db' | grep -q 'all checks passed'"
run Ruby     ruby    sh -c "ruby '$here/ruby/movy.rb' '$db' | grep -q 'all checks passed'"
run PHP      php     sh -c "php -d ffi.enable=1 '$here/php/movy.php' '$db' | grep -q 'all checks passed'"
run Lua      luajit  sh -c "luajit '$here/lua/example.lua' '$db' | grep -q 'all checks passed'"
run Zig      zig     sh -c "cd '$here/zig' && zig run example.zig ../../c/movy.c -I../../c -lc 2>&1 | grep -q 'all checks passed'"
printf '%s\n' "${rows[@]}"
exit $fails
