#!/usr/bin/env bash
# oracle/build.sh OUTDIR: builds the reference programs from nixpkgs' whisper.cpp.
#   mel     whisper.cpp's log_mel_spectrogram, cut from its source (lines found by their text)
#   logits  the decoder's logits after given tokens, through libwhisper's public API
#   tokenize  whisper_tokenize on every line of a text file
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: build.sh OUTDIR}
mkdir -p "$out"
src=$(nix build --no-link --print-out-paths nixpkgs#whisper-cpp.src)
lib=$(nix build --no-link --print-out-paths nixpkgs#whisper-cpp)
w=$src/src/whisper.cpp
a=$(grep -n '^#define SIN_COS_N_COUNT WHISPER_N_FFT' "$w" | cut -d: -f1)
b=$(grep -n '^// split text into tokens' "$w" | cut -d: -f1)
[ -n "$a" ] && [ -n "$b" ] || { echo "whisper.cpp: the mel code's marks moved" >&2; exit 1; }
{ cat "$here/mel_head.inc"; sed -n "${a},$((b - 1))p" "$w"; cat "$here/mel_main.inc"; } > "$out/mel.cpp"
nix shell nixpkgs#gcc -c g++ -std=c++17 -O2 -pthread -o "$out/mel" "$out/mel.cpp"
if [ -f "$here/logits.cpp" ]; then
  # libwhisper's ggml (its backends are loaded at run time, as whisper-cli does)
  g=$(dirname "$(nix shell nixpkgs#glibc.bin -c ldd "$lib/lib/libwhisper.so" | grep -o '/[^ ]*libggml\.so[^ ]*')")
  nix shell nixpkgs#gcc -c g++ -std=c++17 -O2 -I"$lib/include" -I"$src/ggml/include" -o "$out/logits" "$here/logits.cpp" \
    -L"$lib/lib" -lwhisper -L"$g" -lggml -lggml-base -Wl,-rpath,"$lib/lib" -Wl,-rpath,"$g"
fi
if [ -f "$here/tokenize.cpp" ]; then
  nix shell nixpkgs#gcc -c g++ -std=c++17 -O2 -I"$lib/include" -I"$src/ggml/include" -o "$out/tokenize" "$here/tokenize.cpp" \
    -L"$lib/lib" -lwhisper -L"$g" -lggml -lggml-base -Wl,-rpath,"$lib/lib" -Wl,-rpath,"$g"
fi
echo "built in $out"
