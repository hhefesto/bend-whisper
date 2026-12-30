#!/usr/bin/env bash
# test/gate.sh WHISPER MODEL.bin OUTDIR WAV:LANG...
# The gate: for every WAV, the token ids of whisper.cpp's whisper-cli (greedy, one decoder, no
# temperature fallback: -bs 1 -bo 1 -nf) against the ids of WHISPER (this library's Main, built with
# `bend Main.bend -o`), segment by segment. Prints a line per WAV and exits 1 on any difference.
# Everything it decides is `cmp` of two lists of numbers; the work is whisper-cli's and WHISPER's.
#   THREADS    our threads (default 6)          CLI_FLAGS  more flags for whisper-cli (e.g. -nfa)
#   PROMPT     a text before the sound, given to both (--prompt / prompt)
set -euo pipefail
ours=${1:?usage: gate.sh WHISPER MODEL.bin OUTDIR WAV:LANG...}; model=$2; out=$3; shift 3
threads=${THREADS:-6}
# whisper.cpp 1.9.5: the nixpkgs revision the flake pins (NIXPKGS: another)
np=${NIXPKGS:-github:NixOS/nixpkgs/23bf3288d87fd6d46b0f2ef6e7050b770839f5d6}
cli=$(nix build --no-link --print-out-paths "$np#whisper-cpp")/bin/whisper-cli
mkdir -p "$out"
bad=0
for item in "$@"; do
  wav=${item%%:*}; lang=${item##*:}; name=$(basename "$wav" .wav)
  "$cli" -m "$model" -f "$wav" -l "$lang" -t 4 -bs 1 -bo 1 -nf ${CLI_FLAGS:-} ${PROMPT:+--prompt "$PROMPT"} -ojf -of "$out/$name.ref" >"$out/$name.ref.txt" 2>"$out/$name.ref.log"
  # a segment per line: its ids
  tr -d '\n\t' <"$out/$name.ref.json" | sed 's/"timestamps": {[^}]*}//g; s/"offsets": {[^}]*}//g; s/"text": "\([^"\\]\|\\.\)*"//g' \
    | grep -o '"tokens": \[[^]]*\]' | sed 's/"p": [0-9.e+-]*//g; s/"t_dtw": [0-9.e+-]*//g; s/[^0-9]\+/ /g; s/^ *//; s/ *$//' >"$out/$name.ref.ids"
  "$ours" "$model" "$wav" "$lang" tokens ${PROMPT:+prompt "$PROMPT"} +RTS --threads "$threads" >"$out/$name.txt" 2>"$out/$name.log"
  grep '^tokens:' "$out/$name.txt" | sed 's/^tokens: *//' >"$out/$name.ids" || true
  n=$(wc -w <"$out/$name.ref.ids")
  if cmp -s "$out/$name.ref.ids" "$out/$name.ids"; then
    echo "$name ($lang): $n tokens in $(wc -l <"$out/$name.ref.ids") segments, the same"
  else
    echo "$name ($lang): DIFFERENT (whisper.cpp $n tokens, ours $(wc -w <"$out/$name.ids"))"; bad=1
  fi
done
exit $bad
