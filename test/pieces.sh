#!/usr/bin/env bash
# test/pieces.sh WHISPER MODEL.bin OUTDIR SECONDS WAV:LANG...
# The pieces (Segments.bend) of every WAV, cut at most SECONDS long, three ways:
#   1. `pieces` (at once) against `pieces-seq` (one after the other): the same output, byte for byte;
#   2. each piece cut out with sox as a WAV of its own, through test/gate.sh: whisper.cpp's tokens;
#   3. the pieces' tokens of 1 against the tokens of 2 put one after the other: the same.
# Exits 1 on any difference.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ours=${1:?usage: pieces.sh WHISPER MODEL.bin OUTDIR SECONDS WAV:LANG...}; model=$2; out=$3; max=$4; shift 4
threads=${THREADS:-6}
mkdir -p "$out"
bad=0
for item in "$@"; do
  wav=${item%%:*}; lang=${item##*:}; name=$(basename "$wav" .wav)
  "$ours" "$model" "$wav" "$lang" tokens pieces "$max" +RTS --threads "$threads" >"$out/$name.par.txt" 2>"$out/$name.par.log"
  "$ours" "$model" "$wav" "$lang" tokens pieces-seq "$max" +RTS --threads "$threads" >"$out/$name.seq.txt" 2>"$out/$name.seq.log"
  "$ours" "$model" "$wav" "$lang" cuts "$max" +RTS --threads "$threads" >"$out/$name.cuts" 2>/dev/null
  if cmp -s "$out/$name.par.txt" "$out/$name.seq.txt"; then one="at once = in order"; else one="AT ONCE DIFFERS FROM IN ORDER"; bad=1; fi
  i=0; items=()
  while read -r off n; do
    nix shell "${NIXPKGS:-github:NixOS/nixpkgs/23bf3288d87fd6d46b0f2ef6e7050b770839f5d6}#sox" -c sox "$wav" "$out/$name.p$i.wav" trim "${off}s" "${n}s"
    items+=("$out/$name.p$i.wav:$lang"); i=$((i + 1))
  done <"$out/$name.cuts"
  if THREADS=$threads bash "$here/gate.sh" "$ours" "$model" "$out/gate" "${items[@]}" >"$out/$name.gate.txt"; then two="each piece = whisper.cpp"; else two="A PIECE DIFFERS FROM whisper.cpp"; bad=1; fi
  : >"$out/$name.ref.ids"
  for j in $(seq 0 $((i - 1))); do cat "$out/gate/$name.p$j.ref.ids" >>"$out/$name.ref.ids"; done
  grep '^tokens:' "$out/$name.par.txt" | sed 's/^tokens: *//' >"$out/$name.ids" || true
  if cmp -s "$out/$name.ref.ids" "$out/$name.ids"; then three="pieces' tokens = whisper.cpp's, piece by piece"; else three="THE PIECES' TOKENS DIFFER"; bad=1; fi
  echo "$name ($lang): $i pieces, $(wc -w <"$out/$name.ids") tokens in $(wc -l <"$out/$name.ids") segments: $one; $two; $three"
done
exit $bad
