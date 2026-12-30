#!/usr/bin/env zsh
# check.zsh: `bend PROOF.bend --verdict` (the laws, rechecked by the BendTT kernel) and
# `bend FILE --check-only` on every module, a process each, all at once (they are independent). A line
# each; exits 0 only when every one says ALL PROOFS CHECK.
#   BEND  the bend to run (default: bend on PATH)    T  seconds a run may take (default 900)
#   P     runs at once (default: the cores)
emulate -L zsh
set -u
here=${0:A:h}
if [[ ${1:-} == --one ]]; then
  f=$2; mode=--check-only; [[ $f == PROOF.bend ]] && mode=--verdict
  s=$SECONDS
  out=$(cd $here && timeout ${T:-900} ${=BEND:-bend} $f $mode 2>&1)
  print -r -- "$f: ${${(f)out}[1]:-no output} ($mode, $(( SECONDS - s )) s)"
  exit 0
fi
files=(PROOF.bend LAWS.bend Wav.bend Bpe.bend Tree.bend Round.bend Tokens.bend Greedy.bend Kernel.bend F16.bend
  Par.bend MatVec.bend Mel.bend Audio.bend Ggml.bend Model.bend Encoder.bend Decoder.bend Whisper.bend
  Segments.bend Main.bend test/*.bend(N:t:s,^,test/,))
log=$(mktemp)
print -l -- $files | xargs -P ${P:-$(nproc)} -I{} zsh $0 --one {} | tee $log
n=$(grep -c ': ALL PROOFS CHECK' $log)
print "$n of ${#files} files: ALL PROOFS CHECK"
rm -f $log
(( n == ${#files} ))
