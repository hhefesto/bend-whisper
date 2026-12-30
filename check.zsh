#!/usr/bin/env zsh
# check.zsh: `bend PROOF.bend --verdict` (the laws, rechecked by the BendTT kernel) and
# `bend FILE --check-only` on every module and test, a process each, all at once (they are independent).
# A line each. A module passes when bend says ALL PROOFS CHECK, or when all it says is which defs rely
# on @unsafe or foreign code (the parallel loops and the file reader: Par.bend, Model.fork,
# bend-ml-binary-read). The files of the laws (PROOF with LAWS, Wav, Bpe, Tree, Round) must pass clean.
# Exits 0 only when every file passes.
#   BEND  the bend to run (default: bend on PATH)    T  seconds a run may take (default 900)
#   P     runs at once (default: the cores)
emulate -L zsh
set -u
here=${0:A:h}
clean=(PROOF.bend Wav.bend Bpe.bend Tree.bend Round.bend Tokens.bend Greedy.bend Kernel.bend F16.bend)
if [[ ${1:-} == --one ]]; then
  f=$2; mode=--check-only; [[ $f == PROOF.bend ]] && mode=--verdict
  s=$SECONDS
  out=$(cd $here && timeout ${T:-900} ${=BEND:-bend} $f $mode 2>&1)
  lines=("${(@f)out}")
  if [[ ${lines[1]:-} == "ALL PROOFS CHECK" ]]; then
    print -r -- "$f: ALL PROOFS CHECK ($mode, $(( SECONDS - s )) s)"
  else
    rest=(${lines:#SOME PROOFS FAIL}); rest=(${rest:#Error: <-> defs rely on unsafe or foreign code:}); rest=(${rest:#defs that depend on *})
    n=${${(M)lines:#Error: <-> defs rely on unsafe or foreign code:}[1]:-}
    if (( ${#rest} == 0 )) && [[ -n $n ]] && (( ! ${clean[(Ie)$f]} )); then
      print -r -- "$f: checks; ${${n#Error: }%:} ($mode, $(( SECONDS - s )) s)"
    else
      print -r -- "$f: FAILS: ${rest[1]:-${lines[1]:-no output}} ${rest[2]:-}"
    fi
  fi
  exit 0
fi
files=($clean Par.bend MatVec.bend Mel.bend Audio.bend Ggml.bend Model.bend Encoder.bend Decoder.bend Whisper.bend
  Segments.bend Main.bend ${(f)"$(cd $here && print -l test/*.bend)"})
log=$(mktemp)
print -l -- $files | xargs -P ${P:-$(nproc)} -I{} zsh $0 --one {} | tee $log
n=$(grep -c -e ': ALL PROOFS CHECK' -e ': checks; ' $log)
print "$n of ${#files} files pass"
rm -f $log
(( n == ${#files} ))
