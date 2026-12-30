# Segments: a long sound cut at its silences, and the pieces decoded at once.
#
# Whisper.transcribe's windows cannot be parallel (each starts where the one before ended, and is
# conditioned on its text). So the sound is cut first, where it is quietest, into pieces of at most
# `max` seconds, and each piece is transcribed as a sound of its own: its own spectrogram, its own
# windows, no text before it. The pieces are independent, so they are decoded at once, by halves
# (Tree.fold's shape), and their segments, moved to the piece's place in time, are put one after the
# other. LAWS.bend's tree.ext and pieces.app are the laws of that shape: the halves at once give what
# the pieces in order give, and pieces one after the other give their segments one after the other.
#
# `run` is Tree.fold with the model's weights and the samples handed to every leaf: a template's
# function is closed, so the weights cannot be inside Tree.fold's f, and `run` is its twin, written with
# shared handles (Model.fork and a shared array of samples, @unsafe; nothing writes through them: a
# piece copies its samples and only reads the weights). test/pieces.sh checks the twin: the pieces at
# once print what the pieces in order print.
#
# What is lost against the windows in order: a piece's first window is not conditioned on the text
# before it, and a sound with no silence in `max` seconds is cut where it is least loud, in a word
# perhaps. What is gained is measured in README.md.
import Base
import ./Kernel.bend as K
import ./Par.bend as Par
import ./Audio.bend as A
import ./Model.bend as M
import ./Greedy.bend as Gr
import ./Whisper.bend as W

# a piece: n samples from sample off
type Piece is Data:
  Piece{off: Nat, n: Nat}

# ---- how loud: the energy of each block of 320 samples (20 ms)

def sq(+x: F32) -> F32:
  (x * x : F32)

def en.go(n: Nat, +i: U32, acc: F32, r: Array<F32> & F32) -> Array<F32> & F32:
  match n r:
    case 0n Tuple{a, x}:
      (a, acc)
    case 1n+p Tuple{a, x}:
      en.go(p, (i + 1 : U32), (acc + sq(x) : F32), Array.get(F32, a, (i + 1 : U32)))

def en.leaf.go(k: Nat, +b: U32, y: Array<F32>, r: Array<F32> & F32) -> Array<F32>:
  match k r:
    case 0n Tuple{pcm, e}:
      y
    case 1n+p Tuple{pcm, e}:
      en.leaf.go(p, (b + 1 : U32), Array.set(F32, y, b, e), en.go(320n, (320 * (b + 1 : U32) : U32), 0.0, Array.get(F32, pcm, (320 * (b + 1 : U32) : U32))))

# blocks [b0, b0 + k) of the samples, into y
def en.leaf(pcm: Array<F32>, +b0: U32, k: Nat, y: Array<F32>) -> Array<F32>:
  en.leaf.go(k, b0, y, en.go(320n, (320 * b0 : U32), 0.0, Array.get(F32, pcm, (320 * b0 : U32))))

# the samples back, and the energies of their nb whole blocks (the blocks in parallel)
def energy(+nb: Nat, pcm: Array<F32>) -> Array<F32> & Array<F32>:
  Par.run(~Array<F32>, ~(s => i0 => k => y => en.leaf(s, i0, k, y)), Par.depth(nb, 256n), nb, pcm, K.zeros(nb))

# ---- where to cut: the start of the quietest stretch of w blocks among cnt stretches from block lo

type Q is Data:
  Q{best: F32, at: U32}

def q.up(q: Q, +j: U32, +s: F32) -> Q:
  match q:
    case Q{+best, +at}:
      Bool.pick(Q, F32.is_lt(s, best), Q{s, j}, Q{best, at})

type QR is Type:
  QR{e: Array<F32>, at: U32}

def q.at(q: Q) -> U32:
  match q:
    case Q{best, at}:
      at

def quiet.go(cnt: Nat, +j: U32, +w: Nat, q: Q, r: Array<F32> & F32) -> QR:
  match cnt r:
    case 0n Tuple{e, s}:
      QR{e, q.at(q)}
    case 1n+p Tuple{e, s}:
      quiet.go(p, (j + 1 : U32), w, q.up(q, j, s), K.sum(w, (j + 1 : U32), e))

def quiet(+lo: U32, cnt: Nat, +w: Nat, e: Array<F32>) -> QR:
  quiet.go(cnt, lo, w, Q{F32.div(1.0, 0.0), lo}, K.sum(w, lo, e))

# the cuts, as blocks: while more than mx blocks are left after the last cut, the next cut is the
# middle of the quietest stretch of w blocks that begins in the second half of the mx blocks after it
# (each cut is found from the one before: a chain, not parallel; it reads a few hundred numbers)
def cuts.go(fuel: Nat, live: Bool, +nb: U32, +mx: U32, +w: Nat, acc: List<&2, U32>, r: QR) -> List<&2, U32>:
  match fuel live r:
    case 1n+f True{} QR{e, +at}:
      cuts.go(f, U32.is_lt(mx, (nb - (at + U32.from_nat(Nat.div(w, 2n)) : U32) : U32)), nb, mx, w, (at + U32.from_nat(Nat.div(w, 2n)) : U32) <> acc, quiet(((at + U32.from_nat(Nat.div(w, 2n)) : U32) + (mx / 2 : U32) : U32), Nat.sub(U32.to_nat((mx / 2 : U32)), w), w, e))
    case _ _ _:
      List.reverse(&2, U32, acc)

def cuts(+nb: U32, +mx: U32, +w: Nat, e: Array<F32>) -> List<&2, U32>:
  cuts.go(U32.to_nat(nb), U32.is_lt(mx, nb), nb, mx, w, [], quiet((mx / 2 : U32), Nat.sub(U32.to_nat((mx / 2 : U32)), w), w, e))

# the pieces between the cuts: from sample `from`, n samples in all
def between(cs: List<&2, U32>, +from: Nat, +n: Nat) -> List<&2, Piece>:
  match cs:
    case Nil{}:
      [Piece{from, Nat.sub(n, from)}]
    case +c <> t:
      Piece{from, Nat.sub(Nat.mul(320n, U32.to_nat(c)), from)} <> between(t, Nat.mul(320n, U32.to_nat(c)), n)

type Cut is Type:
  Cut{pcm: Array<F32>, pieces: List<&2, Piece>}

def pieces.at(+n: Nat, +max: Nat, r: Array<F32> & Array<F32>) -> Cut:
  (pcm, e) = r
  Cut{pcm, between(cuts(U32.from_nat(Nat.div(n, 320n)), U32.from_nat(Nat.mul(50n, max)), 20n, e), 0n, n)}

# the pieces of n samples at 16 kHz, each at most `max` seconds (2 or more) and at least half of that
# but the last; the samples are handed back
def pieces(+n: Nat, +max: Nat, pcm: Array<F32>) -> Cut:
  pieces.at(n, max, energy(Nat.div(n, 320n), pcm))

# ---- a piece's segments, at its place in time (10 ms units: 160 samples)

def shift(+d: U32, xs: List<&2, Gr.Seg>) -> List<&2, Gr.Seg>:
  match xs:
    case Nil{}:
      []
    case Gr.Seg{t0, t1, toks} <> t:
      Gr.Seg{(t0 + d : U32), (t1 + d : U32), toks} <> shift(d, t)

def segs.of(r: M.Model & List<&2, Gr.Seg>) -> List<&2, Gr.Seg>:
  (m, segs) = r
  segs

def piece(m: M.Model, +lang: U32, pcm: Array<F32>, p: Piece) -> List<&2, Gr.Seg>:
  match p:
    case Piece{+off, +n}:
      shift(U32.from_nat(Nat.div(off, 160n)), segs.of(W.transcribe(m, lang, [], A.Signal{16000, n, K.slice(n, U32.from_nat(off), pcm)})))

# ---- the pieces at once

# the pieces in order, each with a handle of its own to the weights (Model.fork)
@unsafe
def seq(m: M.Model, +lang: U32, +pcm: Array<F32>, ps: List<&2, Piece>) -> List<&2, Gr.Seg>:
  match ps:
    case Nil{}:
      []
    case p <> t:
      seq.at(M.fork(m), lang, pcm, p, t)

@unsafe
def seq.at(mm: M.Model & M.Model, +lang: U32, +pcm: Array<F32>, p: Piece, t: List<&2, Piece>) -> List<&2, Gr.Seg>:
  (m1, m2) = mm
  List.append(&2, Gr.Seg, piece(m1, lang, pcm, p), seq(m2, lang, pcm, t))

# Tree.fold(~Piece, ~List<Seg>, ~append, ~[], ~(piece of the model and the samples), d, ps)
@unsafe
def run(+d: Nat, m: M.Model, +lang: U32, +pcm: Array<F32>, +ps: List<&2, Piece>) -> List<&2, Gr.Seg>:
  match d:
    case 0n:
      seq(m, lang, pcm, ps)
    case 1n+p:
      run.at(p, M.fork(m), lang, pcm, ps)

@unsafe
def run.at(+p: Nat, mm: M.Model & M.Model, +lang: U32, +pcm: Array<F32>, +ps: List<&2, Piece>) -> List<&2, Gr.Seg>:
  (m1, m2) = mm
  a b = run(p, m1, lang, pcm, List.take(&2, Piece, ps, Nat.div(List.length(&2, Piece, ps), 2n))) run(p, m2, lang, pcm, List.drop(&2, Piece, ps, Nat.div(List.length(&2, Piece, ps), 2n)))
  List.append(&2, Gr.Seg, a, b)

# how deep a tree of k pieces is: one piece a leaf
def deep.go(fuel: Nat, +k: Nat, +d: Nat) -> Nat:
  match fuel:
    case 0n:
      d
    case 1n+f:
      Bool.pick(Nat, Nat.is_le(k, 1n), d, deep.go(f, Nat.div(Nat.add(k, 1n), 2n), 1n+d))

def deep(+k: Nat) -> Nat:
  deep.go(24n, k, 0n)

@unsafe
def tr.at(mm: M.Model & M.Model, +lang: U32, +par: Bool, +pcm: Array<F32>, +ps: List<&2, Piece>) -> M.Model & List<&2, Gr.Seg>:
  (m1, m2) = mm
  (m1, run(Bool.pick(Nat, par, deep(List.length(&2, Piece, ps)), 0n), m2, lang, pcm, ps))

@unsafe
def tr.cut(m: M.Model, +lang: U32, +par: Bool, c: Cut) -> M.Model & List<&2, Gr.Seg>:
  match c:
    case Cut{pcm, pieces}:
      tr.at(M.fork(m), lang, par, pcm, pieces)

# the segments of a 16 kHz signal cut in pieces of at most `max` seconds; par: the pieces at once, or
# one after the other (the same segments)
@unsafe
def transcribe(m: M.Model, +lang: U32, +max: Nat, +par: Bool, a: A.Signal) -> M.Model & List<&2, Gr.Seg>:
  match a:
    case A.Signal{rate, +n, pcm}:
      tr.cut(m, lang, par, pieces(n, max, pcm))
