# bend-whisper's laws: what is exact. PROOF.bend proves each (`bend PROOF.bend --verdict`), and
# mutants.txt holds a false variant of each that the checker refuses.
#
# Everything else this library claims is measured against whisper.cpp (README.md, "Measured"), never
# called a law: the mel spectrogram, the logits, the tokens.
import Base
import hhefesto-squares@1.0.0.0/bend-squares/Free.bend as R
import hhefesto-squares@1.0.0.0/bend-squares/Galois.bend as K
import ./Wav.bend as W
import ./Bpe.bend as Bp
import ./Tree.bend as T
import ./Round.bend as Rd

# 1. A WAV file read back is the sound it was written from, whenever the rate and the data's size take
# four bytes each (W.over is what does not fit)
law wav.round:
  for +rate: Nat
  for +ws: List<&2, Nat>
  for fr: {W.over(W.le(rate)) == 0n : Nat}
  for fs: {W.over(W.le(W.size(ws))) == 0n : Nat}
  {W.decode(W.encode(W.Pcm{rate, ws})) == Some{W.Pcm{rate, ws}} : Maybe<&2, W.Pcm>}

# 2. The tokens of a text decode to the text: for every vocabulary and every byte type whose equality
# is sound; and for Nat bytes with nothing assumed
law bpe.round:
  for ~B: Data
  for ~eq: B -> B -> Bool
  for ~code: B -> Nat
  for ~sound: @a: B -> @b: B -> {True{} == eq(a, b) : Bool} -> {a == b : B}
  for +v: List<&2, List<&2, B>>
  for +bs: List<&2, B>
  for +ids: List<&2, Nat>
  for e: {Bp.encode(~B, ~eq, ~code, v, bs) == Some{ids} : Maybe<&2, List<&2, Nat>>}
  {Bp.decode(~B, v, ids) == bs : List<&2, B>}

law bpe.round.nat:
  for +v: List<&2, List<&2, Nat>>
  for +bs: List<&2, Nat>
  for +ids: List<&2, Nat>
  for e: {Bp.encode(~Nat, ~Nat.is_eq, ~(c => c), v, bs) == Some{ids} : Maybe<&2, List<&2, Nat>>}
  {Bp.decode(~Nat, v, ids) == bs : List<&2, Nat>}

# decoding is a homomorphism: the tokens of two texts, one after the other, decode to the two texts,
# one after the other
law bpe.app:
  for ~B: Data
  for +v: List<&2, List<&2, B>>
  for +xs: List<&2, Nat>
  for +ys: List<&2, Nat>
  {Bp.decode(~B, v, List.append(&2, Nat, xs, ys)) == List.append(&2, B, Bp.decode(~B, v, xs), Bp.decode(~B, v, ys)) : List<&2, B>}

# 3. Pieces. A fold by halves (the two halves at once) is the fold in order: bend-squares' Free.ext,
# the unique homomorphism from lists of pieces into a monoid that extends the function of one piece
law tree.ext:
  for ~A: Data
  for ~M: Data
  for ~op: M -> M -> M
  for ~e: M
  for ~f: A -> M
  for ~assoc: @a: M -> @b: M -> @c: M -> {op(op(a, b), c) == op(a, op(b, c)) : M}
  for ~lu: @a: M -> {op(e, a) == a : M}
  for +d: Nat
  for +xs: List<&2, A>
  {T.fold(~A, ~M, ~op, ~e, ~f, d, xs) == R.ext(~A, ~M, ~op, ~e, ~f, xs) : M}

# so decoding piece by piece is a homomorphism: pieces one after the other (a sound, a silence, a
# sound) give their lists (segments, tokens, bytes) one after the other, at every depth of the tree
law pieces.app:
  for ~A: Data
  for ~S: Data
  for ~f: A -> List<&2, S>
  for +d: Nat
  for +ps: List<&2, A>
  for +qs: List<&2, A>
  {T.fold(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, d, List.append(&2, A, ps, qs)) == List.append(&2, S, T.fold(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, d, ps), T.fold(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, d, qs)) : List<&2, S>}

# 4. The round trip as an adjunction (bend-squares' Galois.bend), for every stt and tts, given RT (what
# is said is what is heard): tts -| stt between texts under equality and sounds under what is heard ...
law speech.l:
  for ~A: Data
  for ~T: Data
  for ~stt: A -> T
  for ~tts: T -> A
  for ~rt: Rd.RT(~A, ~T, ~stt, ~tts)
  K.HomL(~T, ~A, ~(a => b => Rd.Same(~T, a, b)), ~(a => b => Rd.Heard(~A, ~T, ~stt, a, b)), ~tts, ~stt)

law speech.r:
  for ~A: Data
  for ~T: Data
  for ~stt: A -> T
  for ~tts: T -> A
  for ~rt: Rd.RT(~A, ~T, ~stt, ~tts)
  K.HomR(~T, ~A, ~(a => b => Rd.Same(~T, a, b)), ~(a => b => Rd.Heard(~A, ~T, ~stt, a, b)), ~tts, ~stt)

# ... and stt -| tts: the two preorders are equivalent
law hearing.l:
  for ~A: Data
  for ~T: Data
  for ~stt: A -> T
  for ~tts: T -> A
  for ~rt: Rd.RT(~A, ~T, ~stt, ~tts)
  K.HomL(~A, ~T, ~(a => b => Rd.Heard(~A, ~T, ~stt, a, b)), ~(a => b => Rd.Same(~T, a, b)), ~stt, ~tts)

law hearing.r:
  for ~A: Data
  for ~T: Data
  for ~stt: A -> T
  for ~tts: T -> A
  for ~rt: Rd.RT(~A, ~T, ~stt, ~tts)
  K.HomR(~A, ~T, ~(a => b => Rd.Heard(~A, ~T, ~stt, a, b)), ~(a => b => Rd.Same(~T, a, b)), ~stt, ~tts)

# RT is a hypothesis, and homophones refute it: two texts said the same are one text under RT, whatever
# stt is
law homophones:
  for ~A: Data
  for ~T: Data
  for ~stt: A -> T
  for ~tts: T -> A
  for ~rt: Rd.RT(~A, ~T, ~stt, ~tts)
  for +x: T
  for +y: T
  for same: {tts(x) == tts(y) : A}
  {x == y : T}

# a model of RT (every symbol said twice, every other sample heard), where what is heard and said again
# is not the sound: the counit is no identity
law say.rt:
  Rd.RT(~List<&2, Nat>, ~List<&2, Nat>, ~Rd.hear, ~Rd.say)

law say.lost:
  for e: {Rd.say(Rd.hear([1n, 2n])) == [1n, 2n] : List<&2, Nat>}
  Empty
