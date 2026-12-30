# Wav: a canonical WAV file (PCM, 16 bits, one channel) as its bytes, each way, as a specification.
#
# A sound here is its sample rate and its 16-bit words (a sample s is the word s mod 65536, low byte
# first in the file). `encode` writes the 44-byte header every tool writes (RIFF, WAVE, a 16-byte fmt
# chunk, data) and then the words; `decode` reads such a file back: the rate, the data chunk's size, and
# that many bytes as words. Numbers and bytes are Nat, so that the round trip is a theorem (LAWS.bend's
# wav.round): decode(encode(p)) is p whenever the rate and the data's size fit in four bytes, and the
# file's bytes are below 256 when the words are below 65536 and the sizes fit (not stated as a law).
#
# This is the meaning of the format, not the reader the CLI runs: Audio.bend reads through ezaudio's
# parser (U32 arithmetic, any chunk order), and test/WavRound.bend compares the two on files this
# module writes. `decode` answers None on a file with other chunks before the data.
import Base

type Pcm is Data:
  Pcm{rate: Nat, words: List<&2, Nat>}

# ---- numbers in base 256

# 256 * q
def t256(q: Nat) -> Nat:
  match q:
    case 0n:
      0n
    case 1n+p:
      Nat.add(256n, t256(p))

# the number a quotient and a remainder by 256 stand for
def val(p: Nat & Nat) -> Nat:
  match p:
    case (q, r):
      Nat.add(r, t256(q))

# four bytes, low first, and what was left over them (0 when the number fits)
type B4 is Data:
  B4{a: Nat, b: Nat, c: Nat, d: Nat, over: Nat}

def le.d(a: Nat, b: Nat, c: Nat, p: Nat & Nat) -> B4:
  match p:
    case (q, r):
      B4{a, b, c, r, q}

def le.c(a: Nat, b: Nat, p: Nat & Nat) -> B4:
  match p:
    case (q, r):
      le.d(a, b, r, Nat.divmod(q, 256n))

def le.b(a: Nat, p: Nat & Nat) -> B4:
  match p:
    case (q, r):
      le.c(a, r, Nat.divmod(q, 256n))

def le.a(p: Nat & Nat) -> B4:
  match p:
    case (q, r):
      le.b(r, Nat.divmod(q, 256n))

# n in four bytes
def le(n: Nat) -> B4:
  le.a(Nat.divmod(n, 256n))

def over(x: B4) -> Nat:
  match x:
    case B4{a, b, c, d, over}:
      over

# the number four bytes and their leftover stand for
def val4(x: B4) -> Nat:
  match x:
    case B4{a, b, c, d, over}:
      Nat.add(a, t256(Nat.add(b, t256(Nat.add(c, t256(Nat.add(d, t256(over))))))))

# the number of four bytes
def num(a: Nat, b: Nat, c: Nat, d: Nat) -> Nat:
  val4(B4{a, b, c, d, 0n})

def num.of(x: B4) -> Nat:
  match x:
    case B4{a, b, c, d, over}:
      num(a, b, c, d)

# ---- the words

def word.put(p: Nat & Nat, rest: List<&2, Nat>) -> List<&2, Nat>:
  match p:
    case (q, r):
      r <> q <> rest

# each word as two bytes, low first
def flat(ws: List<&2, Nat>) -> List<&2, Nat>:
  match ws:
    case Nil{}:
      Nil{}
    case w <> t:
      word.put(Nat.divmod(w, 256n), flat(t))

# the bytes the words take
def size(ws: List<&2, Nat>) -> Nat:
  match ws:
    case Nil{}:
      0n
    case w <> t:
      2n+size(t)

def read.cons(w: Nat, m: Maybe<&2, List<&2, Nat>>) -> Maybe<&2, List<&2, Nat>>:
  match m:
    case None{}:
      None{}
    case Some{ws}:
      Some{w <> ws}

# k bytes of bs as words: None when k is odd or bs is shorter
def read(k: Nat, bs: List<&2, Nat>) -> Maybe<&2, List<&2, Nat>>:
  match k bs:
    case 0n _:
      Some{Nil{}}
    case 2n+j a <> b <> t:
      read.cons(val((b, a)), read(j, t))
    case _ _:
      None{}

# ---- the file

# the header's bytes around its four numbers, and the body
def frame(s: B4, r: B4, br: B4, d: B4, body: List<&2, Nat>) -> List<&2, Nat>:
  match s r br d:
    case B4{sa, sb, sc, sd, so} B4{ra, rb, rc, rd, ro} B4{ba, bb, bc, bd, bo} B4{da, db, dc, dd, dv}:
      82n <> 73n <> 70n <> 70n <> sa <> sb <> sc <> sd <> 87n <> 65n <> 86n <> 69n <> 102n <> 109n <> 116n <> 32n <> 16n <> 0n <> 0n <> 0n <> 1n <> 0n <> 1n <> 0n <> ra <> rb <> rc <> rd <> ba <> bb <> bc <> bd <> 2n <> 0n <> 16n <> 0n <> 100n <> 97n <> 116n <> 97n <> da <> db <> dc <> dd <> body

# the file of a sound: RIFF's size is 36 + the data's, the byte rate twice the rate
def encode(p: Pcm) -> List<&2, Nat>:
  match p:
    case Pcm{+rate, +words}:
      frame(le(36n+size(words)), le(rate), le(Nat.add(rate, rate)), le(size(words)), flat(words))

# a sound fits a file when its rate and its data's size take four bytes
def fits(p: Pcm) -> Bool:
  match p:
    case Pcm{rate, words}:
      Bool.and(Nat.is_eq(over(le(rate)), 0n), Nat.is_eq(over(le(size(words))), 0n))

# the bytes of `want` in front of bs, taken off
def tag(want: List<&2, Nat>, bs: List<&2, Nat>) -> Maybe<&2, List<&2, Nat>>:
  match want bs:
    case Nil{} bs:
      Some{bs}
    case w <> ws b <> t:
      Bool.pick(Maybe<&2, List<&2, Nat>>, Nat.is_eq(w, b), tag(ws, t), None{})
    case _ _:
      None{}

def fin(rate: Nat, m: Maybe<&2, List<&2, Nat>>) -> Maybe<&2, Pcm>:
  match m:
    case None{}:
      None{}
    case Some{ws}:
      Some{Pcm{rate, ws}}

# after "data": its size, then the words
def dec.d(rate: Nat, bs: List<&2, Nat>) -> Maybe<&2, Pcm>:
  match bs:
    case da <> db <> dc <> dd <> body:
      fin(rate, read(num(da, db, dc, dd), body))
    case _:
      None{}

# after the rate and the byte rate: 2 bytes a frame, 16 bits, "data"
def dec.c(rate: Nat, m: Maybe<&2, List<&2, Nat>>) -> Maybe<&2, Pcm>:
  match m:
    case None{}:
      None{}
    case Some{bs}:
      dec.d(rate, bs)

# after "WAVEfmt " 16, PCM, one channel: the rate, the byte rate (not read)
def dec.b(m: Maybe<&2, List<&2, Nat>>) -> Maybe<&2, Pcm>:
  match m:
    case Some{ra <> rb <> rc <> rd <> ba <> bb <> bc <> bd <> bs}:
      dec.c(num(ra, rb, rc, rd), tag([2n, 0n, 16n, 0n, 100n, 97n, 116n, 97n], bs))
    case _:
      None{}

# after "RIFF": its size (not read), then the fixed bytes
def dec.a(m: Maybe<&2, List<&2, Nat>>) -> Maybe<&2, Pcm>:
  match m:
    case Some{sa <> sb <> sc <> sd <> bs}:
      dec.b(tag([87n, 65n, 86n, 69n, 102n, 109n, 116n, 32n, 16n, 0n, 0n, 0n, 1n, 0n, 1n, 0n], bs))
    case _:
      None{}

# the sound of a file's bytes
def decode(bs: List<&2, Nat>) -> Maybe<&2, Pcm>:
  dec.a(tag([82n, 73n, 70n, 70n], bs))
