# Bpe: Whisper's text tokens, each way.
#
# A vocabulary is a list of byte strings; a token's id is its place in it. `decode` is the tokens' bytes
# one after the other. `encode` is whisper.cpp's `tokenize`: the text is cut into words (its regular
# expression, GPT-2's, on bytes) and each word into the longest tokens found from its left.
#
# The byte type B is a template, with its equality `eq` and its number `code` (U32 in the running code,
# Nat in the laws). What LAWS.bend proves of them:
#   bpe.round   encode(v, bs) = Some(ids) gives decode(v, ids) = bs, for every vocabulary, whenever eq
#               is sound (eq(a, b) true only when a is b): Nat's is proved (bpe.round.nat), U32's is a
#               primitive and is taken as sound;
#   bpe.app     decode(v, xs ++ ys) = decode(v, xs) ++ decode(v, ys).
# The round trip does not depend on how a step chooses its token: a step proposes one (`step`: the word's
# end, the longest token) and then takes the token's bytes off the text with `strip`, which answers None
# unless they are there. So `encode` answers None where no token fits (whisper.cpp logs the byte and
# skips it); with a multilingual vocabulary every byte is a token, and that never happens.
#
# That `encode` gives whisper.cpp's ids is measured (test/TokCmp.bend against whisper_tokenize).
import Base

# ---- decode

# the bytes of token id (none when the vocabulary has no such id)
def tok(~B: Data, v: List<&2, List<&2, B>>, id: Nat) -> List<&2, B>:
  Maybe.default(&2, List<&2, B>, List.get(&2, List<&2, B>, v, id), Nil{})

def decode(~B: Data, +v: List<&2, List<&2, B>>, ids: List<&2, Nat>) -> List<&2, B>:
  match ids:
    case Nil{}:
      Nil{}
    case id <> t:
      List.append(&2, B, tok(~B, v, id), decode(~B, v, t))

# ---- the bytes of p taken off the front of bs: None when they are not there

def strip(~B: Data, ~eq: B -> B -> Bool, p: List<&2, B>, bs: List<&2, B>) -> Maybe<&2, List<&2, B>>:
  match p:
    case Nil{}:
      Some{bs}
    case a <> p2:
      match bs:
        case Nil{}:
          None{}
        case b <> t:
          Bool.pick(Maybe<&2, List<&2, B>>, eq(a, b), strip(~B, ~eq, p2, t), None{})

# ---- words: whisper.cpp's pattern, one match at the front of the codes
#   's|'t|'re|'ve|'m|'ll|'d| ?[[:alpha:]]+| ?[[:digit:]]+| ?[^\s[:alpha:][:digit:]]+|\s+(?!\S)|\s+
# in the C locale: letters and digits are ASCII's, a byte over 127 is neither.

def within(+c: Nat, lo: Nat, hi: Nat) -> Bool:
  Bool.and(Nat.is_le(lo, c), Nat.is_le(c, hi))

# 0 white space, 1 a letter, 2 a digit, 3 anything else
def cls(+c: Nat) -> Nat:
  Bool.pick(Nat, Bool.or(within(c, 9n, 13n), Nat.is_eq(c, 32n)), 0n, Bool.pick(Nat, Bool.or(within(c, 65n, 90n), within(c, 97n, 122n)), 1n, Bool.pick(Nat, within(c, 48n, 57n), 2n, 3n)))

# how many codes of class k are at the front (ok: the one before was)
def run.go(cs: List<&2, Nat>, +k: Nat, ok: Bool, +acc: Nat) -> Nat:
  match cs:
    case Nil{}:
      Bool.pick(Nat, ok, acc, Nat.sub(acc, 1n))
    case c <> t:
      match ok:
        case False{}:
          Nat.sub(acc, 1n)
        case True{}:
          run.go(t, k, Nat.is_eq(cls(c), k), 1n+acc)

def run(+k: Nat, cs: List<&2, Nat>) -> Nat:
  run.go(cs, k, True{}, 0n)

# the code at i (a space where there is none)
def at(cs: List<&2, Nat>, i: Nat) -> Nat:
  Maybe.default(&2, Nat, List.get(&2, Nat, cs, i), 32n)

# 's 't 'm 'd: 2; 're 've 'll: 3; else 0
def contraction(+a: Nat, +b: Nat, +c: Nat) -> Nat:
  Bool.pick(Nat, Bool.and(Nat.is_eq(a, 39n), Bool.or(Bool.or(Nat.is_eq(b, 115n), Nat.is_eq(b, 116n)), Bool.or(Nat.is_eq(b, 109n), Nat.is_eq(b, 100n)))), 2n, Bool.pick(Nat, Bool.and(Nat.is_eq(a, 39n), Bool.or(Bool.and(Bool.or(Nat.is_eq(b, 114n), Nat.is_eq(b, 118n)), Nat.is_eq(c, 101n)), Bool.and(Nat.is_eq(b, 108n), Nat.is_eq(c, 108n)))), 3n, 0n))

# white space: all of it at the text's end, all but the last before a word, one alone
def ws(+n: Nat, +len: Nat) -> Nat:
  Bool.pick(Nat, Nat.is_eq(n, len), n, Bool.pick(Nat, Nat.is_le(2n, n), Nat.sub(n, 1n), 1n))

# a space and a run of class k1 (k1 not 0); else a run of class k0 (k0 not 0); else white space
def word.b(+k0: Nat, sp: Bool, +k1: Nat, +cs: List<&2, Nat>) -> Nat:
  Bool.pick(Nat, Bool.and(sp, Nat.is_lt(0n, k1)), 1n+run(k1, List.drop(&2, Nat, cs, 1n)), Bool.pick(Nat, Nat.is_lt(0n, k0), run(k0, cs), ws(run(0n, cs), List.length(&2, Nat, cs))))

def word.a(con: Nat, +cs: List<&2, Nat>) -> Nat:
  match con:
    case 0n:
      word.b(cls(at(cs, 0n)), Nat.is_eq(at(cs, 0n), 32n), cls(at(cs, 1n)), cs)
    case 1n+p:
      1n+p

# the length of the word at the front of the codes
def word(+cs: List<&2, Nat>) -> Nat:
  word.a(contraction(at(cs, 0n), at(cs, 1n), at(cs, 2n)), cs)

def codes(~B: Data, ~code: B -> Nat, bs: List<&2, B>) -> List<&2, Nat>:
  match bs:
    case Nil{}:
      Nil{}
    case b <> t:
      code(b) <> codes(~B, ~code, t)

# ---- the longest token at the front of bs, within w bytes

type Best is Data:
  Best{id: Nat, len: Nat}

def best.id(b: Best) -> Nat:
  match b:
    case Best{id, len}:
      id

def best.len(b: Best) -> Nat:
  match b:
    case Best{id, len}:
      len

# token i (len bytes; there: at the front of the text) against the best so far: the longer wins, the
# later of two as long (whisper.cpp's map from text to id holds the last)
def better(b: Best, +i: Nat, +len: Nat, +w: Nat, there: Bool) -> Best:
  match b:
    case Best{+id, +bl}:
      Bool.pick(Best, Bool.and(there, Bool.and(Nat.is_lt(0n, len), Bool.and(Nat.is_le(len, w), Nat.is_le(bl, len)))), Best{i, len}, Best{id, bl})

def pick.go(~B: Data, ~eq: B -> B -> Bool, v: List<&2, List<&2, B>>, +w: Nat, +bs: List<&2, B>, +i: Nat, b: Best) -> Best:
  match v:
    case Nil{}:
      b
    case +p <> t:
      pick.go(~B, ~eq, t, w, bs, 1n+i, better(b, i, List.length(&2, B, p), w, Maybe.is_some(&2, List<&2, B>, strip(~B, ~eq, p, bs))))

# ---- encode

# a step: the token it proposes, and how many bytes of the word are left after it
type Step is Data:
  Step{id: Nat, left: Nat}

def step.id(s: Step) -> Nat:
  match s:
    case Step{id, left}:
      id

def step.left(s: Step) -> Nat:
  match s:
    case Step{id, left}:
      left

def step.of(+w: Nat, b: Best) -> Step:
  match b:
    case Best{id, len}:
      Step{id, Nat.sub(w, len)}

def step.w(left: Nat, +cs: List<&2, Nat>) -> Nat:
  match left:
    case 0n:
      word(cs)
    case 1n+p:
      1n+p

def step.at(~B: Data, ~eq: B -> B -> Bool, +v: List<&2, List<&2, B>>, +w: Nat, +bs: List<&2, B>) -> Step:
  step.of(w, pick.go(~B, ~eq, v, w, bs, 0n, Best{0n, 0n}))

# left: the bytes left of the word begun (0: a new word begins at bs)
def step(~B: Data, ~eq: B -> B -> Bool, ~code: B -> Nat, +v: List<&2, List<&2, B>>, left: Nat, +bs: List<&2, B>) -> Step:
  step.at(~B, ~eq, v, step.w(left, codes(~B, ~code, bs)), bs)

def cons.m(id: Nat, m: Maybe<&2, List<&2, Nat>>) -> Maybe<&2, List<&2, Nat>>:
  match m:
    case None{}:
      None{}
    case Some{ids}:
      Some{id <> ids}

def enc(~B: Data, ~eq: B -> B -> Bool, ~code: B -> Nat, fuel: Nat, +v: List<&2, List<&2, B>>, +left: Nat, bs: List<&2, B>) -> Maybe<&2, List<&2, Nat>>:
  match fuel:
    case 0n:
      match bs:
        case Nil{}:
          Some{Nil{}}
        case b <> t:
          None{}
    case 1n+f:
      match bs:
        case Nil{}:
          Some{Nil{}}
        case +b <> +t:
          +s = step(~B, ~eq, ~code, v, left, b <> t)
          Maybe.bind(&2, List<&2, B>, List<&2, Nat>, strip(~B, ~eq, tok(~B, v, step.id(s)), b <> t), rest => cons.m(step.id(s), enc(~B, ~eq, ~code, f, v, step.left(s), rest)))

# the tokens of a text: None when some byte begins no token
def encode(~B: Data, ~eq: B -> B -> Bool, ~code: B -> Nat, +v: List<&2, List<&2, B>>, +bs: List<&2, B>) -> Maybe<&2, List<&2, Nat>>:
  enc(~B, ~eq, ~code, List.length(&2, B, bs), v, 0n, bs)
