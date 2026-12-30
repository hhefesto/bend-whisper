# The proofs of LAWS.bend.
import Base
import bend-ml-nat-lemmas@0.1.2.0/main.bend as NL
import bend-ml-bpe-tokenizer@0.1.3.0/main.bend as BT
import hhefesto-squares@1.0.0.0/bend-squares/Order.bend as O
import hhefesto-squares@1.0.0.0/bend-squares/Free.bend as R
import hhefesto-squares@1.0.0.0/bend-squares/Galois.bend as K
import ./Wav.bend as W
import ./Bpe.bend as Bp
import ./Tree.bend as T
import ./Round.bend as Rd
import ./LAWS.bend as P

# ---- 1. WAV

# Base's division by 256 keeps n + (256 d + r): its run counts r up and m down, m + r = 255
def L.go.val(+n: Nat, +m: Nat, +d: Nat, +r: Nat, +h: {Nat.add(m, r) == 255n : Nat}) -> {W.val(Nat.divmod.go(n, m, d, r)) == Nat.add(n, W.val((d, r))) : Nat}:
  match n:
    case 0n:
      {==}
    case 1n+np:
      match m:
        case 0n:
          %Equal.sym(Nat, r, 255n, h) : {W.val(Nat.divmod.go(np, r, 1n+d, 0n)) == 1n+Nat.add(np, Nat.add(_, W.t256(d))) : Nat}
          Equal.trans(Nat, W.val(Nat.divmod.go(np, r, 1n+d, 0n)), Nat.add(np, 1n+Nat.add(255n, W.t256(d))), 1n+Nat.add(np, Nat.add(255n, W.t256(d))), L.go.val(np, r, 1n+d, 0n, Equal.trans(Nat, Nat.add(r, 0n), r, 255n, NL.add_zero(r), h)), Equal.sym(Nat, 1n+Nat.add(np, Nat.add(255n, W.t256(d))), Nat.add(np, 1n+Nat.add(255n, W.t256(d))), NL.add_succ(np, Nat.add(255n, W.t256(d)))))
        case 1n+mp:
          Equal.trans(Nat, W.val(Nat.divmod.go(np, mp, d, 1n+r)), Nat.add(np, 1n+Nat.add(r, W.t256(d))), 1n+Nat.add(np, Nat.add(r, W.t256(d))), L.go.val(np, mp, d, 1n+r, Equal.trans(Nat, Nat.add(mp, 1n+r), 1n+Nat.add(mp, r), 255n, Equal.sym(Nat, 1n+Nat.add(mp, r), Nat.add(mp, 1n+r), NL.add_succ(mp, r)), h)), Equal.sym(Nat, 1n+Nat.add(np, Nat.add(r, W.t256(d))), Nat.add(np, 1n+Nat.add(r, W.t256(d))), NL.add_succ(np, Nat.add(r, W.t256(d)))))

# a quotient and a remainder by 256 stand for the number divided
def L.dv(+n: Nat) -> {W.val(Nat.divmod(n, 256n)) == n : Nat}:
  Equal.trans(Nat, W.val(Nat.divmod.go(n, 255n, 0n, 0n)), Nat.add(n, 0n), n, L.go.val(n, 255n, 0n, 0n, {==}), NL.add_zero(n))

def L.vd(+n: Nat) -> {n == W.val(Nat.divmod(n, 256n)) : Nat}:
  Equal.sym(Nat, W.val(Nat.divmod(n, 256n)), n, L.dv(n))

def L.le.d(+a: Nat, +b: Nat, +c: Nat, p: Nat & Nat) -> {W.val4(W.le.d(a, b, c, p)) == Nat.add(a, W.t256(Nat.add(b, W.t256(Nat.add(c, W.t256(W.val(p))))))) : Nat}:
  match p:
    case (+q, +r):
      {==}

def L.le.c(+a: Nat, +b: Nat, p: Nat & Nat) -> {W.val4(W.le.c(a, b, p)) == Nat.add(a, W.t256(Nat.add(b, W.t256(W.val(p))))) : Nat}:
  match p:
    case (+q, +r):
      %L.dv(q) : {W.val4(W.le.d(a, b, r, Nat.divmod(q, 256n))) == Nat.add(a, W.t256(Nat.add(b, W.t256(Nat.add(r, W.t256(_)))))) : Nat}
      L.le.d(a, b, r, Nat.divmod(q, 256n))

def L.le.b(+a: Nat, p: Nat & Nat) -> {W.val4(W.le.b(a, p)) == Nat.add(a, W.t256(W.val(p))) : Nat}:
  match p:
    case (+q, +r):
      %L.dv(q) : {W.val4(W.le.c(a, r, Nat.divmod(q, 256n))) == Nat.add(a, W.t256(Nat.add(r, W.t256(_)))) : Nat}
      L.le.c(a, r, Nat.divmod(q, 256n))

def L.le.a(p: Nat & Nat) -> {W.val4(W.le.a(p)) == W.val(p) : Nat}:
  match p:
    case (+q, +r):
      %L.dv(q) : {W.val4(W.le.b(r, Nat.divmod(q, 256n))) == Nat.add(r, W.t256(_)) : Nat}
      L.le.b(r, Nat.divmod(q, 256n))

# four bytes and their leftover stand for the number
def L.le.val(+n: Nat) -> {W.val4(W.le(n)) == n : Nat}:
  %L.dv(n) : {W.val4(W.le.a(Nat.divmod(n, 256n))) == _ : Nat}
  L.le.a(Nat.divmod(n, 256n))

# with nothing left over, the four bytes alone do
def L.fit(+x: W.B4, +e: {W.over(x) == 0n : Nat}) -> {W.num.of(x) == W.val4(x) : Nat}:
  match x:
    case W.B4{a, b, c, d, o}:
      %Equal.sym(Nat, o, 0n, e) : {W.val4(W.B4{a, b, c, d, 0n}) == W.val4(W.B4{a, b, c, d, _}) : Nat}
      {==}

def L.num.le(+n: Nat, +e: {W.over(W.le(n)) == 0n : Nat}) -> {n == W.num.of(W.le(n)) : Nat}:
  Equal.sym(Nat, W.num.of(W.le(n)), n, Equal.trans(Nat, W.num.of(W.le(n)), W.val4(W.le(n)), n, L.fit(W.le(n), e), L.le.val(n)))

def L.read.put(p: Nat & Nat, +w: Nat, +t: List<&2, Nat>, +e: {w == W.val(p) : Nat}, +ih: {Some{t} == W.read(W.size(t), W.flat(t)) : Maybe<&2, List<&2, Nat>>}) -> {Some{w <> t} == W.read(2n+W.size(t), W.word.put(p, W.flat(t))) : Maybe<&2, List<&2, Nat>>}:
  match p:
    case (+q, +r):
      %ih : {Some{w <> t} == W.read.cons(W.val((q, r)), _) : Maybe<&2, List<&2, Nat>>}
      %e : {Some{w <> t} == Some{_ <> t} : Maybe<&2, List<&2, Nat>>}
      {==}

# the words' bytes read back are the words
def L.read.flat(+ws: List<&2, Nat>) -> {Some{ws} == W.read(W.size(ws), W.flat(ws)) : Maybe<&2, List<&2, Nat>>}:
  match ws:
    case Nil{}:
      {==}
    case w <> t:
      L.read.put(Nat.divmod(w, 256n), w, t, L.vd(w), L.read.flat(t))

# a frame around four numbers reads back as the rate and the words, whatever the two sizes not read are
def L.dec.frame(+s: W.B4, +r: W.B4, +br: W.B4, +d: W.B4, +rate: Nat, +ws: List<&2, Nat>, +e1: {rate == W.num.of(r) : Nat}, +e2: {W.size(ws) == W.num.of(d) : Nat}) -> {W.decode(W.frame(s, r, br, d, W.flat(ws))) == Some{W.Pcm{rate, ws}} : Maybe<&2, W.Pcm>}:
  match s r br d:
    case W.B4{sa, sb, sc, sd, so} W.B4{ra, rb, rc, rd, ro} W.B4{ba, bb, bc, bd, bo} W.B4{da, db, dc, dd, dv}:
      %e1 : {W.fin(_, W.read(W.num(da, db, dc, dd), W.flat(ws))) == Some{W.Pcm{rate, ws}} : Maybe<&2, W.Pcm>}
      %e2 : {W.fin(rate, W.read(_, W.flat(ws))) == Some{W.Pcm{rate, ws}} : Maybe<&2, W.Pcm>}
      %L.read.flat(ws) : {W.fin(rate, _) == Some{W.Pcm{rate, ws}} : Maybe<&2, W.Pcm>}
      {==}

def P.wav.round(rate, ws, fr, fs):
  L.dec.frame(W.le(36n+W.size(ws)), W.le(rate), W.le(Nat.add(rate, rate)), W.le(W.size(ws)), rate, ws, L.num.le(rate, fr), L.num.le(W.size(ws), fs))

# ---- 2. BPE

# one byte of the token against one of the text: equal (c), and the rest by induction
def L.strip.at(~B: Data, c: Bool, -a: B, +b: B, +p2: List<&2, B>, +t: List<&2, B>, +rest: List<&2, B>, -m: Maybe<&2, List<&2, B>>, sd: {True{} == c : Bool} -> {a == b : B}, e: {Bool.pick(Maybe<&2, List<&2, B>>, c, m, None{}) == Some{rest} : Maybe<&2, List<&2, B>>}, ih: {m == Some{rest} : Maybe<&2, List<&2, B>>} -> {List.append(&2, B, p2, rest) == t : List<&2, B>}) -> {a <> List.append(&2, B, p2, rest) == b <> t : List<&2, B>}:
  match c:
    case True{}:
      %Equal.sym(B, a, b, sd({==})) : {_ <> List.append(&2, B, p2, rest) == b <> t : List<&2, B>}
      %Equal.sym(List<&2, B>, List.append(&2, B, p2, rest), t, ih(e)) : {b <> _ == b <> t : List<&2, B>}
      {==}
    case False{}:
      Empty.absurd({a <> List.append(&2, B, p2, rest) == b <> t : List<&2, B>}, O.none.some(~List<&2, B>, rest, e))

# what strip takes off was at the front
def L.strip(~B: Data, ~eq: B -> B -> Bool, ~sound: @a: B -> @b: B -> {True{} == eq(a, b) : Bool} -> {a == b : B}, +p: List<&2, B>, +bs: List<&2, B>, +rest: List<&2, B>, e: {Bp.strip(~B, ~eq, p, bs) == Some{rest} : Maybe<&2, List<&2, B>>}) -> {List.append(&2, B, p, rest) == bs : List<&2, B>}:
  match p:
    case Nil{}:
      Equal.sym(List<&2, B>, bs, rest, O.some.inj(~List<&2, B>, bs, rest, e))
    case +a <> +p2:
      match bs:
        case Nil{}:
          Empty.absurd({a <> List.append(&2, B, p2, rest) == Nil{} : List<&2, B>}, O.none.some(~List<&2, B>, rest, e))
        case +b <> +t:
          L.strip.at(~B, eq(a, b), a, b, p2, t, rest, Bp.strip(~B, ~eq, p2, t), h => sound(a, b, h), e, e2 => L.strip(~B, ~eq, ~sound, p2, t, rest, e2))

# a step's end: the token's id in front of the rest's tokens
def L.step2(~B: Data, +v: List<&2, List<&2, B>>, +id: Nat, +bs: List<&2, B>, +ids: List<&2, Nat>, +rest: List<&2, B>, r: Maybe<&2, List<&2, Nat>>, ea: {List.append(&2, B, Bp.tok(~B, v, id), rest) == bs : List<&2, B>}, ih: @+ids2: List<&2, Nat> -> {r == Some{ids2} : Maybe<&2, List<&2, Nat>>} -> {Bp.decode(~B, v, ids2) == rest : List<&2, B>}, e: {Bp.cons.m(id, r) == Some{ids} : Maybe<&2, List<&2, Nat>>}) -> {Bp.decode(~B, v, ids) == bs : List<&2, B>}:
  match r:
    case None{}:
      Empty.absurd({Bp.decode(~B, v, ids) == bs : List<&2, B>}, O.none.some(~List<&2, Nat>, ids, e))
    case Some{+ids2}:
      %O.some.inj(~List<&2, Nat>, id <> ids2, ids, e) : {Bp.decode(~B, v, _) == bs : List<&2, B>}
      %Equal.sym(List<&2, B>, Bp.decode(~B, v, ids2), rest, ih(ids2, {==})) : {List.append(&2, B, Bp.tok(~B, v, id), _) == bs : List<&2, B>}
      ea

# a step: the token's bytes taken off (m), then the rest's tokens (kf)
def L.step(~B: Data, +v: List<&2, List<&2, B>>, +id: Nat, +bs: List<&2, B>, +ids: List<&2, Nat>, m: Maybe<&2, List<&2, B>>, kf: List<&2, B> -> Maybe<&2, List<&2, Nat>>, em: @+rest: List<&2, B> -> {m == Some{rest} : Maybe<&2, List<&2, B>>} -> {List.append(&2, B, Bp.tok(~B, v, id), rest) == bs : List<&2, B>}, ih: @+rest: List<&2, B> -> @+ids2: List<&2, Nat> -> {kf(rest) == Some{ids2} : Maybe<&2, List<&2, Nat>>} -> {Bp.decode(~B, v, ids2) == rest : List<&2, B>}, e: {Maybe.bind(&2, List<&2, B>, List<&2, Nat>, m, rest => Bp.cons.m(id, kf(rest))) == Some{ids} : Maybe<&2, List<&2, Nat>>}) -> {Bp.decode(~B, v, ids) == bs : List<&2, B>}:
  match m:
    case None{}:
      Empty.absurd({Bp.decode(~B, v, ids) == bs : List<&2, B>}, O.none.some(~List<&2, Nat>, ids, e))
    case Some{+rest}:
      L.step2(~B, v, id, bs, ids, rest, kf(rest), em(rest, {==}), +ids2 => e2 => ih(rest, ids2, e2), e)

def L.nil(~B: Data, +v: List<&2, List<&2, B>>, +ids: List<&2, Nat>, e: {Some{Nil{}} == Some{ids} : Maybe<&2, List<&2, Nat>>}) -> {Bp.decode(~B, v, ids) == Nil{} : List<&2, B>}:
  %O.some.inj(~List<&2, Nat>, Nil{}, ids, e) : {Bp.decode(~B, v, _) == Nil{} : List<&2, B>}
  {==}

def L.enc(~B: Data, ~eq: B -> B -> Bool, ~code: B -> Nat, ~sound: @a: B -> @b: B -> {True{} == eq(a, b) : Bool} -> {a == b : B}, +fuel: Nat, +v: List<&2, List<&2, B>>, +left: Nat, +bs: List<&2, B>, +ids: List<&2, Nat>, e: {Bp.enc(~B, ~eq, ~code, fuel, v, left, bs) == Some{ids} : Maybe<&2, List<&2, Nat>>}) -> {Bp.decode(~B, v, ids) == bs : List<&2, B>}:
  match fuel:
    case 0n:
      match bs:
        case Nil{}:
          L.nil(~B, v, ids, e)
        case +b <> +t:
          Empty.absurd({Bp.decode(~B, v, ids) == b <> t : List<&2, B>}, O.none.some(~List<&2, Nat>, ids, e))
    case 1n+f:
      match bs:
        case Nil{}:
          L.nil(~B, v, ids, e)
        case +b <> +t:
          L.step(~B, v, Bp.step.id(Bp.step(~B, ~eq, ~code, v, left, b <> t)), b <> t, ids, Bp.strip(~B, ~eq, Bp.tok(~B, v, Bp.step.id(Bp.step(~B, ~eq, ~code, v, left, b <> t))), b <> t), rest => Bp.enc(~B, ~eq, ~code, f, v, Bp.step.left(Bp.step(~B, ~eq, ~code, v, left, b <> t)), rest), +rest => e2 => L.strip(~B, ~eq, ~sound, Bp.tok(~B, v, Bp.step.id(Bp.step(~B, ~eq, ~code, v, left, b <> t))), b <> t, rest, e2), +rest => +ids2 => e2 => L.enc(~B, ~eq, ~code, ~sound, f, v, Bp.step.left(Bp.step(~B, ~eq, ~code, v, left, b <> t)), rest, ids2, e2), e)

def P.bpe.round(B, eq, code, sound, v, bs, ids, e):
  L.enc(~B, ~eq, ~code, ~sound, List.length(&2, B, bs), v, 0n, bs, ids, e)

def P.bpe.round.nat(v, bs, ids, e):
  P.bpe.round(~Nat, ~Nat.is_eq, ~(c => c), ~(a => b => h => BT.nat_eq_sound(a, b, h)), v, bs, ids, e)

def P.bpe.app(B, v, xs, ys):
  match xs:
    case Nil{}:
      {==}
    case +x <> +t:
      %Equal.sym(List<&2, B>, Bp.decode(~B, v, List.append(&2, Nat, t, ys)), List.append(&2, B, Bp.decode(~B, v, t), Bp.decode(~B, v, ys)), P.bpe.app(~B, v, t, ys)) : {List.append(&2, B, Bp.tok(~B, v, x), _) == List.append(&2, B, List.append(&2, B, Bp.tok(~B, v, x), Bp.decode(~B, v, t)), Bp.decode(~B, v, ys)) : List<&2, B>}
      Equal.sym(List<&2, B>, List.append(&2, B, List.append(&2, B, Bp.tok(~B, v, x), Bp.decode(~B, v, t)), Bp.decode(~B, v, ys)), List.append(&2, B, Bp.tok(~B, v, x), List.append(&2, B, Bp.decode(~B, v, t), Bp.decode(~B, v, ys))), NL.append_assoc(B, Bp.tok(~B, v, x), Bp.decode(~B, v, t), Bp.decode(~B, v, ys)))

# ---- 3. Pieces

# a list's front and its rest are the list
def L.take.drop(~A: Data, +xs: List<&2, A>, +n: Nat) -> {List.append(&2, A, List.take(&2, A, xs, n), List.drop(&2, A, xs, n)) == xs : List<&2, A>}:
  match xs:
    case Nil{}:
      match n:
        case 0n:
          {==}
        case 1n+p:
          {==}
    case +h <> +t:
      match n:
        case 0n:
          {==}
        case 1n+p:
          Equal.cong(List<&2, A>, List<&2, A>, r => h <> r, List.append(&2, A, List.take(&2, A, t, p), List.drop(&2, A, t, p)), t, L.take.drop(~A, t, p))

def P.tree.ext(A, M, op, e, f, assoc, lu, d, xs):
  match d:
    case 0n:
      {==}
    case 1n+p:
      %Equal.sym(M, T.fold(~A, ~M, ~op, ~e, ~f, p, List.take(&2, A, xs, T.half(~A, xs))), R.ext(~A, ~M, ~op, ~e, ~f, List.take(&2, A, xs, T.half(~A, xs))), P.tree.ext(~A, ~M, ~op, ~e, ~f, ~assoc, ~lu, p, List.take(&2, A, xs, T.half(~A, xs)))) : {op(_, T.fold(~A, ~M, ~op, ~e, ~f, p, List.drop(&2, A, xs, T.half(~A, xs)))) == R.ext(~A, ~M, ~op, ~e, ~f, xs) : M}
      %Equal.sym(M, T.fold(~A, ~M, ~op, ~e, ~f, p, List.drop(&2, A, xs, T.half(~A, xs))), R.ext(~A, ~M, ~op, ~e, ~f, List.drop(&2, A, xs, T.half(~A, xs))), P.tree.ext(~A, ~M, ~op, ~e, ~f, ~assoc, ~lu, p, List.drop(&2, A, xs, T.half(~A, xs)))) : {op(R.ext(~A, ~M, ~op, ~e, ~f, List.take(&2, A, xs, T.half(~A, xs))), _) == R.ext(~A, ~M, ~op, ~e, ~f, xs) : M}
      %L.take.drop(~A, xs, T.half(~A, xs)) : {op(R.ext(~A, ~M, ~op, ~e, ~f, List.take(&2, A, xs, T.half(~A, xs))), R.ext(~A, ~M, ~op, ~e, ~f, List.drop(&2, A, xs, T.half(~A, xs)))) == R.ext(~A, ~M, ~op, ~e, ~f, _) : M}
      Equal.sym(M, R.ext(~A, ~M, ~op, ~e, ~f, List.append(&2, A, List.take(&2, A, xs, T.half(~A, xs)), List.drop(&2, A, xs, T.half(~A, xs)))), op(R.ext(~A, ~M, ~op, ~e, ~f, List.take(&2, A, xs, T.half(~A, xs))), R.ext(~A, ~M, ~op, ~e, ~f, List.drop(&2, A, xs, T.half(~A, xs)))), R.ext.app(~A, ~M, ~op, ~e, ~f, ~assoc, ~lu, List.take(&2, A, xs, T.half(~A, xs)), List.drop(&2, A, xs, T.half(~A, xs))))

# a fold into lists is ext
def L.fold.ext(~A: Data, ~S: Data, ~f: A -> List<&2, S>, +d: Nat, +xs: List<&2, A>) -> {T.fold(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, d, xs) == R.ext(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, xs) : List<&2, S>}:
  P.tree.ext(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, ~(a => b => c => NL.append_assoc(S, a, b, c)), ~(a => {==}), d, xs)

def P.pieces.app(A, S, f, d, ps, qs):
  %Equal.sym(List<&2, S>, T.fold(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, d, List.append(&2, A, ps, qs)), R.ext(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, List.append(&2, A, ps, qs)), L.fold.ext(~A, ~S, ~f, d, List.append(&2, A, ps, qs))) : {_ == List.append(&2, S, T.fold(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, d, ps), T.fold(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, d, qs)) : List<&2, S>}
  %Equal.sym(List<&2, S>, T.fold(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, d, ps), R.ext(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, ps), L.fold.ext(~A, ~S, ~f, d, ps)) : {R.ext(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, List.append(&2, A, ps, qs)) == List.append(&2, S, _, T.fold(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, d, qs)) : List<&2, S>}
  %Equal.sym(List<&2, S>, T.fold(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, d, qs), R.ext(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, qs), L.fold.ext(~A, ~S, ~f, d, qs)) : {R.ext(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, List.append(&2, A, ps, qs)) == List.append(&2, S, R.ext(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, ps), _) : List<&2, S>}
  R.ext.app(~A, ~List<&2, S>, ~(a => b => List.append(&2, S, a, b)), ~Nil{}, ~f, ~(a => b => c => NL.append_assoc(S, a, b, c)), ~(a => {==}), ps, qs)

# ---- 4. The round trip

def P.speech.l(A, T, stt, tts, rt):
  K.gc.l(~T, ~A, ~(a => b => Rd.Same(~T, a, b)), ~(a => b => Rd.Heard(~A, ~T, ~stt, a, b)), ~tts, ~stt, +a => +b => +c => p => q => Equal.trans(T, a, b, c, p, q), +a => +c => p => p, +t => Equal.sym(T, stt(tts(t)), t, rt(t)))

def P.speech.r(A, T, stt, tts, rt):
  K.gc.r(~T, ~A, ~(a => b => Rd.Same(~T, a, b)), ~(a => b => Rd.Heard(~A, ~T, ~stt, a, b)), ~tts, ~stt, +a => +b => +c => p => q => Equal.trans(T, stt(a), stt(b), stt(c), p, q), +a => +c => p => Equal.cong(T, T, x => stt(tts(x)), a, c, p), +b => rt(stt(b)))

def P.hearing.l(A, T, stt, tts, rt):
  K.equiv.l(~T, ~A, ~(a => b => Rd.Same(~T, a, b)), ~(a => b => Rd.Heard(~A, ~T, ~stt, a, b)), ~tts, ~stt, +a => +b => +c => p => q => Equal.trans(T, stt(a), stt(b), stt(c), p, q), +a => +c => p => Equal.cong(T, T, x => stt(tts(x)), a, c, p), +b => Equal.sym(T, stt(tts(stt(b))), stt(b), rt(stt(b))))

def P.hearing.r(A, T, stt, tts, rt):
  K.equiv.r(~T, ~A, ~(a => b => Rd.Same(~T, a, b)), ~(a => b => Rd.Heard(~A, ~T, ~stt, a, b)), ~tts, ~stt, +a => +b => +c => p => q => Equal.trans(T, a, b, c, p, q), +a => +c => p => p, +t => rt(t))

def P.homophones(A, T, stt, tts, rt, x, y, same):
  Equal.trans(T, x, stt(tts(x)), y, Equal.sym(T, stt(tts(x)), x, rt(x)), Equal.trans(T, stt(tts(x)), stt(tts(y)), y, Equal.cong(A, T, a => stt(a), tts(x), tts(y), same), rt(y)))

def L.say.rt(+t: List<&2, Nat>) -> {Rd.hear(Rd.say(t)) == t : List<&2, Nat>}:
  match t:
    case Nil{}:
      {==}
    case +x <> +r:
      Equal.cong(List<&2, Nat>, List<&2, Nat>, k => x <> k, Rd.hear(Rd.say(r)), r, L.say.rt(r))

def P.say.rt():
  +t => L.say.rt(t)

def P.say.lost(e):
  %e : Rd.second.one(_)
  Unit{}

# ---- Models: each law's templates once at closed values, as the kernel wants (examples, not laws):
# the fold at (Nat, +, 0) and at lists of Nat, the round trip at say and hear

def model.one(x: Nat) -> List<&2, Nat>:
  [x]

def model.tree.ext(+d: Nat, +xs: List<&2, Nat>) -> {T.fold(~Nat, ~Nat, ~R.n.add, ~0n, ~R.one, d, xs) == R.ext(~Nat, ~Nat, ~R.n.add, ~0n, ~R.one, xs) : Nat}:
  P.tree.ext(~Nat, ~Nat, ~R.n.add, ~0n, ~R.one, ~R.n.assoc, ~R.n.lu, d, xs)

def model.pieces.app(+d: Nat, +ps: List<&2, Nat>, +qs: List<&2, Nat>) -> {T.fold(~Nat, ~List<&2, Nat>, ~(a => b => List.append(&2, Nat, a, b)), ~Nil{}, ~model.one, d, List.append(&2, Nat, ps, qs)) == List.append(&2, Nat, T.fold(~Nat, ~List<&2, Nat>, ~(a => b => List.append(&2, Nat, a, b)), ~Nil{}, ~model.one, d, ps), T.fold(~Nat, ~List<&2, Nat>, ~(a => b => List.append(&2, Nat, a, b)), ~Nil{}, ~model.one, d, qs)) : List<&2, Nat>}:
  P.pieces.app(~Nat, ~Nat, ~model.one, d, ps, qs)

def model.speech.l() -> K.HomL(~List<&2, Nat>, ~List<&2, Nat>, ~(a => b => Rd.Same(~List<&2, Nat>, a, b)), ~(a => b => Rd.Heard(~List<&2, Nat>, ~List<&2, Nat>, ~Rd.hear, a, b)), ~Rd.say, ~Rd.hear):
  P.speech.l(~List<&2, Nat>, ~List<&2, Nat>, ~Rd.hear, ~Rd.say, ~(+t => L.say.rt(t)))

def model.speech.r() -> K.HomR(~List<&2, Nat>, ~List<&2, Nat>, ~(a => b => Rd.Same(~List<&2, Nat>, a, b)), ~(a => b => Rd.Heard(~List<&2, Nat>, ~List<&2, Nat>, ~Rd.hear, a, b)), ~Rd.say, ~Rd.hear):
  P.speech.r(~List<&2, Nat>, ~List<&2, Nat>, ~Rd.hear, ~Rd.say, ~(+t => L.say.rt(t)))

def model.hearing.l() -> K.HomL(~List<&2, Nat>, ~List<&2, Nat>, ~(a => b => Rd.Heard(~List<&2, Nat>, ~List<&2, Nat>, ~Rd.hear, a, b)), ~(a => b => Rd.Same(~List<&2, Nat>, a, b)), ~Rd.hear, ~Rd.say):
  P.hearing.l(~List<&2, Nat>, ~List<&2, Nat>, ~Rd.hear, ~Rd.say, ~(+t => L.say.rt(t)))

def model.hearing.r() -> K.HomR(~List<&2, Nat>, ~List<&2, Nat>, ~(a => b => Rd.Heard(~List<&2, Nat>, ~List<&2, Nat>, ~Rd.hear, a, b)), ~(a => b => Rd.Same(~List<&2, Nat>, a, b)), ~Rd.hear, ~Rd.say):
  P.hearing.r(~List<&2, Nat>, ~List<&2, Nat>, ~Rd.hear, ~Rd.say, ~(+t => L.say.rt(t)))

# say is one to one
def model.homophones(+x: List<&2, Nat>, +y: List<&2, Nat>, same: {Rd.say(x) == Rd.say(y) : List<&2, Nat>}) -> {x == y : List<&2, Nat>}:
  P.homophones(~List<&2, Nat>, ~List<&2, Nat>, ~Rd.hear, ~Rd.say, ~(+t => L.say.rt(t)), x, y, same)
