# Greedy: choosing tokens as whisper.cpp does at temperature 0 with one decoder (whisper-cli -bs 1 -bo 1
# -nf): its rules over the logits (whisper_process_logits), its choice (whisper_sample_token, best), its
# bookkeeping after every token and at the end of a window, and its segments (whisper_full_with_state).
#
# Everything here is plain affine Bend over one array of logits and small Data records: no weights, no
# parallelism (a window's tokens are chosen one after the other, each from the logits the last one gave).
import Base
import ./Kernel.bend as K
import ./Tokens.bend as T

# ---- the choice

# what was chosen: the token, its log probability, and the likeliest timestamp token (the token itself
# when it is a timestamp)
type Pk is Data:
  Pk{id: U32, plog: F32, tid: U32}

def fill.if(c: Bool, n: Nat, +i: U32, a: Array<F32>) -> Array<F32>:
  match c:
    case True{}:
      K.fill(n, i, K.neg.inf(), a)
    case False{}:
      a

# the sum over the n cells x from i that are not -inf of exp((x - s1) - s2)
def sumexp.go(n: Nat, +i: U32, +s1: F32, +s2: F32, acc: F32, r: Array<F32> & F32) -> Array<F32> & F32:
  match n r:
    case 0n Tuple{a, x}:
      (a, acc)
    case 1n+p Tuple{a, +x}:
      sumexp.go(p, (i + 1 : U32), s1, s2, (acc + K.pick.f(F32.is_gt(x, K.neg.inf()), F32.exp(((x - s1 : F32) - s2 : F32)), 0.0) : F32), Array.get(F32, a, (i + 1 : U32)))

def sumexp(n: Nat, +i: U32, +s1: F32, +s2: F32, a: Array<F32>) -> Array<F32> & F32:
  sumexp.go(n, i, s1, s2, 0.0, Array.get(F32, a, i))

# the array handed back, an index and its log probability
type Bt is Type:
  Bt{a: Array<F32>, i: U32, lp: F32}

# whether exp(lp) beats exp(blp); the exponentials are taken only when lp > blp (exp does not decrease)
def up.of(gt: Bool, +blp: F32, +lp: F32) -> Bool:
  match gt:
    case True{}:
      F32.is_lt(F32.exp(blp), F32.exp(lp))
    case False{}:
      False{}

# the first of the n cells from i whose probability exp(x - lse) is the largest, as whisper.cpp scans
# them (a later cell wins only with a strictly larger probability), from the best so far (bi, blp);
# answers the index and its log probability (-inf when every probability is 0)
def best.go(n: Nat, +i: U32, +lse: F32, +bi: U32, +blp: F32, r: Array<F32> & F32) -> Bt:
  match n r:
    case 0n Tuple{a, x}:
      Bt{a, bi, blp}
    case 1n+p Tuple{a, +x}:
      +lp = (x - lse : F32)
      +up = up.of(F32.is_gt(lp, blp), blp, lp)
      best.go(p, (i + 1 : U32), lse, K.pick.u(up, i, bi), K.pick.f(up, lp, blp), Array.get(F32, a, (i + 1 : U32)))

def best(n: Nat, +i: U32, +lse: F32, a: Array<F32>) -> Bt:
  best.go(n, i, lse, 0, K.neg.inf(), Array.get(F32, a, i))

def plog.of(+lp: F32) -> F32:
  K.pick.f(F32.is_gt(lp, K.neg.inf()), lp, 0.0)

def tid.of(r: Bt) -> U32:
  match r:
    case Bt{a, i, lp}:
      i

def choose.j(ts: Bool, +id: U32, +lp: F32, +nv: U32, +beg: U32, +lse: F32, a: Array<F32>) -> Pk:
  match ts:
    case True{}:
      Pk{id, plog.of(lp), id}
    case False{}:
      Pk{id, plog.of(lp), tid.of(best(U32.to_nat((nv - beg : U32)), beg, lse, a))}

def choose.i(+nv: U32, +beg: U32, +lse: F32, r: Bt) -> Pk:
  match r:
    case Bt{a, +id, lp}:
      choose.j(U32.is_ge(id, beg), id, lp, nv, beg, lse, a)

def choose.h(+beg: U32, r: Bt) -> Pk:
  match r:
    case Bt{a, +id, lp}:
      Pk{id, plog.of(lp), K.pick.u(U32.is_ge(id, beg), id, 0)}

# only: the timestamps together are likelier than the likeliest text token, so a timestamp is chosen
def choose.g(only: Bool, +nv: U32, +beg: U32, +lse: F32, a: Array<F32>) -> Pk:
  match only:
    case True{}:
      choose.h(beg, best(U32.to_nat((nv - beg : U32)), beg, lse, a))
    case False{}:
      choose.i(nv, beg, lse, best(U32.to_nat(nv), 0, lse, a))

def choose.f(+nv: U32, +beg: U32, +lse: F32, +tlp: F32, r: Array<F32> & F32) -> Pk:
  (a, mtx) = r
  choose.g(F32.is_gt(tlp, (mtx - lse : F32)), nv, beg, lse, a)

def choose.e(+nv: U32, +beg: U32, +lse: F32, +lpm: F32, r: Array<F32> & F32) -> Pk:
  (a, +sts) = r
  choose.f(nv, beg, lse, K.pick.f(F32.is_gt(sts, 0.0), (F32.log(sts) + lpm : F32), K.neg.inf()), K.max(U32.to_nat(beg), 0, a))

def choose.d(+nv: U32, +beg: U32, +lse: F32, r: Array<F32> & F32) -> Pk:
  (a, mts) = r
  +lpm = (mts - lse : F32)
  choose.e(nv, beg, lse, lpm, sumexp(U32.to_nat((nv - beg : U32)), beg, lse, lpm, a))

def choose.c(+nv: U32, +beg: U32, +mx: F32, r: Array<F32> & F32) -> Pk:
  (a, s) = r
  choose.d(nv, beg, (F32.log(s) + mx : F32), K.max(U32.to_nat((nv - beg : U32)), beg, a))

def choose.b(+nv: U32, +beg: U32, r: Array<F32> & F32) -> Pk:
  (a, +mx) = r
  choose.c(nv, beg, mx, sumexp(U32.to_nat(nv), 0, mx, 0.0, a))

# whether the k-th newest token is a timestamp (>= beg); `none` when there are not that many
def nth.ts(toks: List<&2, U32>, k: Nat, +beg: U32, none: Bool) -> Bool:
  match toks k:
    case Nil{} _:
      none
    case Con{h, t} 0n:
      U32.is_ge(h, beg)
    case Con{h, t} 1n+p:
      nth.ts(t, p, beg, none)

# the token after `toks` (newest first; n of them) from the logits `a`, by whisper_process_logits' rules
# with whisper-cli's defaults: at the start no blank and no end; never a special token; timestamps come
# in pairs, do not go back, and the first is at most `mi` steps in; a timestamp when the timestamps
# together outweigh every text token.
def choose(+s: T.Sp, +space: U32, +mi: U32, +toks: List<&2, U32>, +n: U32, +has_ts: Bool, +sd: U32, a: Array<F32>) -> Pk:
  match s:
    case T.Sp{+nv, multi, +eot, +sot, translate, transcribe, solm, prev, nosp, not, +beg}:
      +first = U32.is_zero(n)
      +last = nth.ts(toks, 0n, beg, False{})
      +pen = nth.ts(toks, 1n, beg, True{})
      choose.b(nv, beg, K.max(U32.to_nat(nv), 0, fill.if(has_ts, U32.to_nat((sd / 2 : U32)), beg, fill.if(first, U32.to_nat((nv - ((beg + mi : U32) + 1 : U32) : U32)), ((beg + mi : U32) + 1 : U32), fill.if(Bool.and(last, Bool.not(pen)), U32.to_nat(eot), 0, fill.if(Bool.and(last, pen), U32.to_nat((nv - beg : U32)), beg, K.fill(U32.to_nat((beg - sot : U32)), sot, K.neg.inf(), fill.if(first, 1n, eot, fill.if(first, 1n, space, a)))))))))

# the probability of token `id` under the plain softmax of the logits (the no-speech probability)
def prob.c(+lse: F32, r: Array<F32> & F32) -> Array<F32> & F32:
  (a, x) = r
  (a, F32.exp((x - lse : F32)))

def prob.b(+id: U32, +mx: F32, r: Array<F32> & F32) -> Array<F32> & F32:
  (a, s) = r
  prob.c((F32.log(s) + mx : F32), Array.get(F32, a, id))

def prob.a(+nv: Nat, +id: U32, r: Array<F32> & F32) -> Array<F32> & F32:
  (a, +mx) = r
  prob.b(id, mx, sumexp(nv, 0, mx, 0.0, a))

def prob(+nv: Nat, +id: U32, a: Array<F32>) -> Array<F32> & F32:
  prob.a(nv, id, K.max(nv, 0, a))

# ---- a window's state

# toks, plogs: newest first, n of them; tid0: the first token's likeliest timestamp; sd: how far the
# window's text reaches, in frames (seek_delta); rl: how many tokens are kept (result_len)
type St is Data:
  St{toks: List<&2, U32>, plogs: List<&2, F32>, n: U32, tid0: U32, has_ts: Bool, sd: U32, rl: U32, failed: Bool, done: Bool}

def st0() -> St:
  St{[], [], 0, 0, False{}, 3000, 0, False{}, False{}}

# the state after choosing `pk` as token number i (from 0) of the window at frame `seek`
def after(+beg: U32, +eot: U32, +i: U32, +seek: U32, +seek_end: U32, +n_max: U32, +pk: Pk, +st: St) -> St:
  match pk st:
    case Pk{+id, +plog, +tid} St{+toks, +plogs, +n, +tid0, +has_ts, +sd, +rl, failed, done}:
      +ts = U32.is_gt(id, beg)
      +new = K.pick.u(ts, (2 * (id - beg : U32) : U32), 0)
      +back = Bool.and(ts, Bool.and(has_ts, Bool.and(U32.is_gt(sd, new), U32.is_lt(rl, i))))
      +has = Bool.or(has_ts, ts)
      +sd1 = K.pick.u(ts, new, sd)
      +rl1 = K.pick.u(ts, (i + 1 : U32), rl)
      +atend = U32.is_ge(((seek + sd1 : U32) + 10 : U32), seek_end)
      +stop = Bool.or(U32.is_eq(id, eot), Bool.and(has, atend))
      +none = Bool.and(stop, U32.is_zero(rl1))
      +fail2 = Bool.and(none, Bool.not(atend))
      +rl2 = K.pick.u(Bool.and(none, atend), (i + 1 : U32), rl1)
      +fail3 = Bool.and(Bool.not(stop), Bool.and(U32.is_eq((i + 1 : U32), n_max), Bool.or(U32.is_zero(rl1), U32.is_lt(sd1, 1500))))
      +t0 = K.pick.u(U32.is_zero(n), tid, tid0)
      Bool.pick(St, back, St{id <> toks, plog <> plogs, (n + 1 : U32), t0, has_ts, sd, rl, True{}, False{}}, St{id <> toks, plog <> plogs, (n + 1 : U32), t0, has, sd1, rl2, Bool.or(fail2, fail3), Bool.and(stop, Bool.not(fail2))})

# ---- a window's result

# toks: the window's tokens in order; keep: the ones the next window is conditioned on; sd: how far
# the last segment reaches; step: how far the next window starts
type Win is Data:
  Win{toks: List<&2, U32>, keep: List<&2, U32>, tid0: U32, sd: U32, step: U32, quiet: Bool}

def sum.l(xs: List<&2, F32>, acc: F32) -> F32:
  match xs:
    case Nil{}:
      acc
    case Con{h, t}:
      sum.l(t, (acc + h : F32))

def lt.at(xs: List<&2, U32>, k: Nat, +beg: U32) -> Bool:
  match xs k:
    case Nil{} _:
      False{}
    case Con{h, t} 0n:
      U32.is_lt(h, beg)
    case Con{h, t} 1n+p:
      lt.at(t, p, beg)

def gt.at(xs: List<&2, U32>, +beg: U32) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{h, t}:
      U32.is_gt(h, beg)

# nsp: the no-speech probability of the window. A window is quiet (its text dropped) when nsp > 0.6 and
# the mean log probability of its kept tokens is under -1 (-inf when the decoding failed or kept none).
def finish(+beg: U32, +seek: U32, +seek_end: U32, +nsp: F32, +st: St) -> Win:
  match st:
    case St{+toks, +plogs, +n, +tid0, has_ts, +sd, +rl, +failed, done}:
      +kept = List.drop(&2, U32, toks, U32.to_nat((n - rl : U32)))
      +cur = Bool.pick(List<&2, U32>, failed, toks, kept)
      +avg = K.pick.f(Bool.or(failed, U32.is_zero(rl)), K.neg.inf(), (sum.l(List.drop(&2, F32, plogs, U32.to_nat((n - rl : U32))), 0.0) / U32.to_f32(rl) : F32))
      +quiet = Bool.and(F32.is_gt(nsp, 0.6), F32.is_lt(avg, F32.neg(1.0)))
      +single = Bool.and(gt.at(cur, beg), lt.at(cur, 1n, beg))
      Win{List.reverse(&2, U32, cur), Bool.pick(List<&2, U32>, quiet, [], List.reverse(&2, U32, kept)), tid0, sd, K.pick.u(single, U32.min((seek_end - seek : U32), 3000), sd), quiet}

# ---- segments

# t0, t1: the segment's start and end in frames of 10 ms from the start of the audio
type Seg is Data:
  Seg{t0: U32, t1: U32, toks: List<&2, U32>}

def cons.if(c: Bool, x: Seg, xs: List<&2, Seg>) -> List<&2, Seg>:
  match c:
    case True{}:
      x <> xs
    case False{}:
      xs

# whisper.cpp's cut: a timestamp after text closes a segment; the timestamps that follow it only move
# the next segment's start, and belong to no segment
def segs.go(xs: List<&2, U32>, +beg: U32, +eot: U32, +seek: U32, +t0: U32, +cur: List<&2, U32>, +text: Bool, +skip: Bool, +tend: U32) -> List<&2, Seg>:
  match xs:
    case Nil{}:
      cons.if(text, Seg{t0, tend, List.reverse(&2, U32, cur)}, [])
    case Con{+id, t}:
      +ts = U32.is_gt(id, beg)
      +t1 = K.pick.u(ts, (seek + (2 * (id - beg : U32) : U32) : U32), t0)
      +drop = Bool.and(skip, ts)
      +clear = ts
      cons.if(Bool.and(ts, Bool.and(Bool.not(drop), text)), Seg{t0, t1, List.reverse(&2, U32, id <> cur)}, segs.go(t, beg, eot, seek, t1, Bool.pick(List<&2, U32>, clear, [], id <> cur), Bool.and(Bool.not(clear), Bool.or(text, U32.is_lt(id, eot))), ts, tend))

# the segments of a window at frame `seek`
def segs(+beg: U32, +eot: U32, +seek: U32, +w: Win) -> List<&2, Seg>:
  match w:
    case Win{+toks, keep, +tid0, +sd, step, quiet}:
      Bool.pick(List<&2, Seg>, quiet, [], segs.go(toks, beg, eot, seek, (seek + K.pick.u(U32.is_ge(tid0, beg), (2 * (tid0 - beg : U32) : U32), 0) : U32), [], False{}, False{}, (seek + sd : U32)))
