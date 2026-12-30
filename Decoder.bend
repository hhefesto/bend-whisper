# Decoder: Whisper's text decoder, one position at a time.
#
#   x = token embedding + position;
#   each layer: x = x + self(ln1(x)); x = x + cross(ln2(x)); x = x + mlp(ln3(x));
#   logits = ln(x) · (token embedding)^T.
#
# What a layer keeps between positions (LC): the keys and values of the positions decoded so far (the
# KV cache: position p writes row p and attends to rows 0 .. p, so no mask is needed), and the keys and
# values of the encoder's output, computed once per window (the keys laid out by head, the values by
# column, so a head's scores and its weighted sum each read their cells in order).
#
# In parallel: the rows of every matrix · vector (MatVec: q | k | v, the projections, the MLP, the
# logits over the vocabulary), the heads of the cross-attention, and, once per window, the positions of
# the encoder output through each layer's key | value product.
# What is not parallel: the positions (a token is chosen from the logits of the one before), the layers
# (each needs the last one's x), the steps inside a layer, and the self-attention's heads (at most
# n_text_ctx rows of hd numbers: less work than a fork).
import Base
import bend-ml-tensor-array@0.1.21.0/main.bend as TA
import ./Kernel.bend as K
import ./Par.bend as Par
import ./MatVec.bend as MV
import ./Model.bend as M

# a layer's caches: sk, sv (n_text_ctx x d, row p = position p); ck (heads x T lines of hd) and
# cv (d lines of T) in cells of 8 (Kernel.pack)
type LC is Type:
  LC{sk: Array<F32>, sv: Array<F32>, ck: Array<TA.T8>, cv: Array<TA.T8>}

# ---- the encoder output's keys and values for one layer

type KS is Type:
  KS{d: Nat, x: Array<F32>, kv: Array<F32>, kvb: List<&2, F32>}

# rows i0 .. i0 + n - 1 of x through the key | value product (2 d numbers a row)
def kv.leaf(s: KS, +i0: U32, +n: Nat, y: Array<F32>) -> Array<F32>:
  match s n:
    case _ 0n:
      y
    case KS{+d, x, kv, +kvb} 1n+p:
      K.put(Nat.mul(1n+p, Nat.mul(2n, d)), K.um(i0, K.u(Nat.mul(2n, d))), K.p2.b(K.linear(1n+p, d, Nat.mul(2n, d), kvb, K.slice(Nat.mul(1n+p, d), K.um(i0, K.u(d)), x), kv)), y)

# the keys by head: ck[(h t + j) hd + c] = kvs[j 2d + h hd + c]
def ck.go(hs: Nat, +t: Nat, +d: Nat, +hd: Nat, +h: U32, p: TA.P2) -> TA.P2:
  match hs:
    case 0n:
      p
    case 1n+r:
      ck.go(r, t, d, hd, (h + 1 : U32), K.copy.rows(t, hd, K.um(h, K.u(hd)), K.u(Nat.mul(2n, d)), K.um(h, K.u(Nat.mul(t, hd))), K.u(hd), p))

# the values by column: cv[c t + j] = kvs[j 2d + d + c]
def cv.at(+t: Nat, +d: Nat, +c: U32, p: TA.P2) -> TA.P2:
  match p:
    case TA.P2{src, dst}:
      K.copy(t, (K.u(d) + c : U32), K.u(Nat.mul(2n, d)), K.um(c, K.u(t)), 1, src, dst)

def cv.go(cs: Nat, +t: Nat, +d: Nat, +c: U32, p: TA.P2) -> TA.P2:
  match cs:
    case 0n:
      p
    case 1n+r:
      cv.go(r, t, d, (c + 1 : U32), cv.at(t, d, c, p))

type XK is Type:
  XK{c: M.Cross, x: Array<F32>, ck: Array<TA.T8>, cv: Array<TA.T8>}

def xk.c(+t: Nat, +d: Nat, c: M.Cross, x: Array<F32>, ck: Array<TA.T8>, p: TA.P2) -> XK:
  match p:
    case TA.P2{kvs, cv}:
      XK{c, x, ck, K.pack(d, t, cv)}

def xk.b(+t: Nat, +d: Nat, +hd: Nat, +heads: Nat, c: M.Cross, x: Array<F32>, p: TA.P2) -> XK:
  match p:
    case TA.P2{kvs, ck}:
      xk.c(t, d, c, x, K.pack(Nat.mul(heads, t), hd, ck), cv.go(d, t, d, 0, TA.P2{kvs, K.zeros(Nat.mul(t, d))}))

def xk.a(+t: Nat, +d: Nat, +hd: Nat, +heads: Nat, qw: Array<TA.T8>, +qb: List<&2, F32>, ow: Array<TA.T8>, +ob: List<&2, F32>, r: KS & Array<F32>) -> XK:
  match r:
    case Tuple{KS{dd, x, kv, +kvb}, kvs}:
      xk.b(t, d, hd, heads, M.Cross{qw, qb, kv, kvb, ow, ob}, x, ck.go(heads, t, d, hd, 0, TA.P2{kvs, K.zeros(Nat.mul(t, d))}))

def xk(+t: Nat, +d: Nat, +heads: Nat, c: M.Cross, x: Array<F32>) -> XK:
  match c:
    case M.Cross{qw, +qb, kv, +kvb, ow, +ob}:
      xk.a(t, d, Nat.div(d, heads), heads, qw, qb, ow, ob, Par.run(~KS, ~(s => i0 => n => y => kv.leaf(s, i0, n, y)), Par.depth(t, 40n), t, KS{d, x, kv, kvb}, K.zeros(Nat.mul(t, Nat.mul(2n, d)))))

# ---- the caches of every layer for a window: x is the encoder's output (T x d), handed back

type C1 is Type:
  C1{l: M.DecL, c: LC, x: Array<F32>}

def c1.fin(+n_ctx: Nat, +d: Nat, +ln1w: List<&2, F32>, +ln1b: List<&2, F32>, attn: M.DAttn, +ln2w: List<&2, F32>, +ln2b: List<&2, F32>, +ln3w: List<&2, F32>, +ln3b: List<&2, F32>, m1w: Array<TA.T8>, +m1b: List<&2, F32>, m2w: Array<TA.T8>, +m2b: List<&2, F32>, k: XK) -> C1:
  match k:
    case XK{c, x, ck, cv}:
      C1{M.DecL{ln1w, ln1b, attn, ln2w, ln2b, c, ln3w, ln3b, m1w, m1b, m2w, m2b}, LC{K.zeros(Nat.mul(n_ctx, d)), K.zeros(Nat.mul(n_ctx, d)), ck, cv}, x}

def c1(+t: Nat, +d: Nat, +heads: Nat, +n_ctx: Nat, l: M.DecL, x: Array<F32>) -> C1:
  match l:
    case M.DecL{+ln1w, +ln1b, attn, +ln2w, +ln2b, cross, +ln3w, +ln3b, m1w, +m1b, m2w, +m2b}:
      c1.fin(n_ctx, d, ln1w, ln1b, attn, ln2w, ln2b, ln3w, ln3b, m1w, m1b, m2w, m2b, xk(t, d, heads, cross, x))

type CI is Type:
  CI{ls: List<&1, M.DecL>, cs: List<&1, LC>, x: Array<F32>}

def ci.cons(l: M.DecL, c: LC, r: CI) -> CI:
  match r:
    case CI{ls, cs, x}:
      CI{l <> ls, c <> cs, x}

def caches.at(+t: Nat, +d: Nat, +heads: Nat, +n_ctx: Nat, rest: List<&1, M.DecL>, r: C1) -> CI:
  match rest r:
    case Nil{} C1{l, c, x}:
      CI{[l], [c], x}
    case Con{l2, more} C1{l, c, x}:
      ci.cons(l, c, caches.at(t, d, heads, n_ctx, more, c1(t, d, heads, n_ctx, l2, x)))

def caches(+t: Nat, +d: Nat, +heads: Nat, +n_ctx: Nat, ls: List<&1, M.DecL>, x: Array<F32>) -> CI:
  match ls:
    case Nil{}:
      CI{Nil{}, Nil{}, x}
    case Con{l, rest}:
      caches.at(t, d, heads, n_ctx, rest, c1(t, d, heads, n_ctx, l, x))

# ---- self-attention at position p

# a head's scores against the rows 0 .. rows - 1 of the keys, into sc[h rows ..]; g = G{q, sk, sc}
def self.sc(hs: Nat, +rows: Nat, +d: Nat, +hd: Nat, +h: U32, g: TA.G) -> TA.G:
  match hs:
    case 0n:
      g
    case 1n+r:
      self.sc(r, rows, d, hd, (h + 1 : U32), K.dots(rows, hd, K.um(h, K.u(hd)), 0, 1, K.um(h, K.u(hd)), K.u(d), 1, K.um(h, K.u(rows)), g))

# a head's weights times its columns of the values, into att[h hd ..]; g = G{sc, sv, att}
def self.av(hs: Nat, +rows: Nat, +d: Nat, +hd: Nat, +h: U32, g: TA.G) -> TA.G:
  match hs:
    case 0n:
      g
    case 1n+r:
      self.av(r, rows, d, hd, (h + 1 : U32), K.dots(hd, rows, K.um(h, K.u(rows)), 0, 1, K.um(h, K.u(hd)), 1, K.u(d), K.um(h, K.u(hd)), g))

type SR is Type:
  SR{a: M.DAttn, sk: Array<F32>, sv: Array<F32>, x: Array<F32>}

def self.g(+d: Nat, qkv: Array<TA.T8>, +qkvb: List<&2, F32>, +ob: List<&2, F32>, sk: Array<F32>, sv: Array<F32>, x: Array<F32>, r: MV.R8) -> SR:
  match r:
    case MV.R8{ow, o}:
      SR{M.DAttn{qkv, qkvb, ow, ob}, sk, sv, K.p2.a(K.add(d, 0, 0, x, o))}

def self.f(+d: Nat, qkv: Array<TA.T8>, +qkvb: List<&2, F32>, ow: Array<TA.T8>, +ob: List<&2, F32>, sk: Array<F32>, x: Array<F32>, g: TA.G) -> SR:
  match g:
    case TA.G{sc, sv, att}:
      self.g(d, qkv, qkvb, ob, sk, sv, x, MV.mvb8(0n, d, d, ob, ow, att))

def self.e(+rows: Nat, +d: Nat, +hd: Nat, +heads: Nat, qkv: Array<TA.T8>, +qkvb: List<&2, F32>, ow: Array<TA.T8>, +ob: List<&2, F32>, sv: Array<F32>, x: Array<F32>, g: TA.G) -> SR:
  match g:
    case TA.G{q, sk, sc}:
      self.f(d, qkv, qkvb, ow, ob, sk, x, self.av(heads, rows, d, hd, 0, TA.G{K.softmax.rows(heads, rows, K.u(rows), 0, sc), sv, K.zeros(d)}))

def self.d(+rows: Nat, +d: Nat, +hd: Nat, +heads: Nat, qkv: Array<TA.T8>, +qkvb: List<&2, F32>, ow: Array<TA.T8>, +ob: List<&2, F32>, sk: Array<F32>, x: Array<F32>, p: TA.P2) -> SR:
  match p:
    case TA.P2{y, sv}:
      self.e(rows, d, hd, heads, qkv, qkvb, ow, ob, sv, x, self.sc(heads, rows, d, hd, 0, TA.G{K.scale(d, 0, (1.0 / F32.sqrt(F32.from_nat(hd)) : F32), y), sk, K.zeros(Nat.mul(heads, rows))}))

def self.c(+rows: Nat, +d: Nat, +hd: Nat, +heads: Nat, qkv: Array<TA.T8>, +qkvb: List<&2, F32>, ow: Array<TA.T8>, +ob: List<&2, F32>, sv: Array<F32>, x: Array<F32>, p: TA.P2) -> SR:
  match p:
    case TA.P2{y, sk}:
      self.d(rows, d, hd, heads, qkv, qkvb, ow, ob, sk, x, K.copy(d, K.u(Nat.mul(2n, d)), 1, K.u(Nat.mul(Nat.sub(rows, 1n), d)), 1, y, sv))

def self.b(+rows: Nat, +d: Nat, +hd: Nat, +heads: Nat, +qkvb: List<&2, F32>, ow: Array<TA.T8>, +ob: List<&2, F32>, sk: Array<F32>, sv: Array<F32>, x: Array<F32>, r: MV.R8) -> SR:
  match r:
    case MV.R8{qkv, y}:
      self.c(rows, d, hd, heads, qkv, qkvb, ow, ob, sv, x, K.copy(d, K.u(d), 1, K.u(Nat.mul(Nat.sub(rows, 1n), d)), 1, y, sk))

def self.a(+rows: Nat, +d: Nat, +hd: Nat, +heads: Nat, +lnw: List<&2, F32>, +lnb: List<&2, F32>, qkv: Array<TA.T8>, +qkvb: List<&2, F32>, ow: Array<TA.T8>, +ob: List<&2, F32>, sk: Array<F32>, sv: Array<F32>, p: TA.P2) -> SR:
  match p:
    case TA.P2{x, h}:
      self.b(rows, d, hd, heads, qkvb, ow, ob, sk, sv, x, MV.mvb8(0n, Nat.mul(3n, d), d, qkvb, qkv, K.layer.norm(1n, d, lnw, lnb, h)))

# x + self-attention(ln(x)) for the position rows - 1, whose key and value go to row rows - 1 of sk, sv
def self(+rows: Nat, +d: Nat, +hd: Nat, +heads: Nat, +lnw: List<&2, F32>, +lnb: List<&2, F32>, a: M.DAttn, sk: Array<F32>, sv: Array<F32>, x: Array<F32>) -> SR:
  match a:
    case M.DAttn{qkv, +qkvb, ow, +ob}:
      self.a(rows, d, hd, heads, lnw, lnb, qkv, qkvb, ow, ob, sk, sv, K.copy(d, 0, 1, 0, 1, x, K.zeros(d)))

# ---- cross-attention

# what the heads share: the query (already scaled) as `heads` lines of hd, the keys by head, the values
# by column, all in cells of 8
type XS is Type:
  XS{t: Nat, hd: Nat, q: Array<TA.T8>, ck: Array<TA.T8>, cv: Array<TA.T8>}

type XH is Type:
  XH{q: Array<TA.T8>, ck: Array<TA.T8>, cv: Array<TA.T8>, y: Array<F32>}

def xh.b(q: Array<TA.T8>, ck: Array<TA.T8>, g: TA.TG) -> XH:
  match g:
    case TA.TG{w, cv, y}:
      XH{q, ck, cv, y}

# sc: the head's scores over the T positions; its weights (their softmax) against the head's hd lines
# of the values, into y[h hd ..]
def xh.a(+t: Nat, +hd: Nat, +h: U32, cv: Array<TA.T8>, y: Array<F32>, g: TA.TG) -> XH:
  match g:
    case TA.TG{q, ck, sc}:
      xh.b(q, ck, TA.t8_cols(False{}, hd, K.cells(t), K.u(K.cells(t)), Nat.mod(t, 4n), 0, K.um(h, K.u(hd)), K.um(h, K.u(hd)), TA.TG{K.pack(1n, t, K.softmax(t, 0, sc)), cv, y}))

# heads h .. h + n - 1: softmax(q_h · keys_h) · values_h into y[h hd ..]
def xh.go(n: Nat, +t: Nat, +hd: Nat, +h: U32, r: XH) -> Array<F32>:
  match n r:
    case 0n XH{q, ck, cv, y}:
      y
    case 1n+p XH{q, ck, cv, y}:
      xh.go(p, t, hd, (h + 1 : U32), xh.a(t, hd, h, cv, y, TA.t8_cols(False{}, t, K.cells(hd), K.u(K.cells(hd)), Nat.mod(hd, 4n), h, K.um(h, K.u(t)), 0, TA.TG{q, ck, K.zeros(t)})))

def x.leaf(s: XS, +i0: U32, +n: Nat, y: Array<F32>) -> Array<F32>:
  match s:
    case XS{+t, +hd, q, ck, cv}:
      xh.go(n, t, hd, i0, XH{q, ck, cv, y})

type XR is Type:
  XR{c: M.Cross, ck: Array<TA.T8>, cv: Array<TA.T8>, x: Array<F32>}

def crs.e(+d: Nat, qw: Array<TA.T8>, +qb: List<&2, F32>, kv: Array<F32>, +kvb: List<&2, F32>, +ob: List<&2, F32>, ck: Array<TA.T8>, cv: Array<TA.T8>, x: Array<F32>, r: MV.R8) -> XR:
  match r:
    case MV.R8{ow, o}:
      XR{M.Cross{qw, qb, kv, kvb, ow, ob}, ck, cv, K.p2.a(K.add(d, 0, 0, x, o))}

def crs.d(+d: Nat, qw: Array<TA.T8>, +qb: List<&2, F32>, kv: Array<F32>, +kvb: List<&2, F32>, ow: Array<TA.T8>, +ob: List<&2, F32>, x: Array<F32>, r: XS & Array<F32>) -> XR:
  match r:
    case Tuple{XS{t, hd, q, ck, cv}, att}:
      crs.e(d, qw, qb, kv, kvb, ob, ck, cv, x, MV.mvb8(0n, d, d, ob, ow, att))

def crs.c(+t: Nat, +d: Nat, +hd: Nat, +heads: Nat, +qb: List<&2, F32>, kv: Array<F32>, +kvb: List<&2, F32>, ow: Array<TA.T8>, +ob: List<&2, F32>, ck: Array<TA.T8>, cv: Array<TA.T8>, x: Array<F32>, r: MV.R8) -> XR:
  match r:
    case MV.R8{qw, q}:
      crs.d(d, qw, qb, kv, kvb, ow, ob, x, Par.run(~XS, ~(s => i0 => n => y => x.leaf(s, i0, n, y)), Par.depth(heads, 1n), heads, XS{t, hd, K.pack(heads, hd, K.scale(d, 0, (1.0 / F32.sqrt(F32.from_nat(hd)) : F32), q)), ck, cv}, K.zeros(d)))

def crs.b(+t: Nat, +d: Nat, +hd: Nat, +heads: Nat, +lnw: List<&2, F32>, +lnb: List<&2, F32>, qw: Array<TA.T8>, +qb: List<&2, F32>, kv: Array<F32>, +kvb: List<&2, F32>, ow: Array<TA.T8>, +ob: List<&2, F32>, ck: Array<TA.T8>, cv: Array<TA.T8>, p: TA.P2) -> XR:
  match p:
    case TA.P2{x, h}:
      crs.c(t, d, hd, heads, qb, kv, kvb, ow, ob, ck, cv, x, MV.mvb8(0n, d, d, qb, qw, K.layer.norm(1n, d, lnw, lnb, h)))

# x + cross-attention(ln(x)) over the encoder's T positions
def crs(+t: Nat, +d: Nat, +hd: Nat, +heads: Nat, +lnw: List<&2, F32>, +lnb: List<&2, F32>, c: M.Cross, ck: Array<TA.T8>, cv: Array<TA.T8>, x: Array<F32>) -> XR:
  match c:
    case M.Cross{qw, +qb, kv, +kvb, ow, +ob}:
      crs.b(t, d, hd, heads, lnw, lnb, qw, qb, kv, kvb, ow, ob, ck, cv, K.copy(d, 0, 1, 0, 1, x, K.zeros(d)))

# ---- the MLP

type MR is Type:
  MR{m1w: Array<TA.T8>, m2w: Array<TA.T8>, x: Array<F32>}

def mlp.c(+d: Nat, m1w: Array<TA.T8>, x: Array<F32>, r: MV.R8) -> MR:
  match r:
    case MV.R8{m2w, o}:
      MR{m1w, m2w, K.p2.a(K.add(d, 0, 0, x, o))}

def mlp.b(+d: Nat, +f: Nat, m2w: Array<TA.T8>, +m2b: List<&2, F32>, x: Array<F32>, r: MV.R8) -> MR:
  match r:
    case MV.R8{m1w, m}:
      mlp.c(d, m1w, x, MV.mvb8(0n, d, f, m2b, m2w, K.gelu.all(f, m)))

def mlp.a(+d: Nat, +f: Nat, +lnw: List<&2, F32>, +lnb: List<&2, F32>, m1w: Array<TA.T8>, +m1b: List<&2, F32>, m2w: Array<TA.T8>, +m2b: List<&2, F32>, p: TA.P2) -> MR:
  match p:
    case TA.P2{x, h}:
      mlp.b(d, f, m2w, m2b, x, MV.mvb8(0n, f, d, m1b, m1w, K.layer.norm(1n, d, lnw, lnb, h)))

# x + mlp(ln(x))
def mlp(+d: Nat, +lnw: List<&2, F32>, +lnb: List<&2, F32>, m1w: Array<TA.T8>, +m1b: List<&2, F32>, m2w: Array<TA.T8>, +m2b: List<&2, F32>, x: Array<F32>) -> MR:
  mlp.a(d, List.length(&2, F32, m1b), lnw, lnb, m1w, m1b, m2w, m2b, K.copy(d, 0, 1, 0, 1, x, K.zeros(d)))

# ---- a layer at position p

type LW is Type:
  LW{l: M.DecL, c: LC, x: Array<F32>}

def layer.c(+ln1w: List<&2, F32>, +ln1b: List<&2, F32>, attn: M.DAttn, +ln2w: List<&2, F32>, +ln2b: List<&2, F32>, cross: M.Cross, +ln3w: List<&2, F32>, +ln3b: List<&2, F32>, +m1b: List<&2, F32>, +m2b: List<&2, F32>, sk: Array<F32>, sv: Array<F32>, ck: Array<TA.T8>, cv: Array<TA.T8>, r: MR) -> LW:
  match r:
    case MR{m1w, m2w, x}:
      LW{M.DecL{ln1w, ln1b, attn, ln2w, ln2b, cross, ln3w, ln3b, m1w, m1b, m2w, m2b}, LC{sk, sv, ck, cv}, x}

def layer.b(+d: Nat, +ln1w: List<&2, F32>, +ln1b: List<&2, F32>, attn: M.DAttn, +ln2w: List<&2, F32>, +ln2b: List<&2, F32>, +ln3w: List<&2, F32>, +ln3b: List<&2, F32>, m1w: Array<TA.T8>, +m1b: List<&2, F32>, m2w: Array<TA.T8>, +m2b: List<&2, F32>, sk: Array<F32>, sv: Array<F32>, r: XR) -> LW:
  match r:
    case XR{cross, ck, cv, x}:
      layer.c(ln1w, ln1b, attn, ln2w, ln2b, cross, ln3w, ln3b, m1b, m2b, sk, sv, ck, cv, mlp(d, ln3w, ln3b, m1w, m1b, m2w, m2b, x))

def layer.a(+t: Nat, +d: Nat, +hd: Nat, +heads: Nat, +ln1w: List<&2, F32>, +ln1b: List<&2, F32>, +ln2w: List<&2, F32>, +ln2b: List<&2, F32>, cross: M.Cross, +ln3w: List<&2, F32>, +ln3b: List<&2, F32>, m1w: Array<TA.T8>, +m1b: List<&2, F32>, m2w: Array<TA.T8>, +m2b: List<&2, F32>, ck: Array<TA.T8>, cv: Array<TA.T8>, r: SR) -> LW:
  match r:
    case SR{attn, sk, sv, x}:
      layer.b(d, ln1w, ln1b, attn, ln2w, ln2b, ln3w, ln3b, m1w, m1b, m2w, m2b, sk, sv, crs(t, d, hd, heads, ln2w, ln2b, cross, ck, cv, x))

def layer(+p: Nat, +t: Nat, +d: Nat, +hd: Nat, +heads: Nat, l: M.DecL, c: LC, x: Array<F32>) -> LW:
  match l c:
    case M.DecL{+ln1w, +ln1b, attn, +ln2w, +ln2b, cross, +ln3w, +ln3b, m1w, +m1b, m2w, +m2b} LC{sk, sv, ck, cv}:
      layer.a(t, d, hd, heads, ln1w, ln1b, ln2w, ln2b, cross, ln3w, ln3b, m1w, m1b, m2w, m2b, ck, cv, self(Nat.add(p, 1n), d, hd, heads, ln1w, ln1b, attn, sk, sv, x))

type LS is Type:
  LS{ls: List<&1, M.DecL>, cs: List<&1, LC>, x: Array<F32>}

def ls.cons(l: M.DecL, c: LC, r: LS) -> LS:
  match r:
    case LS{ls, cs, x}:
      LS{l <> ls, c <> cs, x}

def layers.at(+p: Nat, +t: Nat, +d: Nat, +hd: Nat, +heads: Nat, ls: List<&1, M.DecL>, cs: List<&1, LC>, r: LW) -> LS:
  match ls cs r:
    case Con{l2, lm} Con{c2, cm} LW{l, c, x}:
      ls.cons(l, c, layers.at(p, t, d, hd, heads, lm, cm, layer(p, t, d, hd, heads, l2, c2, x)))
    case _ _ LW{l, c, x}:
      LS{[l], [c], x}

def layers(+p: Nat, +t: Nat, +d: Nat, +hd: Nat, +heads: Nat, ls: List<&1, M.DecL>, cs: List<&1, LC>, x: Array<F32>) -> LS:
  match ls cs:
    case Con{l, lm} Con{c, cm}:
      layers.at(p, t, d, hd, heads, lm, cm, layer(p, t, d, hd, heads, l, c, x))
    case _ _:
      LS{Nil{}, Nil{}, x}

# ---- a position

# the decoder and its layers' caches
type DS is Type:
  DS{dec: M.Dec, cs: List<&1, LC>}

# out: the logits over the vocabulary when they were asked for, else the last x (d numbers)
type SO is Type:
  SO{s: DS, out: Array<F32>}

def ready.fin(tok: Array<F32>, tok8: Array<TA.T8>, pos: Array<F32>, +lnw: List<&2, F32>, +lnb: List<&2, F32>, r: CI) -> DS:
  match r:
    case CI{ls, cs, x}:
      DS{M.Dec{tok, tok8, pos, ls, lnw, lnb}, cs}

# the decoder ready for a window: its layers' caches made from the encoder's output x (T x d)
def ready(+t: Nat, +d: Nat, +heads: Nat, +n_ctx: Nat, dec: M.Dec, x: Array<F32>) -> DS:
  match dec:
    case M.Dec{tok, tok8, pos, ls, +lnw, +lnb}:
      ready.fin(tok, tok8, pos, lnw, lnb, caches(t, d, heads, n_ctx, ls, x))

def step.d(tok: Array<F32>, pos: Array<F32>, ls: List<&1, M.DecL>, cs: List<&1, LC>, +lnw: List<&2, F32>, +lnb: List<&2, F32>, r: MV.R8) -> SO:
  match r:
    case MV.R8{tok8, logits}:
      SO{DS{M.Dec{tok, tok8, pos, ls, lnw, lnb}, cs}, logits}

# the logits: the rows of the token embedding in tasks of 512 rows or more (at most 64)
def step.c(want: Bool, +d: Nat, +nv: Nat, +lnw: List<&2, F32>, +lnb: List<&2, F32>, tok: Array<F32>, tok8: Array<TA.T8>, pos: Array<F32>, r: LS) -> SO:
  match want r:
    case True{} LS{ls, cs, x}:
      step.d(tok, pos, ls, cs, lnw, lnb, MV.mv8(Par.depth(nv, 512n), nv, d, tok8, K.layer.norm(1n, d, lnw, lnb, x)))
    case False{} LS{ls, cs, x}:
      SO{DS{M.Dec{tok, tok8, pos, ls, lnw, lnb}, cs}, x}

def step.b(want: Bool, +p: Nat, +t: Nat, +d: Nat, +heads: Nat, +nv: Nat, +lnw: List<&2, F32>, +lnb: List<&2, F32>, tok: Array<F32>, tok8: Array<TA.T8>, ls: List<&1, M.DecL>, cs: List<&1, LC>, p2: TA.P2) -> SO:
  match p2:
    case TA.P2{x, pos}:
      step.c(want, d, nv, lnw, lnb, tok, tok8, pos, layers(p, t, d, Nat.div(d, heads), heads, ls, cs, x))

def step.a(want: Bool, +p: Nat, +t: Nat, +d: Nat, +heads: Nat, +nv: Nat, +lnw: List<&2, F32>, +lnb: List<&2, F32>, tok8: Array<TA.T8>, pos: Array<F32>, ls: List<&1, M.DecL>, cs: List<&1, LC>, p2: TA.P2) -> SO:
  match p2:
    case TA.P2{tok, x}:
      step.b(want, p, t, d, heads, nv, lnw, lnb, tok, tok8, ls, cs, K.add(d, 0, K.u(Nat.mul(p, d)), x, pos))

# the token `id` at position p: the caches take its keys and values, and (want) the logits of the next
# token come back
def step(want: Bool, +p: Nat, +id: U32, +t: Nat, +d: Nat, +heads: Nat, +nv: Nat, s: DS) -> SO:
  match s:
    case DS{M.Dec{tok, tok8, pos, ls, +lnw, +lnb}, cs}:
      step.a(want, p, t, d, heads, nv, lnw, lnb, tok8, pos, ls, cs, K.copy(d, K.um(id, K.u(d)), 1, 0, 1, tok, K.zeros(d)))

def last(xs: List<&2, U32>) -> Bool:
  match xs:
    case Nil{}:
      True{}
    case Con{h, t}:
      False{}

def feed.at(ids: List<&2, U32>, +p: Nat, +t: Nat, +d: Nat, +heads: Nat, +nv: Nat, r: SO) -> SO:
  match ids r:
    case Nil{} SO{s, out}:
      SO{s, out}
    case Con{+id, +rest} SO{s, out}:
      feed.at(rest, Nat.add(p, 1n), t, d, heads, nv, step(last(rest), p, id, t, d, heads, nv, s))

# the tokens `ids` at the positions from p: the logits after the last one
def feed(+p: Nat, ids: List<&2, U32>, +t: Nat, +d: Nat, +heads: Nat, +nv: Nat, s: DS) -> SO:
  feed.at(ids, p, t, d, heads, nv, SO{s, K.zeros(1n)})
