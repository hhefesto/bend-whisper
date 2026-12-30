# Encoder: Whisper's audio encoder on one 30 s window of the spectrogram.
#
#   x = gelu(conv1(mel)); x = gelu(conv2(x)) (stride 2); x = x + positions;
#   each block: x = x + attn(ln1(x)); x = x + mlp(ln2(x));   then ln_post(x).
#
# Everything is frame-major: row t of an array is position t. A convolution of kernel 3 is one product
# whose row t is the dot of the weights (laid out (out, 3, in), Model.bend) with the 3 input frames from
# t * stride of the input padded by one zero frame, so the window slides and nothing is unfolded.
#
# In parallel (Par.range; a leaf copies its rows into its own arrays, computes with Kernel's sequential
# loops, and writes its rows of the result):
#   - the positions: both convolutions, ln1 and the q | k | v product, the output projection and the MLP;
#   - the heads: a head's scores (T x T), their softmax and the weighted sum of its values.
# What is not parallel: the blocks, each needing the last one's result, and the three phases in a block.
# The numbers do not depend on the split: each row, and each head, is computed alone.
import Base
import bend-ml-tensor-array@0.1.21.0/main.bend as TA
import ./Kernel.bend as K
import ./Par.bend as Par
import ./Model.bend as M

# ---- convolution

# what a convolution's leaves share: the padded input ((rows + 2) x cin), the weights (cout x 3 cin),
# the bias, and the sizes
type CS is Type:
  CS{cin: Nat, cout: Nat, stride: Nat, xp: Array<F32>, w: Array<F32>, b: List<&2, F32>}

# output rows i0 .. i0 + n - 1: gelu(window · W^T + b)
def conv.leaf(s: CS, +i0: U32, +n: Nat, y: Array<F32>) -> Array<F32>:
  match s n:
    case _ 0n:
      y
    case CS{+cin, +cout, +stride, xp, w, +b} 1n+p:
      K.put(Nat.mul(1n+p, cout), (i0 * K.u(cout) : U32), K.gelu.all(Nat.mul(1n+p, cout), TA.bias_rows(1n+p, 0, K.u(cout), b, K.g.c(TA.gemm_any(False{}, 0n, 1n+p, cout, Nat.mul(3n, cin), K.u(Nat.mul(stride, cin)), 1, 1, K.u(Nat.mul(3n, cin)), K.slice(Nat.add(Nat.mul(Nat.mul(p, stride), cin), Nat.mul(3n, cin)), (i0 * K.u(Nat.mul(stride, cin)) : U32), xp), w, K.zeros(Nat.mul(1n+p, cout)))))), y)

type CR is Type:
  CR{w: Array<F32>, y: Array<F32>}

def conv.fin(r: CS & Array<F32>) -> CR:
  match r:
    case Tuple{CS{cin, cout, stride, xp, w, b}, y}:
      CR{w, y}

# `rows` output rows of the convolution of xp ((rows * stride + 2) frames of cin, the first and last zero)
def conv(+rows: Nat, +cin: Nat, +cout: Nat, +stride: Nat, xp: Array<F32>, w: Array<F32>, b: List<&2, F32>) -> CR:
  conv.fin(Par.run(~CS, ~(s => i0 => n => y => conv.leaf(s, i0, n, y)), Par.depth(rows, 40n), rows, CS{cin, cout, stride, xp, w, b}, K.zeros(Nat.mul(rows, cout))))

# ---- a block

# what a block's leaves share: T positions of d numbers in `heads` heads, two inputs, the block's weights
type ES is Type:
  ES{t: Nat, d: Nat, heads: Nat, x: Array<F32>, y: Array<F32>, l: M.EncL}

# phase A, rows i0 .. i0 + n - 1: ln1, then q | k | v in one product (3 d numbers a row)
def a.leaf(s: ES, +i0: U32, +n: Nat, out: Array<F32>) -> Array<F32>:
  match s n:
    case _ 0n:
      out
    case ES{t, +d, heads, x, y, M.EncL{+ln1w, +ln1b, M.Attn{qkv, +qkvb, ow, ob}, ln2w, ln2b, m1w, m1b, m2w, m2b}} 1n+p:
      K.put(Nat.mul(1n+p, Nat.mul(3n, d)), (i0 * K.u(Nat.mul(3n, d)) : U32), K.p2.b(K.linear(1n+p, d, Nat.mul(3n, d), qkvb, K.layer.norm(1n+p, d, ln1w, ln1b, K.slice(Nat.mul(1n+p, d), (i0 * K.u(d) : U32), x)), qkv)), out)

# phase B, one head: its q, k and v columns of the q | k | v rows (x), softmax(q k^T / sqrt(hd)) v,
# written into the head's columns of out (T x d); answers P2{x, out}
def head.d(+t: Nat, +d: Nat, +hd: Nat, +h: U32, out: Array<F32>, q: Array<F32>, k: Array<F32>, p: TA.P2) -> TA.P2:
  match p:
    case TA.P2{x, v}:
      TA.P2{x, K.p2.b(K.copy.rows(t, hd, 0, K.u(hd), (h * K.u(hd) : U32), K.u(d), TA.P2{K.g.c(K.mul.nn(t, t, hd, K.softmax.rows(t, t, K.u(t), 0, K.g.c(K.mul.nt(t, hd, t, K.scale(Nat.mul(t, hd), 0, (1.0 / F32.sqrt(F32.from_nat(hd)) : F32), q), k))), v)), out}))}

def head.c(+t: Nat, +d: Nat, +hd: Nat, +h: U32, out: Array<F32>, q: Array<F32>, p: TA.P2) -> TA.P2:
  match p:
    case TA.P2{x, k}:
      head.d(t, d, hd, h, out, q, k, K.copy.rows(t, hd, ((2 * K.u(d) : U32) + (h * K.u(hd) : U32) : U32), (3 * K.u(d) : U32), 0, K.u(hd), TA.P2{x, K.zeros(Nat.mul(t, hd))}))

def head.b(+t: Nat, +d: Nat, +hd: Nat, +h: U32, out: Array<F32>, p: TA.P2) -> TA.P2:
  match p:
    case TA.P2{x, q}:
      head.c(t, d, hd, h, out, q, K.copy.rows(t, hd, (K.u(d) + (h * K.u(hd) : U32) : U32), (3 * K.u(d) : U32), 0, K.u(hd), TA.P2{x, K.zeros(Nat.mul(t, hd))}))

def head(+t: Nat, +d: Nat, +hd: Nat, +h: U32, x: Array<F32>, out: Array<F32>) -> TA.P2:
  head.b(t, d, hd, h, out, K.copy.rows(t, hd, (h * K.u(hd) : U32), (3 * K.u(d) : U32), 0, K.u(hd), TA.P2{x, K.zeros(Nat.mul(t, hd))}))

def heads.go(n: Nat, +t: Nat, +d: Nat, +hd: Nat, +h: U32, p: TA.P2) -> TA.P2:
  match n p:
    case 0n TA.P2{x, out}:
      TA.P2{x, out}
    case 1n+q TA.P2{x, out}:
      heads.go(q, t, d, hd, (h + 1 : U32), head(t, d, hd, h, x, out))

# phase B, heads i0 .. i0 + n - 1
def b.leaf(s: ES, +i0: U32, +n: Nat, out: Array<F32>) -> Array<F32>:
  match s:
    case ES{+t, +d, +heads, x, y, l}:
      K.p2.b(heads.go(n, t, d, Nat.div(d, heads), i0, TA.P2{x, out}))

# phase C, rows i0 .. i0 + n - 1: x1 = x + (att · Wo^T + bo), then x1 + mlp(ln2(x1))
def c.fin(+n: Nat, +d: Nat, +f: Nat, +i0: U32, out: Array<F32>, ln2w: List<&2, F32>, ln2b: List<&2, F32>, m1w: Array<F32>, m1b: List<&2, F32>, m2w: Array<F32>, m2b: List<&2, F32>, p: TA.P2) -> Array<F32>:
  match p:
    case TA.P2{x1, c}:
      K.put(Nat.mul(n, d), (i0 * K.u(d) : U32), K.p2.a(K.add(Nat.mul(n, d), 0, 0, x1, K.p2.b(K.linear(n, f, d, m2b, K.gelu.all(Nat.mul(n, f), K.p2.b(K.linear(n, d, f, m1b, K.layer.norm(n, d, ln2w, ln2b, c), m1w))), m2w)))), out)

def c.leaf(s: ES, +i0: U32, +n: Nat, out: Array<F32>) -> Array<F32>:
  match s n:
    case _ 0n:
      out
    case ES{t, +d, heads, x, y, M.EncL{ln1w, ln1b, M.Attn{qkv, qkvb, ow, +ob}, +ln2w, +ln2b, m1w, +m1b, m2w, +m2b}} 1n+p:
      c.fin(1n+p, d, List.length(&2, F32, m1b), i0, out, ln2w, ln2b, m1w, m1b, m2w, m2b, K.copy(Nat.mul(1n+p, d), 0, 1, 0, 1, K.p2.a(K.add(Nat.mul(1n+p, d), 0, 0, K.slice(Nat.mul(1n+p, d), (i0 * K.u(d) : U32), x), K.p2.b(K.linear(1n+p, d, d, ob, K.slice(Nat.mul(1n+p, d), (i0 * K.u(d) : U32), y), ow)))), K.zeros(Nat.mul(1n+p, d))))

# a block's result: its weights handed back, and the new x
type BR is Type:
  BR{l: M.EncL, x: Array<F32>}

def block.d(r: ES & Array<F32>) -> BR:
  match r:
    case Tuple{ES{t, d, heads, x, y, l}, x2}:
      BR{l, x2}

def block.c(x: Array<F32>, r: ES & Array<F32>) -> BR:
  match r:
    case Tuple{ES{+t, +d, +heads, qkv, y, l}, att}:
      block.d(Par.run(~ES, ~(s => i0 => n => o => c.leaf(s, i0, n, o)), Par.depth(t, 40n), t, ES{t, d, heads, x, att, l}, K.zeros(Nat.mul(t, d))))

def block.b(r: ES & Array<F32>) -> BR:
  match r:
    case Tuple{ES{+t, +d, +heads, x, y, l}, qkv}:
      block.c(x, Par.run(~ES, ~(s => i0 => n => o => b.leaf(s, i0, n, o)), 3n, heads, ES{t, d, heads, qkv, y, l}, K.zeros(Nat.mul(t, d))))

def block(+t: Nat, +d: Nat, +heads: Nat, l: M.EncL, x: Array<F32>) -> BR:
  block.b(Par.run(~ES, ~(s => i0 => n => o => a.leaf(s, i0, n, o)), Par.depth(t, 40n), t, ES{t, d, heads, x, K.zeros(1n), l}, K.zeros(Nat.mul(t, Nat.mul(3n, d)))))

# the blocks in order: the layers handed back (in order) and the last x
type LR is Type:
  LR{ls: List<&1, M.EncL>, x: Array<F32>}

def cons(l: M.EncL, r: LR) -> LR:
  match r:
    case LR{ls, x}:
      LR{l <> ls, x}

def blocks.at(+t: Nat, +d: Nat, +heads: Nat, rest: List<&1, M.EncL>, r: BR) -> LR:
  match rest r:
    case Nil{} BR{l, x}:
      LR{[l], x}
    case Con{l2, more} BR{l, x}:
      cons(l, blocks.at(t, d, heads, more, block(t, d, heads, l2, x)))

def blocks(+t: Nat, +d: Nat, +heads: Nat, ls: List<&1, M.EncL>, x: Array<F32>) -> LR:
  match ls:
    case Nil{}:
      LR{Nil{}, x}
    case Con{l, rest}:
      blocks.at(t, d, heads, rest, block(t, d, heads, l, x))

# ---- the encoder

# the encoder handed back, the spectrogram's array handed back, and the T x d output
type ER is Type:
  ER{enc: M.Enc, mel: Array<F32>, out: Array<F32>}

def enc.e(+t: Nat, +d: Nat, c1w: Array<F32>, +c1b: List<&2, F32>, c2w: Array<F32>, +c2b: List<&2, F32>, pos: Array<F32>, +lnw: List<&2, F32>, +lnb: List<&2, F32>, mel: Array<F32>, r: LR) -> ER:
  match r:
    case LR{ls, x}:
      ER{M.Enc{c1w, c1b, c2w, c2b, pos, ls, lnw, lnb}, mel, K.layer.norm(t, d, lnw, lnb, x)}

def enc.d(+t: Nat, +d: Nat, +heads: Nat, c1w: Array<F32>, +c1b: List<&2, F32>, c2w: Array<F32>, +c2b: List<&2, F32>, ls: List<&1, M.EncL>, +lnw: List<&2, F32>, +lnb: List<&2, F32>, mel: Array<F32>, p: TA.P2) -> ER:
  match p:
    case TA.P2{x, pos}:
      enc.e(t, d, c1w, c1b, c2w, c2b, pos, lnw, lnb, mel, blocks(t, d, heads, ls, x))

def enc.c(+t: Nat, +d: Nat, +heads: Nat, c1w: Array<F32>, +c1b: List<&2, F32>, +c2b: List<&2, F32>, pos: Array<F32>, ls: List<&1, M.EncL>, +lnw: List<&2, F32>, +lnb: List<&2, F32>, mel: Array<F32>, r: CR) -> ER:
  match r:
    case CR{c2w, y2}:
      enc.d(t, d, heads, c1w, c1b, c2w, c2b, ls, lnw, lnb, mel, K.add(Nat.mul(t, d), 0, 0, y2, pos))

def enc.b(+t: Nat, +d: Nat, +heads: Nat, +c1b: List<&2, F32>, c2w: Array<F32>, +c2b: List<&2, F32>, pos: Array<F32>, ls: List<&1, M.EncL>, +lnw: List<&2, F32>, +lnb: List<&2, F32>, mel: Array<F32>, r: CR) -> ER:
  match r:
    case CR{c1w, y1}:
      enc.c(t, d, heads, c1w, c1b, c2b, pos, ls, lnw, lnb, mel, conv(t, d, d, 2n, K.put(Nat.mul(Nat.mul(2n, t), d), K.u(d), y1, K.zeros(Nat.mul(Nat.add(Nat.mul(2n, t), 2n), d))), c2w, c2b))

def enc.a(+t: Nat, +d: Nat, +heads: Nat, +n_mels: Nat, e: M.Enc, p: TA.P2) -> ER:
  match e p:
    case M.Enc{c1w, +c1b, c2w, +c2b, pos, ls, +lnw, +lnb} TA.P2{mel, xp}:
      enc.b(t, d, heads, c1b, c2w, c2b, pos, ls, lnw, lnb, mel, conv(Nat.mul(2n, t), n_mels, d, 1n, xp, c1w, c1b))

# the encoder's output for the 2 t frames of the spectrogram (n_len frames of n_mels) from frame `seek`;
# frames past the end are zeros, as in whisper.cpp
def encode(+t: Nat, +d: Nat, +heads: Nat, +n_mels: Nat, e: M.Enc, +n_len: Nat, mel: Array<F32>, +seek: Nat) -> ER:
  enc.a(t, d, heads, n_mels, e, K.copy(Nat.mul(Nat.min(Nat.mul(2n, t), Nat.sub(n_len, seek)), n_mels), K.u(Nat.mul(seek, n_mels)), 1, K.u(n_mels), 1, mel, K.zeros(Nat.mul(Nat.add(Nat.mul(2n, t), 2n), n_mels))))
