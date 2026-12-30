# Kernel: the numeric loops of the model, each over flat Array<F32> cells with explicit sizes and offsets.
#
# Every def here is plain affine Bend (no @unsafe): an array has one owner, so a loop hands its arrays
# back, and a read is carried to the next step as the pair Array.get answers (bend-ml-tensor-array's
# idiom). The matrix products are bend-ml-tensor-array's (TA.gemm_any: cells of 8, its fixed order of
# additions), so a product has the same bits on any thread count.
#
# A matrix is row-major: cell (i, j) of an n x m matrix at i*m + j. Nothing here is proved: F32 is
# measured against whisper.cpp (README, "Measured").
import Base
import bend-ml-tensor-array@0.1.21.0/main.bend as TA

# an array of zeros with room for n cells
def zeros(+n: Nat) -> Array<F32>:
  Array.new(F32, TA.cap_depth(n), 0.0)

def p2.a(p: TA.P2) -> Array<F32>:
  match p:
    case TA.P2{a, b}:
      a

def p2.b(p: TA.P2) -> Array<F32>:
  match p:
    case TA.P2{a, b}:
      b

def g.c(g: TA.G) -> Array<F32>:
  match g:
    case TA.G{a, b, c}:
      c

# ---- copy: dst[di + t*ds] = src[si + t*ss] for t < n; answers P2{src, dst}

def copy.go(n: Nat, +si: U32, +ss: U32, +di: U32, +ds: U32, dst: Array<F32>, r: Array<F32> & F32) -> TA.P2:
  match n r:
    case 0n Tuple{src, x}:
      TA.P2{src, dst}
    case 1n+p Tuple{src, x}:
      copy.go(p, (si + ss : U32), ss, (di + ds : U32), ds, Array.set(F32, dst, di, x), Array.get(F32, src, (si + ss : U32)))

def copy(n: Nat, +si: U32, +ss: U32, +di: U32, +ds: U32, src: Array<F32>, dst: Array<F32>) -> TA.P2:
  copy.go(n, si, ss, di, ds, dst, Array.get(F32, src, si))

# ---- add: a[i + t] = a[i + t] + b[j + t] for t < n; answers P2{a, b}

def add.go(n: Nat, +i: U32, +j: U32, ra: Array<F32> & F32, rb: Array<F32> & F32) -> TA.P2:
  match n ra rb:
    case 0n Tuple{a, x} Tuple{b, y}:
      TA.P2{a, b}
    case 1n+p Tuple{a, x} Tuple{b, y}:
      add.go(p, (i + 1 : U32), (j + 1 : U32), Array.get(F32, Array.set(F32, a, i, (x + y : F32)), (i + 1 : U32)), Array.get(F32, b, (j + 1 : U32)))

def add(n: Nat, +i: U32, +j: U32, a: Array<F32>, b: Array<F32>) -> TA.P2:
  add.go(n, i, j, Array.get(F32, a, i), Array.get(F32, b, j))

# ---- map: a[i + t] = f(a[i + t]) for t < n

def map.go(~f: F32 -> F32, n: Nat, +i: U32, r: Array<F32> & F32) -> Array<F32>:
  match n r:
    case 0n Tuple{a, x}:
      a
    case 1n+p Tuple{a, x}:
      map.go(~f, p, (i + 1 : U32), Array.get(F32, Array.set(F32, a, i, f(x)), (i + 1 : U32)))

def map(~f: F32 -> F32, n: Nat, +i: U32, a: Array<F32>) -> Array<F32>:
  map.go(~f, n, i, Array.get(F32, a, i))

# ---- scale: a[i + t] = a[i + t] * s for t < n

def scale.go(n: Nat, +i: U32, +s: F32, r: Array<F32> & F32) -> Array<F32>:
  match n r:
    case 0n Tuple{a, x}:
      a
    case 1n+p Tuple{a, x}:
      scale.go(p, (i + 1 : U32), s, Array.get(F32, Array.set(F32, a, i, (x * s : F32)), (i + 1 : U32)))

def scale(n: Nat, +i: U32, +s: F32, a: Array<F32>) -> Array<F32>:
  scale.go(n, i, s, Array.get(F32, a, i))

# ---- folds over a[i .. i + n - 1]: the sum, the largest, the sum of squares about a mean

def sum.go(n: Nat, +i: U32, acc: F32, r: Array<F32> & F32) -> Array<F32> & F32:
  match n r:
    case 0n Tuple{a, x}:
      (a, acc)
    case 1n+p Tuple{a, x}:
      sum.go(p, (i + 1 : U32), (acc + x : F32), Array.get(F32, a, (i + 1 : U32)))

def sum(n: Nat, +i: U32, a: Array<F32>) -> Array<F32> & F32:
  sum.go(n, i, 0.0, Array.get(F32, a, i))

def max.go(n: Nat, +i: U32, m: F32, r: Array<F32> & F32) -> Array<F32> & F32:
  match n r:
    case 0n Tuple{a, x}:
      (a, m)
    case 1n+p Tuple{a, x}:
      max.go(p, (i + 1 : U32), F32.max(m, x), Array.get(F32, a, (i + 1 : U32)))

def neg.inf() -> F32:
  F32.neg(F32.div(1.0, 0.0))

def max(n: Nat, +i: U32, a: Array<F32>) -> Array<F32> & F32:
  max.go(n, i, neg.inf(), Array.get(F32, a, i))

def sq(+x: F32) -> F32:
  (x * x : F32)

def var.go(n: Nat, +i: U32, +mean: F32, acc: F32, r: Array<F32> & F32) -> Array<F32> & F32:
  match n r:
    case 0n Tuple{a, x}:
      (a, acc)
    case 1n+p Tuple{a, x}:
      var.go(p, (i + 1 : U32), mean, (acc + sq((x - mean : F32)) : F32), Array.get(F32, a, (i + 1 : U32)))

# ---- softmax of the row a[i .. i + n - 1], in place: exp(x - max) over their sum (ggml's order: the max, the
# exponentials and their sum, then one scale by 1/sum)

def expm.go(n: Nat, +i: U32, +m: F32, r: Array<F32> & F32) -> Array<F32>:
  match n r:
    case 0n Tuple{a, x}:
      a
    case 1n+p Tuple{a, x}:
      expm.go(p, (i + 1 : U32), m, Array.get(F32, Array.set(F32, a, i, F32.exp((x - m : F32))), (i + 1 : U32)))

def softmax.c(n: Nat, +i: U32, r: Array<F32> & F32) -> Array<F32>:
  (a, s) = r
  scale(n, i, (1.0 / s : F32), a)

def softmax.b(+n: Nat, +i: U32, r: Array<F32> & F32) -> Array<F32>:
  (a, +m) = r
  softmax.c(n, i, sum(n, i, expm.go(n, i, m, Array.get(F32, a, i))))

def softmax(+n: Nat, +i: U32, a: Array<F32>) -> Array<F32>:
  softmax.b(n, i, max(n, i, a))

# softmax of each of `rows` rows of n cells, the first at i
def softmax.rows(rows: Nat, +n: Nat, +nu: U32, +i: U32, a: Array<F32>) -> Array<F32>:
  match rows:
    case 0n:
      a
    case 1n+p:
      softmax.rows(p, n, nu, (i + nu : U32), softmax(n, i, a))

# ---- layer norm of rows of n cells, in place, as ggml_norm then * w + b: mean, the squares about it, one scale
# 1/sqrt(var + eps), each cell times its weight plus its bias (ws, bs: n numbers each)

def ln.out(ws: List<&2, F32>, bs: List<&2, F32>, +i: U32, +mean: F32, +inv: F32, r: Array<F32> & F32) -> Array<F32>:
  match ws bs r:
    case Con{w, wt} Con{b, bt} Tuple{a, x}:
      ln.out(wt, bt, (i + 1 : U32), mean, inv, Array.get(F32, Array.set(F32, a, i, ((((x - mean : F32) * inv : F32) * w : F32) + b : F32)), (i + 1 : U32)))
    case _ _ Tuple{a, x}:
      a

def ln.c(+nf: F32, +eps: F32, +i: U32, +mean: F32, ws: List<&2, F32>, bs: List<&2, F32>, r: Array<F32> & F32) -> Array<F32>:
  (a, s2) = r
  ln.out(ws, bs, i, mean, (1.0 / F32.sqrt(((s2 / nf : F32) + eps : F32)) : F32), Array.get(F32, a, i))

def ln.b(+n: Nat, +nf: F32, +eps: F32, +i: U32, +mean: F32, ws: List<&2, F32>, bs: List<&2, F32>, a: Array<F32>) -> Array<F32>:
  ln.c(nf, eps, i, mean, ws, bs, var.go(n, i, mean, 0.0, Array.get(F32, a, i)))

def ln.a(+n: Nat, +nf: F32, +eps: F32, +i: U32, ws: List<&2, F32>, bs: List<&2, F32>, r: Array<F32> & F32) -> Array<F32>:
  (a, s) = r
  ln.b(n, nf, eps, i, (s / nf : F32), ws, bs, a)

def ln.row(+n: Nat, +nf: F32, +eps: F32, +i: U32, ws: List<&2, F32>, bs: List<&2, F32>, a: Array<F32>) -> Array<F32>:
  ln.a(n, nf, eps, i, ws, bs, sum(n, i, a))

def ln.rows(rows: Nat, +n: Nat, +nu: U32, +nf: F32, +eps: F32, +i: U32, +ws: List<&2, F32>, +bs: List<&2, F32>, a: Array<F32>) -> Array<F32>:
  match rows:
    case 0n:
      a
    case 1n+p:
      ln.rows(p, n, nu, nf, eps, (i + nu : U32), ws, bs, ln.row(n, nf, eps, i, ws, bs, a))

# layer norm with eps = 1e-5 (Whisper's) of `rows` rows of n cells from cell 0
def layer.norm(rows: Nat, +n: Nat, +ws: List<&2, F32>, +bs: List<&2, F32>, a: Array<F32>) -> Array<F32>:
  ln.rows(rows, n, U32.from_nat(n), F32.from_nat(n), 0.00001, 0, ws, bs, a)

# ---- GELU as ggml computes it: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))  (ggml also rounds x and the
# result to binary16 through a table; this is the formula at F32)

def gelu(+x: F32) -> F32:
  ((0.5 * x : F32) * (1.0 + F32.tanh((0.7978845608028654 * (x + (0.044715 * (x * (x * x : F32) : F32) : F32) : F32) : F32)) : F32) : F32)

def gelu.all(n: Nat, a: Array<F32>) -> Array<F32>:
  map(~(x => gelu(x)), n, 0, a)

# ---- products (bend-ml-tensor-array's gemm, sequential): answers G{a, b, c}

# C (n x m) = A (n x k) · B (m x k)^T: a weight matrix with one row per output
def mul.nt(+n: Nat, +k: Nat, +m: Nat, a: Array<F32>, b: Array<F32>) -> TA.G:
  TA.gemm_any(False{}, 0n, n, m, k, U32.from_nat(k), 1, 1, U32.from_nat(k), a, b, zeros(Nat.mul(n, m)))

# C (n x m) = A (n x k) · B (k x m)
def mul.nn(+n: Nat, +k: Nat, +m: Nat, a: Array<F32>, b: Array<F32>) -> TA.G:
  TA.gemm_any(False{}, 0n, n, m, k, U32.from_nat(k), 1, U32.from_nat(m), 1, a, b, zeros(Nat.mul(n, m)))

# x (n x k) through a linear layer: x · W^T + bias, W (m x k), bias m numbers; answers P2{W, y}
def linear.fin(n: Nat, +m: Nat, +bias: List<&2, F32>, g: TA.G) -> TA.P2:
  match g:
    case TA.G{a, b, c}:
      TA.P2{b, TA.bias_rows(n, 0, U32.from_nat(m), bias, c)}

def linear(+n: Nat, +k: Nat, +m: Nat, +bias: List<&2, F32>, x: Array<F32>, w: Array<F32>) -> TA.P2:
  linear.fin(n, m, bias, mul.nt(n, k, m, x, w))

# the same with no bias
def linear0.fin(g: TA.G) -> TA.P2:
  match g:
    case TA.G{a, b, c}:
      TA.P2{b, c}

def linear0(+n: Nat, +k: Nat, +m: Nat, x: Array<F32>, w: Array<F32>) -> TA.P2:
  linear0.fin(mul.nt(n, k, m, x, w))

# ---- lists and arrays

# the n cells from i as a list
def to.list.fin(al: TA.AL) -> List<&2, F32>:
  match al:
    case TA.AL{c, l}:
      l

def to.list(+n: Nat, +i: U32, a: Array<F32>) -> List<&2, F32>:
  match n:
    case 0n:
      Nil{}
    case 1n+p:
      to.list.fin(TA.read_l(p, (i + U32.from_nat(p) : U32), Nil{}, Array.get(F32, a, (i + U32.from_nat(p) : U32))))

# a list as an array of n cells (n: the list's length)
def of.list(+n: Nat, xs: List<&2, F32>) -> Array<F32>:
  TA.fill_list(xs, 0, zeros(n))

# ---- comparing: the largest |a[i + t si] - b[j + t sj]| for t < n, from m

def diff.go(n: Nat, +i: U32, +si: U32, +j: U32, +sj: U32, m: F32, ra: Array<F32> & F32, rb: Array<F32> & F32) -> (Array<F32> & Array<F32>) & F32:
  match n ra rb:
    case 0n Tuple{a, x} Tuple{b, y}:
      ((a, b), m)
    case 1n+p Tuple{a, x} Tuple{b, y}:
      diff.go(p, (i + si : U32), si, (j + sj : U32), sj, F32.max(m, F32.abs((x - y : F32))), Array.get(F32, a, (i + si : U32)), Array.get(F32, b, (j + sj : U32)))

def diff(n: Nat, +i: U32, +si: U32, +j: U32, +sj: U32, m: F32, a: Array<F32>, b: Array<F32>) -> (Array<F32> & Array<F32>) & F32:
  diff.go(n, i, si, j, sj, m, Array.get(F32, a, i), Array.get(F32, b, j))

# ---- copy.rows: `rows` runs of w cells, run r from src[si + r srow] to dst[di + r drow]; answers P2{src, dst}

def copy.rows(rows: Nat, +w: Nat, +si: U32, +srow: U32, +di: U32, +drow: U32, p: TA.P2) -> TA.P2:
  match rows p:
    case 0n TA.P2{src, dst}:
      TA.P2{src, dst}
    case 1n+q TA.P2{src, dst}:
      copy.rows(q, w, (si + srow : U32), srow, (di + drow : U32), drow, copy(w, si, 1, di, 1, src, dst))

# the n cells of src from si, in a new array
def slice(+n: Nat, +si: U32, src: Array<F32>) -> Array<F32>:
  p2.b(copy(n, si, 1, 0, 1, src, zeros(n)))

# the n cells of src from 0, written into dst from di; answers dst
def put(n: Nat, +di: U32, src: Array<F32>, dst: Array<F32>) -> Array<F32>:
  p2.b(copy(n, 0, 1, di, 1, src, dst))

def u(n: Nat) -> U32:
  U32.from_nat(n)

def um(a: U32, b: U32) -> U32:
  (a * b : U32)

def ua(a: U32, b: U32) -> U32:
  (a + b : U32)

# ---- dots: out[io + i] = sum over t < k of a[ia + i da + t sa] * b[ib + i db + t sb], for i < n;
# answers G{a, b, out}. One loop for a matrix · vector (rows of a against b), a head's scores (a query
# against the rows of the keys) and a head's weighted sum (the weights against the columns of the values).

def dots.put(+io: U32, out: Array<F32>, r: TA.R) -> TA.G:
  match r:
    case TA.R{a, b, x}:
      TA.G{a, b, Array.set(F32, out, io, x)}

def dots(n: Nat, +k: Nat, +ia: U32, +da: U32, +sa: U32, +ib: U32, +db: U32, +sb: U32, +io: U32, g: TA.G) -> TA.G:
  match n g:
    case 0n TA.G{a, b, out}:
      TA.G{a, b, out}
    case 1n+p TA.G{a, b, out}:
      dots(p, k, (ia + da : U32), da, sa, (ib + db : U32), db, sb, (io + 1 : U32), dots.put(io, out, TA.dotg(k, ia, ib, sa, sb, 0.0, Array.get(F32, a, ia), Array.get(F32, b, ib))))

# ---- fill: a[i + t] = v for t < n

def fill(n: Nat, +i: U32, +v: F32, a: Array<F32>) -> Array<F32>:
  match n:
    case 0n:
      a
    case 1n+p:
      fill(p, (i + 1 : U32), v, Array.set(F32, a, i, v))

# ---- choosing

def pick.f(c: Bool, a: F32, b: F32) -> F32:
  match c:
    case True{}:
      a
    case False{}:
      b

def pick.u(c: Bool, a: U32, b: U32) -> U32:
  match c:
    case True{}:
      a
    case False{}:
      b

# the index of the largest of the n cells from i (the first one, when several are equal), from the
# best so far (bi, bx)
def argmax.go(n: Nat, +i: U32, +bi: U32, +bx: F32, r: Array<F32> & F32) -> Array<F32> & U32:
  match n r:
    case 0n Tuple{a, x}:
      (a, bi)
    case 1n+p Tuple{a, +x}:
      argmax.go(p, (i + 1 : U32), pick.u(F32.is_lt(bx, x), i, bi), pick.f(F32.is_lt(bx, x), x, bx), Array.get(F32, a, (i + 1 : U32)))

def argmax(n: Nat, +i: U32, a: Array<F32>) -> Array<F32> & U32:
  argmax.go(n, i, i, neg.inf(), Array.get(F32, a, i))

# ---- cells of 8 (bend-ml-tensor-array's T8): m lines of k numbers as m * cells(k) cells, a line's
# numbers 8 to a cell, zeros after the last

def cells(k: Nat) -> Nat:
  Nat.div(Nat.add(k, 7n), 8n)

# the lines packed, and the array handed back
def pack.both(+m: Nat, +k: Nat, w: Array<F32>) -> TA.PK:
  TA.pk_pack(m, cells(k), k, U32.from_nat(k), 1, w)

def pack.t(p: TA.PK) -> Array<TA.T8>:
  match p:
    case TA.PK{a, t}:
      t

def pack(+m: Nat, +k: Nat, w: Array<F32>) -> Array<TA.T8>:
  pack.t(pack.both(m, k, w))
