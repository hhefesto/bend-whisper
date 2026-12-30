# MatVec: matrix · vector with the rows in parallel (the decoder's products: one position at a time).
import Base
import bend-ml-tensor-array@0.1.21.0/main.bend as TA
import ./Kernel.bend as K
import ./Par.bend as Par

# ---- matrix · vector in parallel: y[j] = (row j of w) · x, for a w of m rows of k; answers G{w, x, y}.
# The rows are split so that a leaf has at least about 2^16 products; each row is one dot (TA.dotg's fixed
# order), so y does not depend on the split.

type MV is Type:
  MV{k: Nat, w: Array<F32>, x: Array<F32>}

def mv.leaf(s: MV, +i0: U32, +n: Nat, y: Array<F32>) -> Array<F32>:
  match s:
    case MV{+k, w, x}:
      K.g.c(K.dots(n, k, (i0 * U32.from_nat(k) : U32), U32.from_nat(k), 1, 0, 0, 1, i0, TA.G{w, x, y}))

def mv.fin(r: MV & Array<F32>) -> TA.G:
  match r:
    case Tuple{MV{k, w, x}, y}:
      TA.G{w, x, y}

def mv(+m: Nat, +k: Nat, w: Array<F32>, x: Array<F32>) -> TA.G:
  mv.fin(Par.run(~MV, ~(s => i0 => n => y => mv.leaf(s, i0, n, y)), Par.depth(m, Nat.add(1n, Nat.div(65536n, k))), m, MV{k, w, x}, K.zeros(m)))

# the same plus a bias of m numbers
def mvb.fin(+m: Nat, +bias: List<&2, F32>, g: TA.G) -> TA.G:
  match g:
    case TA.G{w, x, y}:
      TA.G{w, x, TA.bias_rows(1n, 0, U32.from_nat(m), bias, y)}

def mvb(+m: Nat, +k: Nat, +bias: List<&2, F32>, w: Array<F32>, x: Array<F32>) -> TA.G:
  mvb.fin(m, bias, mv(m, k, w, x))

# ---- the same product over a matrix packed in cells of 8 (Kernel.pack), which reads 8 weights per array
# access. The decoder's matrices are packed once, when the model is loaded; the vector is packed at
# every product (k numbers). The order of a row's additions is TA.dotg's, so the numbers are the
# unpacked product's.

type M8 is Type:
  M8{tk: Nat, rot: Nat, w: Array<TA.T8>, x: Array<TA.T8>}

def m8.c(g: TA.TG) -> Array<F32>:
  match g:
    case TA.TG{a, b, c}:
      c

def m8.leaf(s: M8, +i0: U32, +n: Nat, y: Array<F32>) -> Array<F32>:
  match s:
    case M8{+tk, +rot, w, x}:
      m8.c(TA.t8_cols(False{}, n, tk, U32.from_nat(tk), rot, 0, i0, i0, TA.TG{x, w, y}))

# the matrix handed back, and y
type R8 is Type:
  R8{w: Array<TA.T8>, y: Array<F32>}

def m8.fin(r: M8 & Array<F32>) -> R8:
  match r:
    case Tuple{M8{tk, rot, w, x}, y}:
      R8{w, y}

# y = w · x for a w of m rows of k, the rows in 2^par tasks (par = 0: one loop)
def mv8(+par: Nat, +m: Nat, +k: Nat, w: Array<TA.T8>, x: Array<F32>) -> R8:
  m8.fin(Par.run(~M8, ~(s => i0 => n => y => m8.leaf(s, i0, n, y)), par, m, M8{K.cells(k), Nat.mod(k, 4n), w, K.pack(1n, k, x)}, K.zeros(m)))

def mvb8.fin(+m: Nat, +bias: List<&2, F32>, r: R8) -> R8:
  match r:
    case R8{w, y}:
      R8{w, TA.bias_rows(1n, 0, U32.from_nat(m), bias, y)}

# the same plus a bias of m numbers
def mvb8(+par: Nat, +m: Nat, +k: Nat, +bias: List<&2, F32>, w: Array<TA.T8>, x: Array<F32>) -> R8:
  mvb8.fin(m, bias, mv8(par, m, k, w, x))
