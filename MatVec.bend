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
