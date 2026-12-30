# Par: the one place where arrays are shared between parallel tasks.
#
# An Array has one owner, so a fork tree cannot hand the same weights, or the same output buffer, to two
# tasks: Base's Array.fork does (two handles to one block, no copy), and it is @unsafe. `range` is the fork
# tree every parallel loop of this library runs on: it splits the index range [i0, i0 + n) in halves down
# to 2^d leaves, gives every leaf a handle to the shared state `s` (weights and inputs: only read) and to
# the output `y`, and joins the handles of `y` on the way back.
#
# What nothing checks (this def is @unsafe, and `bend` names every def that relies on it): that a leaf
# writes only the cells of `y` that belong to its own range, and never writes an array of `s`. The leaves
# in this library keep that by construction: each computes in arrays it allocates itself and copies its
# rows into its own rows of `y`. A leaf's own loops are ordinary affine Bend (Kernel.bend).
#
# The result does not depend on d or on the thread count: a leaf's cells are a function of its range
# only when f computes each index alone (every f here does).
import Base

@unsafe
def range(~S: Type, ~f: S -> U32 -> Nat -> Array<F32> -> Array<F32>, +d: Nat, +i0: U32, +n: Nat, +s: S, +y: Array<F32>) -> Array<F32>:
  match d:
    case 0n:
      f(s, i0, n, y)
    case 1n+p:
      +h = Nat.div(n, 2n)
      a b = range(~S, ~f, p, i0, h, s, y) range(~S, ~f, p, (i0 + U32.from_nat(h) : U32), Nat.sub(n, h), s, y)
      Array.join(F32, a, b)

# the depth range is given for n items of work when a leaf should hold at least `least` of them: at most
# 2^6 leaves
def depth.go(fuel: Nat, +n: Nat, +least: Nat, ok: Bool, d: Nat) -> Nat:
  match fuel ok:
    case 1n+f True{}:
      depth.go(f, Nat.div(n, 2n), least, Nat.is_le(Nat.mul(2n, least), Nat.div(n, 2n)), 1n+d)
    case _ _:
      d

def depth(+n: Nat, +least: Nat) -> Nat:
  depth.go(6n, n, least, Nat.is_le(Nat.mul(2n, least), n), 0n)

# range, handing the shared state back beside the result: the caller's own handle to `s`, for the next
# use of the weights in it
@unsafe
def run(~S: Type, ~f: S -> U32 -> Nat -> Array<F32> -> Array<F32>, +d: Nat, +n: Nat, +s: S, y: Array<F32>) -> S & Array<F32>:
  (s, range(~S, ~f, d, 0, n, s, y))
