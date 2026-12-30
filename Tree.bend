# Tree: a fold over a list by halves, the shape pieces of audio are decoded in.
#
# `fold` cuts the list in two halves d times and folds the two halves at once (Bend runs the two sides
# of a pair in parallel), then folds each leaf in order (bend-squares' Free.ext, the unique monoid
# homomorphism that extends f). LAWS.bend proves, for every monoid (M, op, e) and every f and d:
#   tree.ext     fold(d, xs) is ext(xs): the halves at once give what the list in order gives;
#   pieces.app   for lists under ++ (segments, tokens, bytes): fold(d, ps ++ qs) is
#                fold(d, ps) ++ fold(d, qs): what two runs of pieces give is what they give one after
#                the other.
# Segments.bend's runner is this fold with the model's weights handed to every leaf; a template's
# function is closed, so the weights cannot be in f, and that runner is a twin written with Array.fork
# (@unsafe): that the twin is this fold is by reading, and by test/SegEq.bend, not by the kernel.
import Base
import hhefesto-squares@1.0.0.0/bend-squares/Free.bend as R

def half(~A: Data, xs: List<&2, A>) -> Nat:
  Nat.div(List.length(&2, A, xs), 2n)

def fold(~A: Data, ~M: Data, ~op: M -> M -> M, ~e: M, ~f: A -> M, +d: Nat, +xs: List<&2, A>) -> M:
  match d:
    case 0n:
      R.ext(~A, ~M, ~op, ~e, ~f, xs)
    case 1n+p:
      a b = fold(~A, ~M, ~op, ~e, ~f, p, List.take(&2, A, xs, half(~A, xs))) fold(~A, ~M, ~op, ~e, ~f, p, List.drop(&2, A, xs, half(~A, xs)))
      op(a, b)
