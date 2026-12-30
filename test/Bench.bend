# test/Bench: the time of the decoder's two per-token costs outside the layers, 20 times each:
# the logits over the vocabulary (MatVec.mv) and the choice (Greedy.choose).
#   Bench MODEL.bin
import Base
import bend-ml-tensor-array@0.1.21.0/main.bend as TA
import ../Kernel.bend as K
import ../MatVec.bend as MV
import ../Model.bend as M
import ../Tokens.bend as T
import ../Greedy.bend as Gr

def mv.go(n: Nat, +nv: Nat, +d: Nat, g: TA.G) -> TA.G:
  match n g:
    case 0n TA.G{w, x, y}:
      TA.G{w, x, y}
    case 1n+p TA.G{w, x, y}:
      mv.go(p, nv, d, MV.mv(nv, d, w, x))

def pk.id(p: Gr.Pk) -> U32:
  match p:
    case Gr.Pk{id, plog, tid}:
      id

def ch.at(+nv: Nat, p: TA.P2) -> Array<F32> & U32:
  match p:
    case TA.P2{a, b}:
      (a, pk.id(Gr.choose(T.sp(U32.from_nat(nv)), 220, 50, [400, 50364], 2, False{}, 3000, b)))

def ch.go(n: Nat, +nv: Nat, acc: U32, r: Array<F32> & U32) -> U32:
  match n r:
    case 0n Tuple{a, id}:
      (acc + id : U32)
    case 1n+p Tuple{a, id}:
      ch.go(p, nv, (acc + id : U32), ch.at(nv, K.copy(nv, 0, 1, 0, 1, a, K.zeros(nv))))

def tok.of(m: M.Model) -> Array<F32>:
  match m:
    case M.Model{hp, c, vocab, enc, M.Dec{tok, pos, ls, lnw, lnb}}:
      tok

def go.b(+t0: Nat, +t1: Nat, y: Array<F32>) -> IO(Unit):
  do IO<Unit>:
    +s : U32 = ch.go(20n, 51865n, 0, (y, 0))
    IO.print("sum of choices " ++ U32.show(s))
    +t2 : Nat <- IO.now()
    IO.print("20 logits ms " ++ Nat.show(Nat.sub(t1, t0)) ++ ", 20 choices (with a copy each) ms " ++ Nat.show(Nat.sub(t2, t1)))

def go.c(+t0: Nat, r: Array<F32> & F32) -> IO(Unit):
  (y, v) = r
  do IO<Unit>:
    IO.print("logit 400: " ++ F32.show(v))
    +t1 : Nat <- IO.now()
    go.b(t0, t1, y)

def go.a(+t0: Nat, g: TA.G) -> IO(Unit):
  match g:
    case TA.G{w, x, y}:
      go.c(t0, Array.get(F32, y, 400))

def go(model: String) -> IO(Unit):
  do IO<Unit>:
    m : M.Model <- M.load(model)
    +t0 : Nat <- IO.now()
    go.a(t0, mv.go(20n, 51865n, 384n, TA.G{tok.of(m), K.fill(384n, 0, 0.01, K.zeros(384n)), K.zeros(1n)}))

def start(args: List<String>) -> IO(Unit):
  match args:
    case Con{p, Con{model, t}}:
      go(model)
    case _:
      IO.die(Unit, 2, "usage: Bench MODEL.bin")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    start(args)
