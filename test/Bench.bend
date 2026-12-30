# test/Bench: the time of the decoder's products outside the attention, 20 times each:
# the logits over the vocabulary (the token embedding packed in cells of 8, MatVec.mv8) with the rows
# in 1, 8 and 64 tasks, an MLP-sized product (1536 x 384) in 1 and 4 tasks, and the choice of a token.
#   Bench MODEL.bin
import Base
import bend-ml-tensor-array@0.1.21.0/main.bend as TA
import ../Kernel.bend as K
import ../MatVec.bend as MV
import ../Model.bend as M
import ../Tokens.bend as T
import ../Greedy.bend as Gr

def mv.go(n: Nat, +par: Nat, +m: Nat, +d: Nat, r: MV.R8) -> MV.R8:
  match n r:
    case 0n MV.R8{w, y}:
      MV.R8{w, y}
    case 1n+p MV.R8{w, y}:
      mv.go(p, par, m, d, MV.mv8(par, m, d, w, K.fill(d, 0, 0.01, K.zeros(d))))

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
    case M.Model{hp, c, vocab, enc, M.Dec{tok, tok8, pos, ls, lnw, lnb}}:
      tok

def x0() -> Array<F32>:
  K.fill(384n, 0, 0.01, K.zeros(384n))

def y.of(r: MV.R8) -> Array<F32>:
  match r:
    case MV.R8{w, y}:
      y

def time(+par: Nat, +m: Nat, name: String, r: MV.R8) -> IO(MV.R8):
  do IO<MV.R8>:
    +t0 : Nat <- IO.now()
    r2 : MV.R8 = mv.go(20n, par, m, 384n, r)
    +t1 : Nat <- IO.now()
    IO.print(name ++ ": 20 products ms " ++ Nat.show(Nat.sub(t1, t0)))
    return r2

def go(model: String) -> IO(Unit):
  do IO<Unit>:
    m : M.Model <- M.load(model)
    +t0 : Nat <- IO.now()
    w : Array<TA.T8> = K.pack(51865n, 384n, tok.of(m))
    +t1 : Nat <- IO.now()
    IO.print("packing 51865 x 384 ms " ++ Nat.show(Nat.sub(t1, t0)))
    r1 : MV.R8 <- time(0n, 51865n, "logits, 1 task", MV.R8{w, K.zeros(1n)})
    r2 : MV.R8 <- time(3n, 51865n, "logits, 8 tasks", r1)
    r3 : MV.R8 <- time(6n, 51865n, "logits, 64 tasks", r2)
    r4 : MV.R8 <- time(0n, 1536n, "1536 x 384, 1 task", r3)
    r5 : MV.R8 <- time(2n, 1536n, "1536 x 384, 4 tasks", r4)
    r6 : MV.R8 <- time(6n, 51865n, "logits, 64 tasks", r5)
    +t2 : Nat <- IO.now()
    +s : U32 = ch.go(20n, 51865n, 0, (y.of(r6), 0))
    IO.print("sum of choices " ++ U32.show(s))
    +t3 : Nat <- IO.now()
    IO.print("20 choices (with a copy each) ms " ++ Nat.show(Nat.sub(t3, t2)))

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
