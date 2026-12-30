# test/TokCmp: Bpe.encode (through Whisper.tokens) on every line of a text file, a line of token ids
# each, as oracle/tokenize prints whisper.cpp's. `cmp` of the two outputs is the test.
#   TokCmp MODEL.bin TEXT.txt
# A line with a byte that begins no token prints `none`.
import Base
import ../Audio.bend as A
import ../Ggml.bend as G
import ../Whisper.bend as W

def ids(xs: List<&2, Nat>) -> String:
  match xs:
    case Nil{}:
      ""
    case h <> Nil{}:
      Nat.show(h)
    case h <> t:
      Nat.show(h) ++ " " ++ ids(t)

def show(m: Maybe<&2, List<&2, Nat>>) -> String:
  match m:
    case None{}:
      "none"
    case Some{xs}:
      ids(xs)

# the lines begun: the one being read (last byte first) and those read (last line first)
type St is Data:
  St{cur: List<&2, U32>, done: List<&2, List<&2, U32>>}

def step(nl: Bool, b: U32, s: St) -> St:
  match nl s:
    case True{} St{cur, done}:
      St{[], List.reverse(&2, U32, cur) <> done}
    case False{} St{cur, done}:
      St{b <> cur, done}

def split(bs: List<&2, U32>, s: St) -> St:
  match bs:
    case Nil{}:
      s
    case +b <> t:
      split(t, step(U32.is_eq(b, 10), b, s))

# the lines read, first line first (a last line with no newline counts when it has bytes)
def fin(s: St) -> List<&2, List<&2, U32>>:
  match s:
    case St{Nil{}, done}:
      List.reverse(&2, List<&2, U32>, done)
    case St{h <> t, done}:
      List.reverse(&2, List<&2, U32>, List.reverse(&2, U32, h <> t) <> done)

def lines(ls: List<&2, List<&2, U32>>, +vocab: List<&2, List<&2, U32>>) -> List<&2, String>:
  match ls:
    case Nil{}:
      []
    case l <> t:
      show(W.tokens(vocab, l)) <> lines(t, vocab)

def out(r: G.Raw, bs: List<&2, U32>) -> String:
  match r:
    case G.Raw{hp, n_mel, n_fft, filters, vocab, tensors}:
      String.join(lines(fin(split(bs, St{[], []})), vocab), "\n")

def go(model: String, text: String) -> IO(Unit):
  do IO<Unit>:
    r : G.Raw <- G.read(model)
    bs : List<&2, U32> <- A.bytes(text)
    IO.print(out(r, bs))

def start(args: List<String>) -> IO(Unit):
  match args:
    case Con{p, Con{model, Con{text, t}}}:
      go(model, text)
    case _:
      IO.die(Unit, 2, "usage: TokCmp MODEL.bin TEXT.txt")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    start(args)
