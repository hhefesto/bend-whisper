# whisper MODEL.bin IN.wav [LANG] [tokens]
# The transcript of a 16 kHz PCM WAV with a ggml Whisper model, a line per segment as whisper-cli prints
# them: [start --> end]  text. LANG is a language code (en by default). With `tokens`, every segment is
# followed by its token ids. The times of loading and of transcribing go to stderr.
import Base
import ./Audio.bend as A
import ./Model.bend as M
import ./Tokens.bend as T
import ./Greedy.bend as Gr
import ./Whisper.bend as W

def two(+n: Nat) -> String:
  Bool.pick(String, Nat.is_lt(n, 10n), "0", "") ++ Nat.show(n)

def three(+n: Nat) -> String:
  Bool.pick(String, Nat.is_lt(n, 100n), "0", "") ++ two(n)

# a time in frames of 10 ms as hh:mm:ss.mmm
def stamp(+t: Nat) -> String:
  two(Nat.div(t, 360000n)) ++ ":" ++ two(Nat.mod(Nat.div(t, 6000n), 60n)) ++ ":" ++ two(Nat.mod(Nat.div(t, 100n), 60n)) ++ "." ++ three(Nat.mul(10n, Nat.mod(t, 100n)))

def ids(xs: List<&2, U32>) -> String:
  match xs:
    case Nil{}:
      ""
    case Con{h, t}:
      " " ++ U32.show(h) ++ ids(t)

def line(+vocab: List<&2, List<&2, U32>>, +eot: U32, +tokens: Bool, +s: Gr.Seg) -> String:
  match s:
    case Gr.Seg{t0, t1, +toks}:
      "[" ++ stamp(U32.to_nat(t0)) ++ " --> " ++ stamp(U32.to_nat(t1)) ++ "]  " ++ W.seg.text(vocab, eot, s) ++ Bool.pick(String, tokens, "\ntokens:" ++ ids(toks), "")

def lines(+vocab: List<&2, List<&2, U32>>, +eot: U32, +tokens: Bool, segs: List<&2, Gr.Seg>) -> List<&2, String>:
  match segs:
    case Nil{}:
      []
    case Con{+h, t}:
      line(vocab, eot, tokens, h) <> lines(vocab, eot, tokens, t)

def out(+tokens: Bool, r: M.Model & List<&2, Gr.Seg>) -> String:
  match r:
    case Tuple{M.Model{+h, cfg, +vocab, enc, dec}, segs}:
      String.join(lines(vocab, T.eot(T.sp(U32.from_nat(W.cn.nv(W.cn(h, vocab, 0))))), tokens, segs), "\n")

def go(model: String, +wav: String, +lang: U32, +tokens: Bool) -> IO(Unit):
  do IO<Unit>:
    +t0 : Nat <- IO.now()
    m : M.Model <- M.load(model)
    a : A.Signal <- A.read(wav)
    +t1 : Nat <- IO.now()
    +s : String = out(tokens, W.transcribe(m, lang, a))
    IO.print(s)
    +t2 : Nat <- IO.now()
    IO.print_err("load ms " ++ Nat.show(Nat.sub(t1, t0)) ++ ", transcribe ms " ++ Nat.show(Nat.sub(t2, t1)))

def lang.of(m: Maybe<&2, U32>, model: String, +wav: String, +tokens: Bool) -> IO(Unit):
  match m:
    case Some{+l}:
      go(model, wav, l, tokens)
    case None{}:
      IO.die(Unit, 2, "unknown language code")

def is.tokens(xs: List<String>) -> Bool:
  match xs:
    case Con{h, t}:
      String.eq(h, "tokens")
    case _:
      False{}

def start(args: List<String>) -> IO(Unit):
  match args:
    case Con{p, Con{model, Con{wav, Con{+lang, t}}}}:
      lang.of(T.lang(lang), model, wav, is.tokens(t))
    case Con{p, Con{model, Con{wav, Nil{}}}}:
      go(model, wav, 0, False{})
    case _:
      IO.die(Unit, 2, "usage: whisper MODEL.bin IN.wav [LANG] [tokens]")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    start(args)
