# whisper MODEL.bin IN.wav [LANG] [OPTION ...]
# The transcript of a 16 kHz PCM WAV with a ggml Whisper model, a line per segment as whisper-cli prints
# them: [start --> end]  text. LANG is a language code (en by default). The options:
#   tokens               every segment is followed by its token ids
#   prompt TEXT          the text before the sound (whisper-cli's --prompt): the first window is
#                        conditioned on it
#   pieces SECONDS       cut the sound at its silences in pieces of at most SECONDS, and decode the
#                        pieces at once (Segments.bend); without it, the windows one after the other,
#                        as whisper.cpp does
#   pieces-seq SECONDS   the same pieces, one after the other (the same segments)
#   cuts SECONDS         print the pieces only: a line each, the first sample and the samples
# The times of loading and of transcribing go to stderr.
import Base
import ./Audio.bend as A
import ./Model.bend as M
import ./Tokens.bend as T
import ./Greedy.bend as Gr
import ./Whisper.bend as W
import ./Segments.bend as S
import hhefesto-wire@1.0.0.0/Wire.bend as Wr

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

# ---- the options

type Opt is Data:
  Opt{tokens: Bool, max: Nat, par: Bool, cuts: Bool, prompt: String, bad: Bool}

def opt.max(o: Opt, m: Maybe<&2, Nat>, par: Bool, cuts: Bool) -> Opt:
  match o m:
    case Opt{tokens, max, p, c, prompt, bad} Some{+n}:
      Opt{tokens, n, par, cuts, prompt, Bool.or(bad, Nat.is_lt(n, 2n))}
    case Opt{tokens, max, p, c, prompt, bad} None{}:
      Opt{tokens, max, p, c, prompt, True{}}

def opt.tokens(o: Opt) -> Opt:
  match o:
    case Opt{tokens, max, par, cuts, prompt, bad}:
      Opt{True{}, max, par, cuts, prompt, bad}

def opt.prompt(o: Opt, v: String) -> Opt:
  match o:
    case Opt{tokens, max, par, cuts, prompt, bad}:
      Opt{tokens, max, par, cuts, v, bad}

def opt.bad(o: Opt) -> Opt:
  match o:
    case Opt{tokens, max, par, cuts, prompt, bad}:
      Opt{tokens, max, par, cuts, prompt, True{}}

# the options after one word k and the word after it
def opt.up(tk: Bool, pr: Bool, pc: Bool, ps: Bool, cu: Bool, o: Opt, +v: String) -> Opt:
  match tk pr pc ps cu:
    case True{} _ _ _ _:
      opt.tokens(o)
    case False{} True{} _ _ _:
      opt.prompt(o, v)
    case False{} False{} True{} _ _:
      opt.max(o, Nat.read(v), True{}, False{})
    case False{} False{} False{} True{} _:
      opt.max(o, Nat.read(v), False{}, False{})
    case False{} False{} False{} False{} True{}:
      opt.max(o, Nat.read(v), False{}, True{})
    case False{} False{} False{} False{} False{}:
      opt.bad(o)

# what is left after a word and the word after it: `tokens` takes no word after it
def rest(tk: Bool, v: String, t: List<String>) -> List<String>:
  match tk:
    case True{}:
      v <> t
    case False{}:
      t

def opt.go(fuel: Nat, xs: List<String>, o: Opt) -> Opt:
  match fuel xs:
    case 1n+f +k <> Nil{}:
      opt.up(String.eq(k, "tokens"), String.eq(k, "prompt"), String.eq(k, "pieces"), String.eq(k, "pieces-seq"), String.eq(k, "cuts"), o, "")
    case 1n+f +k <> +v <> t:
      opt.go(f, rest(String.eq(k, "tokens"), v, t), opt.up(String.eq(k, "tokens"), String.eq(k, "prompt"), String.eq(k, "pieces"), String.eq(k, "pieces-seq"), String.eq(k, "cuts"), o, v))
    case _ _:
      o

# ---- a run

def u32s(xs: List<&2, Nat>) -> List<&2, U32>:
  match xs:
    case Nil{}:
      []
    case h <> t:
      U32.from_nat(h) <> u32s(t)

def piece.line(p: S.Piece) -> String:
  match p:
    case S.Piece{off, n}:
      Nat.show(off) ++ " " ++ Nat.show(n)

def piece.lines(ps: List<&2, S.Piece>) -> List<&2, String>:
  match ps:
    case Nil{}:
      []
    case h <> t:
      piece.line(h) <> piece.lines(t)

def cuts.out(c: S.Cut) -> String:
  match c:
    case S.Cut{pcm, pieces}:
      String.join(piece.lines(pieces), "\n")

def cuts(+max: Nat, a: A.Signal) -> String:
  match a:
    case A.Signal{rate, +n, pcm}:
      cuts.out(S.pieces(n, max, pcm))

# the transcript: the pieces when max is not 0, else the windows in order
def text(m: M.Model, +lang: U32, +max: Nat, +par: Bool, +tokens: Bool, +init: List<&2, U32>, a: A.Signal) -> String:
  match max:
    case 0n:
      out(tokens, W.transcribe(m, lang, init, a))
    case 1n+p:
      out(tokens, S.transcribe(m, lang, 1n+p, par, a))

def run.b(m: M.Model, +lang: U32, +o: Opt, init: Maybe<&2, List<&2, Nat>>, a: A.Signal) -> IO(String):
  match o init:
    case Opt{tokens, max, par, True{}, prompt, bad} _:
      IO.pure(String, cuts(max, a))
    case Opt{tokens, max, par, False{}, prompt, bad} Some{ids}:
      IO.pure(String, text(m, lang, max, par, tokens, u32s(ids), a))
    case Opt{tokens, max, par, False{}, prompt, bad} None{}:
      IO.die(String, 2, "the prompt has a byte that begins no token of this vocabulary")

def opt.text(o: Opt) -> String:
  match o:
    case Opt{tokens, max, par, cuts, prompt, bad}:
      prompt

def run.a(m: M.Model, +lang: U32, +o: Opt, a: A.Signal) -> IO(String):
  match m:
    case M.Model{h, cfg, +vocab, enc, dec}:
      run.b(M.Model{h, cfg, vocab, enc, dec}, lang, o, W.tokens(vocab, Wr.wr.utf8.of(opt.text(o))), a)

def go(model: String, +wav: String, +lang: U32, +o: Opt) -> IO(Unit):
  do IO<Unit>:
    +t0 : Nat <- IO.now()
    m : M.Model <- M.load(model)
    a : A.Signal <- A.read(wav)
    +t1 : Nat <- IO.now()
    +s : String <- run.a(m, lang, o, a)
    IO.print(s)
    +t2 : Nat <- IO.now()
    IO.print_err("load ms " ++ Nat.show(Nat.sub(t1, t0)) ++ ", transcribe ms " ++ Nat.show(Nat.sub(t2, t1)))

def usage() -> String:
  "usage: whisper MODEL.bin IN.wav [LANG] [tokens] [prompt TEXT] [pieces SECONDS | pieces-seq SECONDS | cuts SECONDS]"

def opt.ok(o: Opt, model: String, +wav: String, +lang: U32) -> IO(Unit):
  match o:
    case Opt{tokens, max, par, cuts, prompt, False{}}:
      go(model, wav, lang, Opt{tokens, max, par, cuts, prompt, False{}})
    case Opt{tokens, max, par, cuts, prompt, True{}}:
      IO.die(Unit, 2, usage())

def lang.of(m: Maybe<&2, U32>, model: String, +wav: String, o: Opt) -> IO(Unit):
  match m:
    case Some{+l}:
      opt.ok(o, model, wav, l)
    case None{}:
      IO.die(Unit, 2, "unknown language code")

def start(args: List<String>) -> IO(Unit):
  match args:
    case Con{p, Con{model, Con{wav, Con{+lang, t}}}}:
      lang.of(T.lang(lang), model, wav, opt.go(64n, t, Opt{False{}, 0n, False{}, False{}, "", False{}}))
    case Con{p, Con{model, Con{wav, Nil{}}}}:
      go(model, wav, 0, Opt{False{}, 0n, False{}, False{}, "", False{}})
    case _:
      IO.die(Unit, 2, usage())

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    start(args)
