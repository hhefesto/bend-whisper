# test/Stages: the time of each stage on a WAV's first window.
#   Stages MODEL.bin IN.wav
# mel, encoder, the cross-attention keys and values, the 3 prompt tokens, then 20 more positions with
# their logits (token 400 each time: the time does not depend on the token).
import Base
import ../Kernel.bend as K
import ../Audio.bend as A
import ../Mel.bend as Mel
import ../Ggml.bend as G
import ../Model.bend as M
import ../Encoder.bend as E
import ../Decoder.bend as D

def mel.of(+c: Mel.Cfg, a: A.Signal) -> Mel.Mel:
  match a:
    case A.Signal{rate, +n, pcm}:
      Mel.mel(c, n, pcm)

def steps(n: Nat, +p: Nat, +t: Nat, +d: Nat, +th: Nat, +nv: Nat, r: D.SO) -> D.SO:
  match n r:
    case 0n D.SO{s, out}:
      D.SO{s, out}
    case 1n+q D.SO{s, out}:
      steps(q, Nat.add(p, 1n), t, d, th, nv, D.step(True{}, p, 400, t, d, th, nv, s))

def cell(r: D.SO) -> String:
  match r:
    case D.SO{s, out}:
      F32.show(Pair.snd(Array<F32>, F32, Array.get(F32, out, 0)))

def cell.ci(r: D.CI) -> D.CI & String:
  (r, "-")

def cell.er(r: E.ER) -> E.ER & String:
  (r, "-")

def ds.of(tok: Array<F32>, pos: Array<F32>, +lnw: List<&2, F32>, +lnb: List<&2, F32>, r: D.CI) -> D.DS:
  match r:
    case D.CI{ls, cs, x}:
      D.DS{M.Dec{tok, pos, ls, lnw, lnb}, cs}

def run.c(+t: Nat, +d: Nat, +th: Nat, +nv: Nat, +t0: Nat, +t1: Nat, +t2: Nat, tok: Array<F32>, pos: Array<F32>, +lnw: List<&2, F32>, +lnb: List<&2, F32>, rs: D.CI & String) -> IO(Unit):
  (r, s) = rs
  do IO<Unit>:
    IO.print("a key: " ++ s)
    +t3 : Nat <- IO.now()
    so : D.SO = D.feed(0n, [50258, 50259, 50359], t, d, th, nv, ds.of(tok, pos, lnw, lnb, r))
    so2 : D.SO = steps(1n, 3n, t, d, th, nv, so)
    +t4 : Nat <- IO.now()
    IO.print("a logit: " ++ cell(steps(20n, 4n, t, d, th, nv, so2)))
    +t5 : Nat <- IO.now()
    IO.print("ms: mel " ++ Nat.show(Nat.sub(t1, t0)) ++ ", encoder " ++ Nat.show(Nat.sub(t2, t1)) ++ ", cross keys and values " ++ Nat.show(Nat.sub(t3, t2)) ++ ", prompt (3 tokens) and 1 position " ++ Nat.show(Nat.sub(t4, t3)) ++ ", 20 positions " ++ Nat.show(Nat.sub(t5, t4)))

def run.b(+t: Nat, +d: Nat, +th: Nat, +nv: Nat, +ctx: Nat, +t0: Nat, +t1: Nat, dec: M.Dec, rs: E.ER & String) -> IO(Unit):
  match dec rs:
    case M.Dec{tok, pos, ls, +lnw, +lnb} Tuple{E.ER{enc, mel, out}, s}:
      do IO<Unit>:
        IO.print("an encoder cell: " ++ s)
        +t2 : Nat <- IO.now()
        run.c(t, d, th, nv, t0, t1, t2, tok, pos, lnw, lnb, cell.ci(D.caches(t, d, th, ctx, ls, out)))

def run.a(m: M.Model, +t0: Nat, mel: Mel.Mel) -> IO(Unit):
  match m mel:
    case M.Model{G.HP{+n_vocab, +n_audio_ctx, +n_audio_state, +n_audio_head, n_audio_layer, +n_text_ctx, +n_text_state, +n_text_head, n_text_layer, +n_mels, ftype}, c, vocab, enc, dec} Mel.Mel{+n_len, n_mel, data}:
      do IO<Unit>:
        IO.print("frames " ++ Nat.show(n_len))
        +t1 : Nat <- IO.now()
        run.b(n_audio_ctx, n_text_state, n_text_head, n_vocab, n_text_ctx, t0, t1, dec, cell.er(E.encode(n_audio_ctx, n_audio_state, n_audio_head, n_mels, enc, n_len, data, 0n)))

def cfg.of(m: M.Model) -> M.Model & Mel.Cfg:
  match m:
    case M.Model{hp, +c, vocab, enc, dec}:
      (M.Model{hp, c, vocab, enc, dec}, c)

def go.at(mc: M.Model & Mel.Cfg, a: A.Signal) -> IO(Unit):
  (m, c) = mc
  do IO<Unit>:
    +t0 : Nat <- IO.now()
    run.a(m, t0, mel.of(c, a))

def go(model: String, +wav: String) -> IO(Unit):
  do IO<Unit>:
    m : M.Model <- M.load(model)
    a : A.Signal <- A.read(wav)
    go.at(cfg.of(m), a)

def start(args: List<String>) -> IO(Unit):
  match args:
    case Con{p, Con{model, Con{wav, t}}}:
      go(model, wav)
    case _:
      IO.die(Unit, 2, "usage: Stages MODEL.bin IN.wav")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    start(args)
