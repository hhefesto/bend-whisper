# test/EncRun: the encoder's output on a WAV's first window: its sum, some cells, and the time.
#   EncRun MODEL.bin IN.wav
import Base
import ../Kernel.bend as K
import ../Audio.bend as A
import ../Mel.bend as Mel
import ../Ggml.bend as G
import ../Model.bend as M
import ../Encoder.bend as E

def mel.of(+c: Mel.Cfg, a: A.Signal) -> Mel.Mel:
  match a:
    case A.Signal{rate, +n, pcm}:
      Mel.mel(c, n, pcm)

def cell.at(r: Array<F32> & F32) -> Array<F32> & String:
  (b, x) = r
  (b, F32.show(x))

def cell(a: Array<F32>, i: U32) -> Array<F32> & String:
  cell.at(Array.get(F32, a, i))

def show.c(r: Array<F32> & F32) -> String:
  (a, x) = r
  "sum " ++ F32.show(x)

def show.b(+t: Nat, +d: Nat, r: Array<F32> & String, s: String) -> String:
  (a, x) = r
  s ++ " " ++ x ++ " " ++ show.c(K.sum(Nat.mul(t, d), 0, a))

def show.a(+t: Nat, +d: Nat, r: Array<F32> & String) -> String:
  (a, x) = r
  show.b(t, d, cell(a, 1), x)

def out.of(+t: Nat, +d: Nat, r: E.ER) -> String:
  match r:
    case E.ER{enc, mel, out}:
      show.a(t, d, cell(out, 0))

def enc.of(m: M.Model, mel: Mel.Mel) -> String:
  match m mel:
    case M.Model{G.HP{n_vocab, +n_audio_ctx, +n_audio_state, +n_audio_head, n_audio_layer, n_text_ctx, n_text_state, n_text_head, n_text_layer, +n_mels, ftype}, c, vocab, enc, dec} Mel.Mel{+n_len, n_mel, data}:
      out.of(n_audio_ctx, n_audio_state, E.encode(n_audio_ctx, n_audio_state, n_audio_head, n_mels, enc, n_len, data, 0n))

def cfg.of(m: M.Model) -> M.Model & Mel.Cfg:
  match m:
    case M.Model{hp, +c, vocab, enc, dec}:
      (M.Model{hp, c, vocab, enc, dec}, c)

def go.at(mc: M.Model & Mel.Cfg, a: A.Signal) -> IO(Unit):
  (m, c) = mc
  do IO<Unit>:
    +t0 : Nat <- IO.now()
    mel : Mel.Mel = mel.of(c, a)
    +s : String = enc.of(m, mel)
    IO.print(s)
    +t1 : Nat <- IO.now()
    IO.print("mel + encode ms " ++ Nat.show(Nat.sub(t1, t0)))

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
      IO.die(Unit, 2, "usage: EncRun MODEL.bin IN.wav")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    start(args)
