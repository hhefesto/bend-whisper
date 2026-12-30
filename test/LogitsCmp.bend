# test/LogitsCmp: the decoder's logits after given tokens (window from frame 0) against whisper.cpp's.
#   LogitsCmp MODEL.bin IN.wav ORACLE.f32 TOKEN...     (ORACLE.f32: oracle/logits' output)
# prints the largest absolute difference, both argmaxes, and the times.
import Base
import bend-ml-binary-read@0.2.0.1/main.bend as BR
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

def cfg.of(m: M.Model) -> M.Model & Mel.Cfg:
  match m:
    case M.Model{hp, +c, vocab, enc, dec}:
      (M.Model{hp, c, vocab, enc, dec}, c)

def so.out(r: D.SO) -> Array<F32>:
  match r:
    case D.SO{s, out}:
      out

def dec.b(+t: Nat, +d: Nat, +heads: Nat, +nv: Nat, tok: Array<F32>, pos: Array<F32>, +lnw: List<&2, F32>, +lnb: List<&2, F32>, +ids: List<&2, U32>, r: D.CI) -> Array<F32>:
  match r:
    case D.CI{ls, cs, x}:
      so.out(D.feed(0n, ids, t, d, heads, nv, D.DS{M.Dec{tok, pos, ls, lnw, lnb}, cs}))

def dec.a(+t: Nat, +d: Nat, +heads: Nat, +nv: Nat, +n_ctx: Nat, dec: M.Dec, +ids: List<&2, U32>, r: E.ER) -> Array<F32>:
  match dec r:
    case M.Dec{tok, pos, ls, +lnw, +lnb} E.ER{enc, mel, out}:
      dec.b(t, d, heads, nv, tok, pos, lnw, lnb, ids, D.caches(t, d, heads, n_ctx, ls, out))

def logits(m: M.Model, mel: Mel.Mel, +ids: List<&2, U32>) -> Array<F32>:
  match m mel:
    case M.Model{G.HP{+n_vocab, +n_audio_ctx, +n_audio_state, +n_audio_head, n_audio_layer, +n_text_ctx, +n_text_state, +n_text_head, n_text_layer, +n_mels, ftype}, c, vocab, enc, dec} Mel.Mel{+n_len, n_mel, data}:
      dec.a(n_audio_ctx, n_text_state, n_text_head, n_vocab, n_text_ctx, dec, ids, E.encode(n_audio_ctx, n_audio_state, n_audio_head, n_mels, enc, n_len, data, 0n))

def ora.fin(r: File & (Array<F32> & Result<&1, &1, U32 & String, U32>)) -> IO(Array<F32>):
  match r:
    case Tuple{f, Tuple{a, res}}:
      do IO<Array<F32>>:
        File.close(f)
        return a

def ora.read(path: String, +cells: Nat) -> IO(Array<F32>):
  do IO<Array<F32>>:
    f : File <- IO.try(File, File.open(path, "r"))
    r : File & (Array<F32> & Result<&1, &1, U32 & String, U32>) <- BR.read_f32_into(f, 0, 0, U32.from_nat(cells), K.zeros(cells), 0)
    ora.fin(r)

def cmp.c(mx: String, i: U32, r: Array<F32> & U32) -> String:
  (b, j) = r
  "max |diff| " ++ mx ++ " argmax " ++ U32.show(i) ++ " oracle's " ++ U32.show(j)

def cmp.b(+nv: Nat, mx: String, b: Array<F32>, r: Array<F32> & U32) -> String:
  (a, i) = r
  cmp.c(mx, i, K.argmax(nv, 0, b))

def cmp.a(+nv: Nat, r: (Array<F32> & Array<F32>) & F32) -> String:
  match r:
    case Tuple{Tuple{a, b}, m}:
      cmp.b(nv, F32.show(m), b, K.argmax(nv, 0, a))

def cmp(+nv: Nat, a: Array<F32>, b: Array<F32>) -> String:
  cmp.a(nv, K.diff(nv, 0, 1, 0, 1, 0.0, a, b))

def ids.of(xs: List<String>) -> List<&2, U32>:
  match xs:
    case Nil{}:
      Nil{}
    case Con{h, t}:
      Maybe.default(&2, U32, U32.read(h), 0) <> ids.of(t)

def go.at(mc: M.Model & Mel.Cfg, a: A.Signal, +ids: List<&2, U32>, ora: String) -> IO(Unit):
  (m, c) = mc
  do IO<Unit>:
    +t0 : Nat <- IO.now()
    mel : Mel.Mel = mel.of(c, a)
    lg : Array<F32> = logits(m, mel, ids)
    o : Array<F32> <- ora.read(ora, 51865n)
    +s : String = cmp(51865n, lg, o)
    IO.print(s)
    +t1 : Nat <- IO.now()
    IO.print("mel + encode + cross + tokens ms " ++ Nat.show(Nat.sub(t1, t0)))

def go(model: String, +wav: String, ora: String, +ids: List<&2, U32>) -> IO(Unit):
  do IO<Unit>:
    m : M.Model <- M.load(model)
    a : A.Signal <- A.read(wav)
    go.at(cfg.of(m), a, ids, ora)

def start(args: List<String>) -> IO(Unit):
  match args:
    case Con{p, Con{model, Con{wav, Con{ora, t}}}}:
      go(model, wav, ora, ids.of(t))
    case _:
      IO.die(Unit, 2, "usage: LogitsCmp MODEL.bin IN.wav ORACLE.f32 TOKEN...")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    start(args)
