# test/MelCmp: Mel.mel against whisper.cpp's log_mel_spectrogram.
#   MelCmp MODEL.bin IN.wav ORACLE.f32      (ORACLE.f32: oracle/mel's output, mel-major)
# prints the frames, the largest absolute difference over every cell, and the time of Mel.mel.
import Base
import bend-ml-binary-read@0.2.0.1/main.bend as BR
import ../Kernel.bend as K
import ../Audio.bend as A
import ../Mel.bend as Mel
import ../Ggml.bend as G

def cfg.of(r: G.Raw) -> Mel.Cfg:
  match r:
    case G.Raw{hp, +n_mel, +n_fft, filters, vocab, tensors}:
      Mel.cfg(n_mel, Mel.filters(n_mel, n_fft, filters))

# the largest difference over the n_mel rows of the oracle (row j at j * n_len) and my columns
def rows.go(js: Nat, +j: U32, +n_len: Nat, +n_mel: U32, r: (Array<F32> & Array<F32>) & F32) -> F32:
  match js r:
    case 0n Tuple{Tuple{a, b}, m}:
      m
    case 1n+p Tuple{Tuple{a, b}, m}:
      rows.go(p, (j + 1 : U32), n_len, n_mel, K.diff(n_len, j, n_mel, (j * U32.from_nat(n_len) : U32), 1, m, a, b))

def cmp(m: Mel.Mel, ora: Array<F32>) -> String:
  match m:
    case Mel.Mel{+n_len, +n_mel, data}:
      "frames " ++ Nat.show(n_len) ++ " max |diff| " ++ F32.show(rows.go(n_mel, 0, n_len, U32.from_nat(n_mel), ((data, ora), 0.0)))

def mel.of(+c: Mel.Cfg, a: A.Signal) -> Mel.Mel:
  match a:
    case A.Signal{rate, +n, pcm}:
      Mel.mel(c, n, pcm)

def mel.n(m: Mel.Mel) -> Mel.Mel & Nat:
  match m:
    case Mel.Mel{+n_len, +n_mel, data}:
      (Mel.Mel{n_len, n_mel, data}, Nat.mul(n_len, n_mel))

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

def run(mn: Mel.Mel & Nat, +t0: Nat, +t1: Nat, path: String) -> IO(Unit):
  (m, cells) = mn
  do IO<Unit>:
    ora : Array<F32> <- ora.read(path, cells)
    IO.print(cmp(m, ora))
    IO.print("mel ms " ++ Nat.show(Nat.sub(t1, t0)))

def go(model: String, wav: String, ora: String) -> IO(Unit):
  do IO<Unit>:
    raw : G.Raw <- G.read(model)
    +c : Mel.Cfg = cfg.of(raw)
    a : A.Signal <- A.read(wav)
    +t0 : Nat <- IO.now()
    mn : Mel.Mel & Nat = mel.n(mel.of(c, a))
    +t1 : Nat <- IO.now()
    run(mn, t0, t1, ora)

def start(args: List<String>) -> IO(Unit):
  match args:
    case Con{p, Con{model, Con{wav, Con{ora, t}}}}:
      go(model, wav, ora)
    case _:
      IO.die(Unit, 2, "usage: MelCmp MODEL.bin IN.wav ORACLE.f32")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    start(args)
