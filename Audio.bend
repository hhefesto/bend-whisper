# Audio: a signal is its sample rate and its samples, one channel, each in [-1, 1).
#
# A WAV file is read with ezaudio's parser (RIFF chunks, PCM16). A 16-bit sample s is s / 32768, as
# whisper.cpp's reader (miniaudio) gives it; two channels are averaged. Only the samples are kept:
# Whisper needs 16 kHz, and `read` refuses another rate rather than resample.
import Base
import emerging-ezaudio@0.6.0.0/src/wav.bend as Wav
import ./Kernel.bend as K

type Signal is Type:
  Signal{rate: U32, n: Nat, pcm: Array<F32>}

def pick(c: Bool, a: F32, b: F32) -> F32:
  match c:
    case True{}:
      a
    case False{}:
      b

# a PCM16 word (two's complement in the low 16 bits) as a number in [-1, 1)
def s16(+w: U32) -> F32:
  ((U32.to_f32(w) - pick(U32.is_lt(w, 32768), 0.0, 65536.0) : F32) / 32768.0 : F32)

def mono.go(xs: List<&2, U32>, +i: U32, a: Array<F32>) -> Array<F32>:
  match xs:
    case Nil{}:
      a
    case Con{h, t}:
      mono.go(t, (i + 1 : U32), Array.set(F32, a, i, s16(h)))

def stereo.go(xs: List<&2, U32>, +i: U32, a: Array<F32>) -> Array<F32>:
  match xs:
    case Con{l, Con{r, t}}:
      stereo.go(t, (i + 1 : U32), Array.set(F32, a, i, ((s16(l) + s16(r) : F32) / 2.0 : F32)))
    case _:
      a

def of.wav.at(mono: Bool, stereo: Bool, +rate: U32, +n: Nat, frames: List<&2, U32>) -> Maybe<&1, Signal>:
  match mono stereo:
    case True{} _:
      Some{Signal{rate, n, mono.go(frames, 0, K.zeros(n))}}
    case False{} True{}:
      Some{Signal{rate, Nat.div(n, 2n), stereo.go(frames, 0, K.zeros(Nat.div(n, 2n)))}}
    case False{} False{}:
      None{}

# the signal of a parsed WAV: PCM16 with one or two channels, else None
def of.wav(w: Wav.Wav) -> Maybe<&1, Signal>:
  match w:
    case Wav.Wav{+rate, +channels, +kind, +frames}:
      of.wav.at(Bool.and(U32.is_eq(kind, 1), U32.is_eq(channels, 1)), Bool.and(U32.is_eq(kind, 1), U32.is_eq(channels, 2)), rate, List.length(&2, U32, frames), frames)

def of.bytes.at(w: Maybe<&2, Wav.Wav>) -> Maybe<&1, Signal>:
  match w:
    case None{}:
      None{}
    case Some{v}:
      of.wav(v)

# the signal of a WAV file's bytes
def of.bytes(xs: List<&2, U32>) -> Maybe<&1, Signal>:
  of.bytes.at(Wav.wav.parse(xs))

# ---- files

def bytes.b(r: File & Result<&1, &1, U32 & String, List<&2, U32>>) -> IO(List<&2, U32>):
  (f, res) = r
  do IO<List<&2, U32>>:
    File.close(f)
    IO.pass(List<&2, U32>, res)

def bytes.a(r: File & Result<&1, &1, U32 & String, U32>) -> IO(List<&2, U32>):
  match r:
    case Tuple{f, Done{n}}:
      IO.bind(File & Result<&1, &1, U32 & String, List<&2, U32>>, List<&2, U32>, File.read_at(f, 0, n), bytes.b)
    case Tuple{f, Fail{e}}:
      IO.die(List<&2, U32>, 1, "cannot size the file")

# a whole file's bytes (a file below 4 GiB)
def bytes(path: String) -> IO(List<&2, U32>):
  do IO<List<&2, U32>>:
    f : File <- IO.try(File, File.open(path, "r"))
    r : File & Result<&1, &1, U32 & String, U32> <- File.size(f)
    bytes.a(r)

def read.ok(ok: Bool, path: String, s: Signal) -> IO(Signal):
  match ok:
    case True{}:
      IO.pure(Signal, s)
    case False{}:
      IO.die(Signal, 1, path ++ ": not 16 kHz, the rate Whisper hears at (resample it first: sox IN.wav -r 16000 OUT.wav)")

def read.at(+path: String, a: Maybe<&1, Signal>) -> IO(Signal):
  match a:
    case None{}:
      IO.die(Signal, 1, path ++ ": not a PCM16 WAV file of one or two channels")
    case Some{Signal{+rate, n, pcm}}:
      read.ok(U32.is_eq(rate, 16000), path, Signal{rate, n, pcm})

# the signal of a WAV file
def read(+path: String) -> IO(Signal):
  do IO<Signal>:
    xs : List<&2, U32> <- bytes(path)
    read.at(path, of.bytes(xs))
