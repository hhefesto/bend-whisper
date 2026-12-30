# test/WavRound: Wav.bend (the specification LAWS.bend's wav.round is about) against ezaudio's WAV
# reader and writer (what Audio.bend reads files with), on a sound of N pseudo-random words at 16 kHz:
#   1. Wav.decode(Wav.encode(p)) is p (the law, run);
#   2. ezaudio's wav.parse reads Wav.encode(p) as the same rate and words;
#   3. Wav.decode reads ezaudio's wav.write of the same rate and words as p.
#   WavRound N
# prints a line each: ok or DIFFERENT.
import Base
import emerging-ezaudio@0.6.0.0/src/wav.bend as Ez
import ../Wav.bend as W

# N words below 65536 (a linear congruential generator)
def words(n: Nat, +x: U32) -> List<&2, Nat>:
  match n:
    case 0n:
      []
    case 1n+p:
      U32.to_nat(U32.and((x / 256 : U32), 65535)) <> words(p, ((x * 1664525 : U32) + 1013904223 : U32))

def eqs(xs: List<&2, Nat>, ys: List<&2, Nat>) -> Bool:
  match xs ys:
    case Nil{} Nil{}:
      True{}
    case x <> s y <> t:
      Bool.and(Nat.is_eq(x, y), eqs(s, t))
    case _ _:
      False{}

def u32s(xs: List<&2, Nat>) -> List<&2, U32>:
  match xs:
    case Nil{}:
      []
    case h <> t:
      U32.from_nat(h) <> u32s(t)

def nats(xs: List<&2, U32>) -> List<&2, Nat>:
  match xs:
    case Nil{}:
      []
    case h <> t:
      U32.to_nat(h) <> nats(t)

def same.pcm(m: Maybe<&2, W.Pcm>, +rate: Nat, +ws: List<&2, Nat>) -> Bool:
  match m:
    case None{}:
      False{}
    case Some{W.Pcm{r, xs}}:
      Bool.and(Nat.is_eq(r, rate), eqs(xs, ws))

def same.ez(m: Maybe<&2, Ez.Wav>, +rate: Nat, +ws: List<&2, Nat>) -> Bool:
  match m:
    case None{}:
      False{}
    case Some{Ez.Wav{r, ch, kind, frames}}:
      Bool.and(Bool.and(U32.is_eq(r, U32.from_nat(rate)), Bool.and(U32.is_eq(ch, 1), U32.is_eq(kind, 1))), eqs(nats(frames), ws))

def dec.ez(m: Maybe<&2, List<&2, U32>>) -> Maybe<&2, W.Pcm>:
  match m:
    case None{}:
      None{}
    case Some{bs}:
      W.decode(nats(bs))

def say(ok: Bool) -> String:
  Bool.pick(String, ok, "ok", "DIFFERENT")

def run(+rate: Nat, +ws: List<&2, Nat>) -> String:
  "Wav.decode . Wav.encode: " ++ say(same.pcm(W.decode(W.encode(W.Pcm{rate, ws})), rate, ws)) ++ "\nezaudio's parse of Wav.encode: " ++ say(same.ez(Ez.wav.parse(u32s(W.encode(W.Pcm{rate, ws}))), rate, ws)) ++ "\nWav.decode of ezaudio's write: " ++ say(same.pcm(dec.ez(Ez.wav.write(U32.from_nat(rate), 1, 1, u32s(ws))), rate, ws))

def start(args: List<String>) -> IO(Unit):
  match args:
    case Con{p, Con{n, t}}:
      IO.print(run(16000n, words(Maybe.default(&2, Nat, Nat.read(n), 1000n), 12345)))
    case _:
      IO.die(Unit, 2, "usage: WavRound N")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    start(args)
