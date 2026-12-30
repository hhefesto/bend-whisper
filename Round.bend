# Round: speech and text as two preorders, and the round trip between them.
#
# Texts are ordered by equality (Same). Sounds are ordered by what is heard in them (Heard): a is below
# b when stt(a) is stt(b). RT is the round trip: what is said is what is heard, stt(tts(t)) = t for
# every text t. LAWS.bend proves, for every pair of functions stt and tts with RT, that tts -| stt and
# stt -| tts (bend-squares' Galois.bend: an equivalence of the two preorders), and that RT fails for
# every stt once two texts are said the same (homophones).
#
# RT is a hypothesis: for a trained network it is measured on a corpus, never proved. `say` and `hear`
# are a model where it holds (every symbol said twice, every other sample heard), there so that the
# hypothesis is not empty; in it what is heard and said again is not the sound (say.lost).
import Base

def Same(~T: Data, -a: T, -b: T) -> Type:
  {a == b : T}

def Heard(~A: Data, ~T: Data, ~stt: A -> T, -a: A, -b: A) -> Type:
  {stt(a) == stt(b) : T}

def RT(~A: Data, ~T: Data, ~stt: A -> T, ~tts: T -> A) -> Type:
  @+t: T -> {stt(tts(t)) == t : T}

# ---- a model: every symbol said twice

def say(t: List<&2, Nat>) -> List<&2, Nat>:
  match t:
    case Nil{}:
      Nil{}
    case +x <> r:
      x <> x <> say(r)

def hear(a: List<&2, Nat>) -> List<&2, Nat>:
  match a:
    case x <> y <> r:
      x <> hear(r)
    case _:
      Nil{}

def truth(b: Bool) -> Type:
  match b:
    case True{}:
      Unit
    case False{}:
      Empty

# that a sound's second sample is 1
def second.one(a: List<&2, Nat>) -> Type:
  truth(Nat.is_eq(Maybe.default(&2, Nat, List.get(&2, Nat, a, 1n), 0n), 1n))
