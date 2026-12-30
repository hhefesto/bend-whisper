# F16: IEEE 754 binary16 numbers widened to F32, exactly.
#
# ggml model files keep most weights as binary16. Bend has no cast from bits to F32, so the value is
# computed: (-1)^s * (1024 + m) * 2^(e - 25) for a normal number (e in 1..30), (-1)^s * m * 2^-24 for a
# subnormal or zero, each product by a power of two and so exact in F32; e = 31 is infinity (m = 0) or a
# NaN. `table` holds all 65536 values, as ggml's own table does, and `decode` reads a file's cells through
# it: bend-ml-binary-read puts 4 bytes in each F32 cell, so a cell's bits (F32.bits) are two binary16
# numbers, the low half first.
import Base
import bend-ml-tensor-array@0.1.21.0/main.bend as TA

def twice(n: Nat, x: F32) -> F32:
  match n:
    case 0n:
      x
    case 1n+p:
      twice(p, (x * 2.0 : F32))

def signed(neg: Bool, x: F32) -> F32:
  match neg:
    case True{}:
      F32.neg(x)
    case False{}:
      x

def special(zero: Bool) -> F32:
  match zero:
    case True{}:
      F32.div(1.0, 0.0)
    case False{}:
      F32.div(0.0, 0.0)

def mag(sub: Bool, top: Bool, +e: U32, +m: U32) -> F32:
  match sub top:
    case True{} _:
      (U32.to_f32(m) * 0.000000059604644775390625 : F32)
    case False{} True{}:
      special(U32.is_eq(m, 0))
    case False{} False{}:
      twice(U32.to_nat(e), (U32.to_f32((1024 + m : U32)) * 0.0000000298023223876953125 : F32))

# the F32 with the value of the binary16 number whose bits are h (h < 65536)
def value(+h: U32) -> F32:
  signed(U32.is_ge(h, 32768), mag(U32.is_eq(U32.and(U32.shrn(h, 10n), 31), 0), U32.is_eq(U32.and(U32.shrn(h, 10n), 31), 31), U32.and(U32.shrn(h, 10n), 31), U32.and(h, 1023)))

def table.go(n: Nat, +h: U32, a: Array<F32>) -> Array<F32>:
  match n:
    case 0n:
      a
    case 1n+p:
      table.go(p, (h + 1 : U32), Array.set(F32, a, h, value(h)))

# cell h: value(h)
def table() -> Array<F32>:
  table.go(65536n, 0, [0.0 : F32^16n])

# ---- decode: out[2 c], out[2 c + 1] = the two halves of raw cell c, for c < pairs

type DS is Type:
  DS{tab: Array<F32>, out: Array<F32>, r: Array<F32> & F32}

def dec.b(+c: U32, out: Array<F32>, raw: Array<F32>, t: Array<F32> & F32) -> DS:
  (tab, v) = t
  DS{tab, Array.set(F32, out, ((2 * c : U32) + 1 : U32), v), Array.get(F32, raw, (c + 1 : U32))}

def dec.a(+c: U32, +bits: U32, out: Array<F32>, raw: Array<F32>, t: Array<F32> & F32) -> DS:
  (tab, v) = t
  dec.b(c, Array.set(F32, out, (2 * c : U32), v), raw, Array.get(F32, tab, U32.shrn(bits, 16n)))

def dec.go(n: Nat, +c: U32, s: DS) -> DS:
  match n s:
    case 0n DS{tab, out, r}:
      DS{tab, out, r}
    case 1n+p DS{tab, out, Tuple{raw, +x}}:
      dec.go(p, (c + 1 : U32), dec.a(c, F32.bits(x), out, raw, Array.get(F32, tab, U32.and(F32.bits(x), 65535))))

def dec.fin(s: DS) -> TA.P2:
  match s:
    case DS{tab, out, r}:
      TA.P2{tab, out}

# the binary16 numbers of `pairs` raw cells, into out (room for 2 pairs); answers P2{tab, out}
def decode(pairs: Nat, raw: Array<F32>, tab: Array<F32>, out: Array<F32>) -> TA.P2:
  dec.fin(dec.go(pairs, 0, DS{tab, out, Array.get(F32, raw, 0)}))
