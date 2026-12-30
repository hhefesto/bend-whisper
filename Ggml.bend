# Ggml: whisper.cpp's model file (ggml-tiny.bin, ggml-base.bin, ...), read whole.
#
#   magic "ggml" (the u32 0x67676d6c), 11 i32 sizes,
#   the mel filters: n_mel, n_fft, n_mel * n_fft f32,
#   the vocabulary: its count, then each token as a length and its bytes,
#   then the tensors, each: n_dims, the name's length, the type (0 = f32, 1 = binary16), the n_dims
#   sizes (ggml's order: the last axis first), the name, the numbers (row-major, as PyTorch keeps them).
#
# The numbers go straight into an Array<F32> through bend-ml-binary-read (no list of bytes between);
# binary16 tensors are widened exactly (F16.bend). That effect is foreign code, so this file is not
# for --verdict.
import Base
import bend-ml-binary-read@0.2.0.1/main.bend as BR
import bend-ml-tensor-array@0.1.21.0/main.bend as TA
import ./Kernel.bend as K
import ./F16.bend as F16

# the sizes of a model
type HP is Data:
  HP{n_vocab: Nat, n_audio_ctx: Nat, n_audio_state: Nat, n_audio_head: Nat, n_audio_layer: Nat, n_text_ctx: Nat, n_text_state: Nat, n_text_head: Nat, n_text_layer: Nat, n_mels: Nat, ftype: Nat}

# a tensor: its sizes as the file gives them, their product, its numbers
type Tensor is Type:
  Tensor{dims: List<&2, U32>, n: Nat, data: Array<F32>}

# ---- bytes

def le32(xs: List<&2, U32>) -> U32:
  match xs:
    case Con{a, Con{b, Con{c, Con{d, t}}}}:
      (((a .|. (b << 8n : U32) : U32) .|. (c << 16n : U32) : U32) .|. (d << 24n : U32) : U32)
    case _:
      0

# the u32 at byte i of xs
def u32.at(xs: List<&2, U32>, i: Nat) -> U32:
  le32(List.drop(&2, U32, xs, i))

def nat.at(xs: List<&2, U32>, i: Nat) -> Nat:
  U32.to_nat(u32.at(xs, i))

# n u32s from the head of xs
def u32s(n: Nat, +xs: List<&2, U32>) -> List<&2, U32>:
  match n:
    case 0n:
      Nil{}
    case 1n+p:
      le32(xs) <> u32s(p, List.drop(&2, U32, xs, 4n))

def product(xs: List<&2, U32>, acc: Nat) -> Nat:
  match xs:
    case Nil{}:
      acc
    case Con{h, t}:
      product(t, Nat.mul(U32.to_nat(h), acc))

def chars(xs: List<&2, U32>) -> String:
  match xs:
    case Nil{}:
      ""
    case Con{h, t}:
      SCon{Char.from_u32(h), chars(t)}

def at.fin(r: File & Result<&1, &1, U32 & String, List<&2, U32>>) -> IO(File & List<&2, U32>):
  match r:
    case Tuple{f, Done{xs}}:
      IO.pure(File & List<&2, U32>, (f, xs))
    case Tuple{f, Fail{e}}:
      IO.die(File & List<&2, U32>, 1, "ggml: cannot read the model file")

# up to n bytes at offset off
def at(f: File, off: U32, n: U32) -> IO(File & List<&2, U32>):
  IO.bind(File & Result<&1, &1, U32 & String, List<&2, U32>>, File & List<&2, U32>, File.read_at(f, off, n), at.fin)

# ---- the header

def hp(+xs: List<&2, U32>) -> HP:
  HP{nat.at(xs, 4n), nat.at(xs, 8n), nat.at(xs, 12n), nat.at(xs, 16n), nat.at(xs, 20n), nat.at(xs, 24n), nat.at(xs, 28n), nat.at(xs, 32n), nat.at(xs, 36n), nat.at(xs, 40n), nat.at(xs, 44n)}

# ---- the vocabulary: n tokens, each a u32 length and its bytes

def vocab.go(n: Nat, +xs: List<&2, U32>) -> List<&2, List<&2, U32>>:
  match n:
    case 0n:
      Nil{}
    case 1n+p:
      List.take(&2, U32, List.drop(&2, U32, xs, 4n), U32.to_nat(le32(xs))) <> vocab.go(p, List.drop(&2, U32, xs, Nat.add(4n, U32.to_nat(le32(xs)))))

# the bytes the n tokens take in the file
def vocab.size(ts: List<&2, List<&2, U32>>, acc: U32) -> U32:
  match ts:
    case Nil{}:
      acc
    case Con{h, t}:
      vocab.size(t, ((acc + 4 : U32) + U32.from_nat(List.length(&2, U32, h)) : U32))

# ---- the tensors

# a tensor's header: its sizes, their product, its name, its type, the offset of its numbers
type Hd is Data:
  Hd{dims: List<&2, U32>, n: Nat, name: String, ttype: U32, off: U32}

def hd.at(+nd: Nat, +len: Nat, +tt: U32, +off: U32, +xs: List<&2, U32>) -> Hd:
  Hd{u32s(nd, List.drop(&2, U32, xs, 12n)), product(u32s(nd, List.drop(&2, U32, xs, 12n)), 1n), chars(List.take(&2, U32, List.drop(&2, U32, xs, Nat.add(12n, Nat.mul(4n, nd))), len)), tt, (((off + 12 : U32) + (4 * U32.from_nat(nd) : U32) : U32) + U32.from_nat(len) : U32)}

# the header whose bytes are xs, read at offset off
def hd(+xs: List<&2, U32>, +off: U32) -> Hd:
  hd.at(nat.at(xs, 0n), nat.at(xs, 4n), u32.at(xs, 8n), off, xs)

# the loader's state: the file, the binary16 table, the tensors read so far by name, the offset of the
# next header, the file's size
type LS is Type:
  LS{f: File, tab: Array<F32>, m: Map<&1, Tensor>, off: U32, size: U32}

def put.f32(tab: Array<F32>, m: Map<&1, Tensor>, +size: U32, h: Hd, r: File & (Array<F32> & Result<&1, &1, U32 & String, U32>)) -> IO(LS):
  match h r:
    case Hd{dims, +n, name, tt, +off} Tuple{f, Tuple{a, Done{got}}}:
      IO.pure(LS, LS{f, tab, Map.set(&1, Tensor, m, name, Tensor{dims, n, a}), (off + (4 * U32.from_nat(n) : U32) : U32), size})
    case Hd{dims, n, name, tt, off} Tuple{f, Tuple{a, Fail{e}}}:
      IO.die(LS, 1, "ggml: cannot read the tensor " ++ name)

def put.f16.fin(f: File, m: Map<&1, Tensor>, +size: U32, dims: List<&2, U32>, +n: Nat, name: String, +off: U32, p: TA.P2) -> LS:
  match p:
    case TA.P2{tab, out}:
      LS{f, tab, Map.set(&1, Tensor, m, name, Tensor{dims, n, out}), (off + (2 * U32.from_nat(n) : U32) : U32), size}

def put.f16(tab: Array<F32>, m: Map<&1, Tensor>, +size: U32, h: Hd, r: File & (Array<F32> & Result<&1, &1, U32 & String, U32>)) -> IO(LS):
  match h r:
    case Hd{dims, +n, name, tt, +off} Tuple{f, Tuple{raw, Done{got}}}:
      IO.pure(LS, put.f16.fin(f, m, size, dims, n, name, off, F16.decode(Nat.div(Nat.add(n, 1n), 2n), raw, tab, K.zeros(Nat.add(n, 1n)))))
    case Hd{dims, n, name, tt, off} Tuple{f, Tuple{raw, Fail{e}}}:
      IO.die(LS, 1, "ggml: cannot read the tensor " ++ name)

def hd.n(h: Hd) -> Nat:
  match h:
    case Hd{dims, n, name, tt, off}:
      n

def hd.off(h: Hd) -> U32:
  match h:
    case Hd{dims, n, name, tt, off}:
      off

def hd.f16(h: Hd) -> Bool:
  match h:
    case Hd{dims, n, name, tt, off}:
      U32.is_eq(tt, 1)

def numbers(f16: Bool, f: File, tab: Array<F32>, m: Map<&1, Tensor>, +size: U32, +h: Hd) -> IO(LS):
  match f16:
    case False{}:
      IO.bind(File & (Array<F32> & Result<&1, &1, U32 & String, U32>), LS, BR.read_f32_into(f, 0, hd.off(h), U32.from_nat(hd.n(h)), K.zeros(hd.n(h)), 0), r => put.f32(tab, m, size, h, r))
    case True{}:
      IO.bind(File & (Array<F32> & Result<&1, &1, U32 & String, U32>), LS, BR.read_f32_into(f, 0, hd.off(h), U32.from_nat(Nat.div(Nat.add(hd.n(h), 1n), 2n)), K.zeros(Nat.div(Nat.add(hd.n(h), 1n), 2n)), 0), r => put.f16(tab, m, size, h, r))

def header(tab: Array<F32>, m: Map<&1, Tensor>, +off: U32, +size: U32, r: File & List<&2, U32>) -> IO(LS):
  (f, +xs) = r
  numbers(hd.f16(hd(xs, off)), f, tab, m, size, hd(xs, off))

def step.at(more: Bool, f: File, tab: Array<F32>, m: Map<&1, Tensor>, +off: U32, +size: U32) -> IO(LS):
  match more:
    case False{}:
      IO.pure(LS, LS{f, tab, m, off, size})
    case True{}:
      IO.bind(File & List<&2, U32>, LS, at(f, off, 512), r => header(tab, m, off, size, r))

# reads the tensor at the state's offset, if the file has one there
def step(s: LS) -> IO(LS):
  match s:
    case LS{f, tab, m, +off, +size}:
      step.at(U32.is_lt((off + 12 : U32), size), f, tab, m, off, size)

def tensors(fuel: Nat, s: LS) -> IO(LS):
  match fuel:
    case 0n:
      IO.pure(LS, s)
    case 1n+p:
      IO.bind(LS, LS, step(s), s2 => tensors(p, s2))

# ---- the whole file

# a model file's contents: its sizes, the mel filters (n_mel rows of n_fft), the tokens' bytes by id,
# and the tensors by name
type Raw is Type:
  Raw{hp: HP, n_mel: Nat, n_fft: Nat, filters: Array<F32>, vocab: List<&2, List<&2, U32>>, tensors: Map<&1, Tensor>}

def raw.fin(h: HP, +n_mel: Nat, +n_fft: Nat, filters: Array<F32>, vocab: List<&2, List<&2, U32>>, s: LS) -> IO(Raw):
  match s:
    case LS{f, tab, m, off, size}:
      do IO<Raw>:
        File.close(f)
        return Raw{h, n_mel, n_fft, filters, vocab, m}

def raw.d(h: HP, +n_mel: Nat, +n_fft: Nat, filters: Array<F32>, +voff: U32, +size: U32, r: File & List<&2, U32>) -> IO(Raw):
  (f, +xs) = r
  +vocab = vocab.go(nat.at(xs, 0n), List.drop(&2, U32, xs, 4n))
  IO.bind(LS, Raw, tensors(1024n, LS{f, F16.table(), Map.new(&1, Tensor), vocab.size(vocab, (voff + 4 : U32)), size}), s => raw.fin(h, n_mel, n_fft, filters, vocab, s))

def raw.c(h: HP, +n_mel: Nat, +n_fft: Nat, +size: U32, r: File & (Array<F32> & Result<&1, &1, U32 & String, U32>)) -> IO(Raw):
  match r:
    case Tuple{f, Tuple{filters, res}}:
      IO.bind(File & List<&2, U32>, Raw, at(f, (56 + (4 * U32.from_nat(Nat.mul(n_mel, n_fft)) : U32) : U32), 1572864), v => raw.d(h, n_mel, n_fft, filters, (56 + (4 * U32.from_nat(Nat.mul(n_mel, n_fft)) : U32) : U32), size, v))

def raw.b(+size: U32, r: File & List<&2, U32>) -> IO(Raw):
  (f, +xs) = r
  IO.bind(File & (Array<F32> & Result<&1, &1, U32 & String, U32>), Raw, BR.read_f32_into(f, 0, 56, U32.from_nat(Nat.mul(nat.at(xs, 48n), nat.at(xs, 52n))), K.zeros(Nat.mul(nat.at(xs, 48n), nat.at(xs, 52n))), 0), r2 => raw.c(hp(xs), nat.at(xs, 48n), nat.at(xs, 52n), size, r2))

def raw.a(r: File & Result<&1, &1, U32 & String, U32>) -> IO(Raw):
  match r:
    case Tuple{f, Done{+size}}:
      IO.bind(File & List<&2, U32>, Raw, at(f, 0, 56), h => raw.b(size, h))
    case Tuple{f, Fail{e}}:
      IO.die(Raw, 1, "ggml: cannot size the model file")

# the contents of the model file at `path`
def read(path: String) -> IO(Raw):
  do IO<Raw>:
    f : File <- IO.try(File, File.open(path, "r"))
    r : File & Result<&1, &1, U32 & String, U32> <- File.size(f)
    raw.a(r)
