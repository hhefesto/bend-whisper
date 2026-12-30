# Model: Whisper's weights, taken by name from a ggml file's tensors and laid out for the products.
#
#   - a conv weight (out, in, 3) becomes (out, 3, in): row o is then the dot of 3 consecutive input frames,
#     so a convolution is one product over a window that slides over the frame-major input;
#   - the query, key and value matrices of a self-attention become one (3 d, d) matrix, and the key and
#     value of a cross-attention one (2 d, d): one product gives a position its q | k | v;
#   - biases and layer-norm weights are lists (plain data, shared freely by parallel tasks).
#
# A name the file lacks is collected, and `model` answers the missing names instead of a model.
import Base
import bend-ml-tensor-array@0.1.21.0/main.bend as TA
import ./Kernel.bend as K
import ./Mel.bend as Mel
import ./Ggml.bend as G

type Attn is Type:
  Attn{qkv: Array<F32>, qkvb: List<&2, F32>, ow: Array<F32>, ob: List<&2, F32>}

type Cross is Type:
  Cross{qw: Array<TA.T8>, qb: List<&2, F32>, kv: Array<F32>, kvb: List<&2, F32>, ow: Array<TA.T8>, ob: List<&2, F32>}

# a decoder self-attention: its matrices in cells of 8 (Kernel.pack), for one position at a time
type DAttn is Type:
  DAttn{qkv: Array<TA.T8>, qkvb: List<&2, F32>, ow: Array<TA.T8>, ob: List<&2, F32>}

type EncL is Type:
  EncL{ln1w: List<&2, F32>, ln1b: List<&2, F32>, attn: Attn, ln2w: List<&2, F32>, ln2b: List<&2, F32>, m1w: Array<F32>, m1b: List<&2, F32>, m2w: Array<F32>, m2b: List<&2, F32>}

type DecL is Type:
  DecL{ln1w: List<&2, F32>, ln1b: List<&2, F32>, attn: DAttn, ln2w: List<&2, F32>, ln2b: List<&2, F32>, cross: Cross, ln3w: List<&2, F32>, ln3b: List<&2, F32>, m1w: Array<TA.T8>, m1b: List<&2, F32>, m2w: Array<TA.T8>, m2b: List<&2, F32>}

type Enc is Type:
  Enc{c1w: Array<F32>, c1b: List<&2, F32>, c2w: Array<F32>, c2b: List<&2, F32>, pos: Array<F32>, layers: List<&1, EncL>, lnw: List<&2, F32>, lnb: List<&2, F32>}

type Dec is Type:
  Dec{tok: Array<F32>, tok8: Array<TA.T8>, pos: Array<F32>, layers: List<&1, DecL>, lnw: List<&2, F32>, lnb: List<&2, F32>}

type Model is Type:
  Model{hp: G.HP, mel: Mel.Cfg, vocab: List<&2, List<&2, U32>>, enc: Enc, dec: Dec}

# ---- taking tensors by name: a state of the tensors left and the names missed

type TS is Type:
  TS{m: Map<&1, G.Tensor>, miss: List<&2, String>}

def Get(-A: Type) -> Type:
  TS -> TS & A

def Get.pure(-A: Type, x: A) -> Get(A):
  s => (s, x)

def Get.bind.at(-A: Type, -B: Type, f: A -> Get(B), r: TS & A) -> TS & B:
  (s, x) = r
  f(x, s)

def Get.bind(-A: Type, -B: Type, m: Get(A), f: A -> Get(B)) -> Get(B):
  s => Get.bind.at(A, B, f, m(s))

type Got is Type:
  Got{n: Nat, a: Array<F32>}

def take.at(+name: String, miss: List<&2, String>, r: Map<&1, G.Tensor> & Maybe<&1, G.Tensor>) -> TS & Got:
  match r:
    case Tuple{m, Some{G.Tensor{dims, n, data}}}:
      (TS{m, miss}, Got{n, data})
    case Tuple{m, None{}}:
      (TS{m, name <> miss}, Got{0n, K.zeros(1n)})

def take.go(+name: String, s: TS) -> TS & Got:
  match s:
    case TS{m, miss}:
      take.at(name, miss, Map.pop(&1, G.Tensor, m, name))

def take(+name: String) -> Get(Got):
  s => take.go(name, s)

def got.a(g: Got) -> Array<F32>:
  match g:
    case Got{n, a}:
      a

def got.l(g: Got) -> List<&2, F32>:
  match g:
    case Got{n, a}:
      K.to.list(n, 0, a)

# a tensor's numbers as an array, and as a list
def arr(+name: String) -> Get(Array<F32>):
  Get.bind(Got, Array<F32>, take(name), g => Get.pure(Array<F32>, got.a(g)))

def vec(+name: String) -> Get(List<&2, F32>):
  Get.bind(Got, List<&2, F32>, take(name), g => Get.pure(List<&2, F32>, got.l(g)))

# ---- layouts

# a conv weight (out, cin, 3) as (out, 3, cin): cell ((o cin + i) 3 + k) goes to (o 3 + k) cin + i
def perm.go(n: Nat, +t: U32, +cin: Nat, +cu: U32, p: TA.P2) -> TA.P2:
  match n p:
    case 0n TA.P2{src, dst}:
      TA.P2{src, dst}
    case 1n+q TA.P2{src, dst}:
      perm.go(q, (t + 1 : U32), cin, cu, K.copy(cin, ((((t / 3 : U32) * cu : U32) * 3 : U32) + U32.mod(t, 3) : U32), 3, (t * cu : U32), 1, src, dst))

def perm(+out: Nat, +cin: Nat, src: Array<F32>) -> Array<F32>:
  K.p2.b(perm.go(Nat.mul(out, 3n), 0, cin, U32.from_nat(cin), TA.P2{src, K.zeros(Nat.mul(Nat.mul(out, 3n), cin))}))

# three (d, d) matrices as one (3 d, d); two as one (2 d, d)
def cat3(+dd: Nat, a: Array<F32>, b: Array<F32>, c: Array<F32>) -> Array<F32>:
  K.p2.b(K.copy(dd, 0, 1, U32.from_nat(Nat.mul(2n, dd)), 1, c, K.p2.b(K.copy(dd, 0, 1, U32.from_nat(dd), 1, b, K.p2.b(K.copy(dd, 0, 1, 0, 1, a, K.zeros(Nat.mul(3n, dd))))))))

def cat2(+dd: Nat, a: Array<F32>, b: Array<F32>) -> Array<F32>:
  K.p2.b(K.copy(dd, 0, 1, U32.from_nat(dd), 1, b, K.p2.b(K.copy(dd, 0, 1, 0, 1, a, K.zeros(Nat.mul(2n, dd))))))

def zeros.l(n: Nat) -> List<&2, F32>:
  List.replicate(F32, n, 0.0)

# ---- the model

# the self-attention whose tensors start with `pre` (as "encoder.blocks.0.attn"), d wide
def attn(+pre: String, +d: Nat) -> Get(Attn):
  do Get<Attn>:
    qw : Array<F32> <- arr(pre ++ ".query.weight")
    qb : List<&2, F32> <- vec(pre ++ ".query.bias")
    kw : Array<F32> <- arr(pre ++ ".key.weight")
    vw : Array<F32> <- arr(pre ++ ".value.weight")
    vb : List<&2, F32> <- vec(pre ++ ".value.bias")
    ow : Array<F32> <- arr(pre ++ ".out.weight")
    ob : List<&2, F32> <- vec(pre ++ ".out.bias")
    return Attn{cat3(Nat.mul(d, d), qw, kw, vw), List.append(&2, F32, qb, List.append(&2, F32, zeros.l(d), vb)), ow, ob}

def cross(+pre: String, +d: Nat) -> Get(Cross):
  do Get<Cross>:
    qw : Array<F32> <- arr(pre ++ ".query.weight")
    qb : List<&2, F32> <- vec(pre ++ ".query.bias")
    kw : Array<F32> <- arr(pre ++ ".key.weight")
    vw : Array<F32> <- arr(pre ++ ".value.weight")
    vb : List<&2, F32> <- vec(pre ++ ".value.bias")
    ow : Array<F32> <- arr(pre ++ ".out.weight")
    ob : List<&2, F32> <- vec(pre ++ ".out.bias")
    return Cross{K.pack(d, d, qw), qb, cat2(Nat.mul(d, d), kw, vw), List.append(&2, F32, zeros.l(d), vb), K.pack(d, d, ow), ob}

def enc.layer(+pre: String, +d: Nat) -> Get(EncL):
  do Get<EncL>:
    ln1w : List<&2, F32> <- vec(pre ++ ".attn_ln.weight")
    ln1b : List<&2, F32> <- vec(pre ++ ".attn_ln.bias")
    at : Attn <- attn(pre ++ ".attn", d)
    ln2w : List<&2, F32> <- vec(pre ++ ".mlp_ln.weight")
    ln2b : List<&2, F32> <- vec(pre ++ ".mlp_ln.bias")
    m1w : Array<F32> <- arr(pre ++ ".mlp.0.weight")
    m1b : List<&2, F32> <- vec(pre ++ ".mlp.0.bias")
    m2w : Array<F32> <- arr(pre ++ ".mlp.2.weight")
    m2b : List<&2, F32> <- vec(pre ++ ".mlp.2.bias")
    return EncL{ln1w, ln1b, at, ln2w, ln2b, m1w, m1b, m2w, m2b}

def dattn.of(+d: Nat, a: Attn) -> DAttn:
  match a:
    case Attn{qkv, qkvb, ow, ob}:
      DAttn{K.pack(Nat.mul(3n, d), d, qkv), qkvb, K.pack(d, d, ow), ob}

def dec.layer(+pre: String, +d: Nat) -> Get(DecL):
  do Get<DecL>:
    ln1w : List<&2, F32> <- vec(pre ++ ".attn_ln.weight")
    ln1b : List<&2, F32> <- vec(pre ++ ".attn_ln.bias")
    at : Attn <- attn(pre ++ ".attn", d)
    ln2w : List<&2, F32> <- vec(pre ++ ".cross_attn_ln.weight")
    ln2b : List<&2, F32> <- vec(pre ++ ".cross_attn_ln.bias")
    cr : Cross <- cross(pre ++ ".cross_attn", d)
    ln3w : List<&2, F32> <- vec(pre ++ ".mlp_ln.weight")
    ln3b : List<&2, F32> <- vec(pre ++ ".mlp_ln.bias")
    m1w : Array<F32> <- arr(pre ++ ".mlp.0.weight")
    +m1b : List<&2, F32> <- vec(pre ++ ".mlp.0.bias")
    m2w : Array<F32> <- arr(pre ++ ".mlp.2.weight")
    m2b : List<&2, F32> <- vec(pre ++ ".mlp.2.bias")
    return DecL{ln1w, ln1b, dattn.of(d, at), ln2w, ln2b, cr, ln3w, ln3b, K.pack(List.length(&2, F32, m1b), d, m1w), m1b, K.pack(d, List.length(&2, F32, m1b), m2w), m2b}

def enc.layers(n: Nat, +i: Nat, +d: Nat) -> Get(List<&1, EncL>):
  match n:
    case 0n:
      Get.pure(List<&1, EncL>, Nil{})
    case 1n+p:
      do Get<List<&1, EncL>>:
        l : EncL <- enc.layer("encoder.blocks." ++ Nat.show(i), d)
        rest : List<&1, EncL> <- enc.layers(p, 1n+i, d)
        return l <> rest

def dec.layers(n: Nat, +i: Nat, +d: Nat) -> Get(List<&1, DecL>):
  match n:
    case 0n:
      Get.pure(List<&1, DecL>, Nil{})
    case 1n+p:
      do Get<List<&1, DecL>>:
        l : DecL <- dec.layer("decoder.blocks." ++ Nat.show(i), d)
        rest : List<&1, DecL> <- dec.layers(p, 1n+i, d)
        return l <> rest

def enc(+n_mels: Nat, +d: Nat, +layers: Nat) -> Get(Enc):
  do Get<Enc>:
    c1w : Array<F32> <- arr("encoder.conv1.weight")
    c1b : List<&2, F32> <- vec("encoder.conv1.bias")
    c2w : Array<F32> <- arr("encoder.conv2.weight")
    c2b : List<&2, F32> <- vec("encoder.conv2.bias")
    pos : Array<F32> <- arr("encoder.positional_embedding")
    ls : List<&1, EncL> <- enc.layers(layers, 0n, d)
    lnw : List<&2, F32> <- vec("encoder.ln_post.weight")
    lnb : List<&2, F32> <- vec("encoder.ln_post.bias")
    return Enc{perm(d, n_mels, c1w), c1b, perm(d, d, c2w), c2b, pos, ls, lnw, lnb}

def dec.fin(pos: Array<F32>, ls: List<&1, DecL>, lnw: List<&2, F32>, lnb: List<&2, F32>, p: TA.PK) -> Dec:
  match p:
    case TA.PK{tok, tok8}:
      Dec{tok, tok8, pos, ls, lnw, lnb}

def dec(+nv: Nat, +d: Nat, +layers: Nat) -> Get(Dec):
  do Get<Dec>:
    tok : Array<F32> <- arr("decoder.token_embedding.weight")
    pos : Array<F32> <- arr("decoder.positional_embedding")
    ls : List<&1, DecL> <- dec.layers(layers, 0n, d)
    lnw : List<&2, F32> <- vec("decoder.ln.weight")
    lnb : List<&2, F32> <- vec("decoder.ln.bias")
    return dec.fin(pos, ls, lnw, lnb, K.pack.both(nv, d, tok))

def both(h: G.HP) -> Get(Enc & Dec):
  match h:
    case G.HP{+n_vocab, n_audio_ctx, +n_audio_state, n_audio_head, n_audio_layer, n_text_ctx, +n_text_state, n_text_head, n_text_layer, n_mels, ftype}:
      do Get<Enc & Dec>:
        e : Enc <- enc(n_mels, n_audio_state, n_audio_layer)
        d : Dec <- dec(n_vocab, n_text_state, n_text_layer)
        return (e, d)

def model.fin(+h: G.HP, c: Mel.Cfg, vocab: List<&2, List<&2, U32>>, r: TS & (Enc & Dec)) -> Result<&1, &1, List<&2, String>, Model>:
  match r:
    case Tuple{TS{m, Nil{}}, Tuple{e, d}}:
      Done{Model{h, c, vocab, e, d}}
    case Tuple{TS{m, Con{x, xs}}, ed}:
      Fail{x <> xs}

# the model of a file's contents, or the names of the tensors it lacks
def model(r: G.Raw) -> Result<&1, &1, List<&2, String>, Model>:
  match r:
    case G.Raw{+hp, +n_mel, +n_fft, filters, vocab, tensors}:
      model.fin(hp, Mel.cfg(n_mel, Mel.filters(n_mel, n_fft, filters)), vocab, both(hp, TS{tensors, Nil{}}))

def load.at(r: Result<&1, &1, List<&2, String>, Model>) -> IO(Model):
  match r:
    case Done{m}:
      IO.pure(Model, m)
    case Fail{names}:
      IO.die(Model, 1, "the model file lacks the tensors: " ++ String.join(names, " "))

# the model of the ggml file at `path`
def load(path: String) -> IO(Model):
  do IO<Model>:
    raw : G.Raw <- G.read(path)
    load.at(model(raw))

# ---- two handles to one model
#
# `fork` gives two models over the same weights: every array is shared (Base's Array.fork: two handles
# to one block, no copy), every record and list around them is built twice. A model's lists of layers
# are affine, and an affine list has one owner at run time too: a def that hands one such list to two
# users (as a + parameter of an @unsafe def would) leaves the second with cells the first has freed.
# So the weights are shared here, array by array, and nothing else is.
#
# What nothing checks (these defs are @unsafe): that no user writes a weight. Nothing in this library
# does: Encoder.bend and Decoder.bend only read them.

@unsafe
def fork.attn.at(+qkv: Array<F32>, +qkvb: List<&2, F32>, +ow: Array<F32>, +ob: List<&2, F32>) -> Attn & Attn:
  (Attn{qkv, qkvb, ow, ob}, Attn{qkv, qkvb, ow, ob})

@unsafe
def fork.attn(a: Attn) -> Attn & Attn:
  match a:
    case Attn{qkv, qkvb, ow, ob}:
      fork.attn.at(qkv, qkvb, ow, ob)

@unsafe
def fork.cross.at(+qw: Array<TA.T8>, +qb: List<&2, F32>, +kv: Array<F32>, +kvb: List<&2, F32>, +ow: Array<TA.T8>, +ob: List<&2, F32>) -> Cross & Cross:
  (Cross{qw, qb, kv, kvb, ow, ob}, Cross{qw, qb, kv, kvb, ow, ob})

@unsafe
def fork.cross(a: Cross) -> Cross & Cross:
  match a:
    case Cross{qw, qb, kv, kvb, ow, ob}:
      fork.cross.at(qw, qb, kv, kvb, ow, ob)

@unsafe
def fork.dattn.at(+qkv: Array<TA.T8>, +qkvb: List<&2, F32>, +ow: Array<TA.T8>, +ob: List<&2, F32>) -> DAttn & DAttn:
  (DAttn{qkv, qkvb, ow, ob}, DAttn{qkv, qkvb, ow, ob})

@unsafe
def fork.dattn(a: DAttn) -> DAttn & DAttn:
  match a:
    case DAttn{qkv, qkvb, ow, ob}:
      fork.dattn.at(qkv, qkvb, ow, ob)

@unsafe
def fork.encl.at(+ln1w: List<&2, F32>, +ln1b: List<&2, F32>, at: Attn & Attn, +ln2w: List<&2, F32>, +ln2b: List<&2, F32>, +m1w: Array<F32>, +m1b: List<&2, F32>, +m2w: Array<F32>, +m2b: List<&2, F32>) -> EncL & EncL:
  (a1, a2) = at
  (EncL{ln1w, ln1b, a1, ln2w, ln2b, m1w, m1b, m2w, m2b}, EncL{ln1w, ln1b, a2, ln2w, ln2b, m1w, m1b, m2w, m2b})

@unsafe
def fork.encl(l: EncL) -> EncL & EncL:
  match l:
    case EncL{ln1w, ln1b, attn, ln2w, ln2b, m1w, m1b, m2w, m2b}:
      fork.encl.at(ln1w, ln1b, fork.attn(attn), ln2w, ln2b, m1w, m1b, m2w, m2b)

@unsafe
def fork.decl.at(+ln1w: List<&2, F32>, +ln1b: List<&2, F32>, at: DAttn & DAttn, +ln2w: List<&2, F32>, +ln2b: List<&2, F32>, cr: Cross & Cross, +ln3w: List<&2, F32>, +ln3b: List<&2, F32>, +m1w: Array<TA.T8>, +m1b: List<&2, F32>, +m2w: Array<TA.T8>, +m2b: List<&2, F32>) -> DecL & DecL:
  (a1, a2) = at
  (c1, c2) = cr
  (DecL{ln1w, ln1b, a1, ln2w, ln2b, c1, ln3w, ln3b, m1w, m1b, m2w, m2b}, DecL{ln1w, ln1b, a2, ln2w, ln2b, c2, ln3w, ln3b, m1w, m1b, m2w, m2b})

@unsafe
def fork.decl(l: DecL) -> DecL & DecL:
  match l:
    case DecL{ln1w, ln1b, attn, ln2w, ln2b, cross, ln3w, ln3b, m1w, m1b, m2w, m2b}:
      fork.decl.at(ln1w, ln1b, fork.dattn(attn), ln2w, ln2b, fork.cross(cross), ln3w, ln3b, m1w, m1b, m2w, m2b)

def fork.encls.at(h: EncL & EncL, t: List<&1, EncL> & List<&1, EncL>) -> List<&1, EncL> & List<&1, EncL>:
  (h1, h2) = h
  (t1, t2) = t
  (h1 <> t1, h2 <> t2)

@unsafe
def fork.encls(ls: List<&1, EncL>) -> List<&1, EncL> & List<&1, EncL>:
  match ls:
    case Nil{}:
      (Nil{}, Nil{})
    case l <> t:
      fork.encls.at(fork.encl(l), fork.encls(t))

def fork.decls.at(h: DecL & DecL, t: List<&1, DecL> & List<&1, DecL>) -> List<&1, DecL> & List<&1, DecL>:
  (h1, h2) = h
  (t1, t2) = t
  (h1 <> t1, h2 <> t2)

@unsafe
def fork.decls(ls: List<&1, DecL>) -> List<&1, DecL> & List<&1, DecL>:
  match ls:
    case Nil{}:
      (Nil{}, Nil{})
    case l <> t:
      fork.decls.at(fork.decl(l), fork.decls(t))

@unsafe
def fork.enc.at(+c1w: Array<F32>, +c1b: List<&2, F32>, +c2w: Array<F32>, +c2b: List<&2, F32>, +pos: Array<F32>, ls: List<&1, EncL> & List<&1, EncL>, +lnw: List<&2, F32>, +lnb: List<&2, F32>) -> Enc & Enc:
  (l1, l2) = ls
  (Enc{c1w, c1b, c2w, c2b, pos, l1, lnw, lnb}, Enc{c1w, c1b, c2w, c2b, pos, l2, lnw, lnb})

@unsafe
def fork.enc(e: Enc) -> Enc & Enc:
  match e:
    case Enc{c1w, c1b, c2w, c2b, pos, layers, lnw, lnb}:
      fork.enc.at(c1w, c1b, c2w, c2b, pos, fork.encls(layers), lnw, lnb)

@unsafe
def fork.dec.at(+tok: Array<F32>, +tok8: Array<TA.T8>, +pos: Array<F32>, ls: List<&1, DecL> & List<&1, DecL>, +lnw: List<&2, F32>, +lnb: List<&2, F32>) -> Dec & Dec:
  (l1, l2) = ls
  (Dec{tok, tok8, pos, l1, lnw, lnb}, Dec{tok, tok8, pos, l2, lnw, lnb})

@unsafe
def fork.dec(d: Dec) -> Dec & Dec:
  match d:
    case Dec{tok, tok8, pos, layers, lnw, lnb}:
      fork.dec.at(tok, tok8, pos, fork.decls(layers), lnw, lnb)

def fork.at(+hp: G.HP, +mel: Mel.Cfg, +vocab: List<&2, List<&2, U32>>, e: Enc & Enc, d: Dec & Dec) -> Model & Model:
  (e1, e2) = e
  (d1, d2) = d
  (Model{hp, mel, vocab, e1, d1}, Model{hp, mel, vocab, e2, d2})

@unsafe
def fork(m: Model) -> Model & Model:
  match m:
    case Model{+hp, +mel, +vocab, enc, dec}:
      fork.at(hp, mel, vocab, fork.enc(enc), fork.dec(dec))
