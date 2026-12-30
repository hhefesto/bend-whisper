# Mel: Whisper's log-mel spectrogram, as whisper.cpp 1.9.5 computes it (its log_mel_spectrogram).
#
#   frames of 400 samples every 160, Hann window (periodic), 400-point transform, power of bins 0..200,
#   80 mel filters (the model file's), log10(max(., 1e-10)), then over the whole signal:
#   max(., biggest - 8), (. + 4) / 4.
#   The signal is padded as whisper.cpp pads it: 200 reflected samples before, 30 s of zeros after.
#
# 400 is not a power of two. As in whisper.cpp, the transform halves four times (400 = 16 x 25) and the
# sixteen 25-point pieces are direct sums; here the recursion is laid out flat: block b of the work array
# holds the 25-point transform of the samples at 16 t + bitrev4(b), and four passes of butterflies join
# blocks in pairs. The cosines and sines are whisper.cpp's table of 400 (cosf and sinf of 2 pi i / 400).
#
# A frame depends on its own 400 samples only, so the frames run in parallel (Par.range): each leaf of
# the fork tree computes its frames in its own arrays and writes its rows of the result. The clamp and
# the scale need the maximum of every frame, so they are a pass after the join.
#
# Result: frame-major, cell (i, j) = frame i, mel bin j, at i * 80 + j (whisper.cpp keeps it mel-major).
# Measured against whisper.cpp's own function (oracle/mel, test/MelCmp.bend), not proved.
import Base
import bend-ml-tensor-array@0.1.21.0/main.bend as TA
import ./Kernel.bend as K
import ./Par.bend as Par

# a twiddle: cos and sin of an angle
type Tw is Data:
  Tw{c: F32, s: F32}

# a mel filter: its weights on the bins lo, lo + 1, ...
type Filt is Data:
  Filt{lo: U32, ws: List<&2, F32>}

# the tables: the window, the 25 x 25 cosines and sines of the direct sums (row k: cos(2 pi k t / 25)),
# the twiddles of the four butterfly passes (25, 50, 100 and 200 of them), and the mel filters
type Cfg is Data:
  Cfg{hann: List<&2, F32>, c25: List<&2, F32>, s25: List<&2, F32>, tws: List<&2, List<&2, Tw>>, fb: List<&2, Filt>, n_mel: Nat}

def two.pi() -> F32:
  6.283185307179586

# 2 pi i / 400, as whisper.cpp's (2 * M_PI * i) / 400 then cosf's argument
def theta(+i: U32) -> F32:
  ((two.pi() * U32.to_f32(i) : F32) / 400.0 : F32)

def hann.go(n: Nat, +i: U32) -> List<&2, F32>:
  match n:
    case 0n:
      Nil{}
    case 1n+p:
      (0.5 * (1.0 - F32.cos(theta(i)) : F32) : F32) <> hann.go(p, (i + 1 : U32))

# row k of the 25 x 25 table: f(theta((16 k t) mod 400)) for t < 25
def t25.row(~f: F32 -> F32, n: Nat, +k: U32, +t: U32) -> List<&2, F32>:
  match n:
    case 0n:
      Nil{}
    case 1n+p:
      f(theta(U32.mod((16 * (k * t : U32) : U32), 400))) <> t25.row(~f, p, k, (t + 1 : U32))

def t25(~f: F32 -> F32, n: Nat, +k: U32) -> List<&2, F32>:
  match n:
    case 0n:
      Nil{}
    case 1n+p:
      List.append(&2, F32, t25.row(~f, 25n, k, 0), t25(~f, p, (k + 1 : U32)))

# the twiddles of a pass that joins blocks of `half` into blocks of 2 half: k * (200 / half) for k < half
def tw.go(n: Nat, +k: U32, +step: U32) -> List<&2, Tw>:
  match n:
    case 0n:
      Nil{}
    case 1n+p:
      Tw{F32.cos(theta((k * step : U32))), F32.sin(theta((k * step : U32)))} <> tw.go(p, (k + 1 : U32), step)

def tws() -> List<&2, List<&2, Tw>>:
  [tw.go(25n, 0, 8), tw.go(50n, 0, 4), tw.go(100n, 0, 2), tw.go(200n, 0, 1)]

# ---- the mel filters of the model file (n_mel rows of 201), each cut to its nonzero span

def head.zero(xs: List<&2, F32>) -> Bool:
  match xs:
    case Nil{}:
      False{}
    case Con{h, t}:
      F32.is_eq(h, 0.0)

# drops the zeros a list starts with
def lead.go(xs: List<&2, F32>, z: Bool) -> List<&2, F32>:
  match xs z:
    case Con{h, +t} True{}:
      lead.go(t, head.zero(t))
    case Con{h, t} False{}:
      h <> t
    case Nil{} _:
      Nil{}

def lead(+xs: List<&2, F32>) -> List<&2, F32>:
  lead.go(xs, head.zero(xs))

# the number of zeros a list starts with
def lead.count(xs: List<&2, F32>, z: Bool, n: U32) -> U32:
  match xs z:
    case Con{h, +t} True{}:
      lead.count(t, head.zero(t), (n + 1 : U32))
    case _ _:
      n

def filt(+row: List<&2, F32>) -> Filt:
  Filt{lead.count(row, head.zero(row), 0), List.reverse(&2, F32, lead(List.reverse(&2, F32, lead(row))))}

# the n cells from i as a list (i + n - 1 is the last)
def read.row(+n: Nat, +i: U32, a: Array<F32>) -> TA.AL:
  TA.read_l(Nat.sub(n, 1n), ((i + U32.from_nat(n) : U32) - 1 : U32), Nil{}, Array.get(F32, a, ((i + U32.from_nat(n) : U32) - 1 : U32)))

# the filters of the rows after the one already read (al), `more` of them, the next at cell i
def filters.go(more: Nat, +n_fft: Nat, +i: U32, al: TA.AL) -> List<&2, Filt>:
  match more al:
    case 0n TA.AL{c, +l}:
      [filt(l)]
    case 1n+p TA.AL{c, +l}:
      filt(l) <> filters.go(p, n_fft, (i + U32.from_nat(n_fft) : U32), read.row(n_fft, i, c))

# the filters of an array of n_mel (at least one) rows of n_fft weights from cell 0
def filters(n_mel: Nat, +n_fft: Nat, a: Array<F32>) -> List<&2, Filt>:
  filters.go(Nat.sub(n_mel, 1n), n_fft, U32.from_nat(n_fft), read.row(n_fft, 0, a))

def cfg(+n_mel: Nat, fb: List<&2, Filt>) -> Cfg:
  Cfg{hann.go(400n, 0), t25(~(x => F32.cos(x)), 25n, 0), t25(~(x => F32.sin(x)), 25n, 0), tws(), fb, n_mel}

def cfg.hann(c: Cfg) -> List<&2, F32>:
  match c:
    case Cfg{hann, c25, s25, tws, fb, n_mel}:
      hann

def cfg.c25(c: Cfg) -> List<&2, F32>:
  match c:
    case Cfg{hann, c25, s25, tws, fb, n_mel}:
      c25

def cfg.s25(c: Cfg) -> List<&2, F32>:
  match c:
    case Cfg{hann, c25, s25, tws, fb, n_mel}:
      s25

def cfg.tws(c: Cfg) -> List<&2, List<&2, Tw>>:
  match c:
    case Cfg{hann, c25, s25, tws, fb, n_mel}:
      tws

def cfg.fb(c: Cfg) -> List<&2, Filt>:
  match c:
    case Cfg{hann, c25, s25, tws, fb, n_mel}:
      fb

def cfg.n_mel(c: Cfg) -> Nat:
  match c:
    case Cfg{hann, c25, s25, tws, fb, n_mel}:
      n_mel

# ---- one frame

# a leaf's arrays: the padded signal (read), the result (its own rows written), the windowed frame (400),
# the transform (400 complex numbers, re and im interleaved), the power (201), the two 25 x 25 tables
type St is Type:
  St{pad: Array<F32>, y: Array<F32>, fr: Array<F32>, f: Array<F32>, pw: Array<F32>, c25: Array<F32>, s25: Array<F32>}

type W is Type:
  W{fr: Array<F32>, f: Array<F32>, pw: Array<F32>, c25: Array<F32>, s25: Array<F32>}

# fr[j] = hann[j] * pad[t] along the window
def win.go(hs: List<&2, F32>, +t: U32, +j: U32, fr: Array<F32>, r: Array<F32> & F32) -> TA.P2:
  match hs r:
    case Con{h, rest} Tuple{pad, x}:
      win.go(rest, (t + 1 : U32), (j + 1 : U32), Array.set(F32, fr, j, (h * x : F32)), Array.get(F32, pad, (t + 1 : U32)))
    case Nil{} Tuple{pad, x}:
      TA.P2{pad, fr}

# the 25-point sums of the samples fr[r + 16 t]: f[o + 2 k] = sum fr cos, f[o + 2 k + 1] = - sum fr sin
def d25.b(+o: U32, f: Array<F32>, pw: Array<F32>, c25: Array<F32>, x: TA.R) -> W:
  match x:
    case TA.R{fr, s25, im}:
      W{fr, Array.set(F32, f, (o + 1 : U32), F32.neg(im)), pw, c25, s25}

def d25.a(+k25: U32, +r: U32, +o: U32, f: Array<F32>, pw: Array<F32>, s25: Array<F32>, x: TA.R) -> W:
  match x:
    case TA.R{fr, c25, re}:
      d25.b(o, Array.set(F32, f, o, re), pw, c25, TA.dotg(25n, r, k25, 16, 1, 0.0, Array.get(F32, fr, r), Array.get(F32, s25, k25)))

def d25.k(n: Nat, +k25: U32, +r: U32, +o: U32, w: W) -> W:
  match n w:
    case 0n W{fr, f, pw, c25, s25}:
      W{fr, f, pw, c25, s25}
    case 1n+p W{fr, f, pw, c25, s25}:
      d25.k(p, (k25 + 25 : U32), r, (o + 2 : U32), d25.a(k25, r, o, f, pw, s25, TA.dotg(25n, r, k25, 16, 1, 0.0, Array.get(F32, fr, r), Array.get(F32, c25, k25))))

# block b holds the samples at 16 t + bitrev4(b)
def rev() -> List<&2, U32>:
  [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15]

def d25.blocks(rs: List<&2, U32>, +o: U32, w: W) -> W:
  match rs:
    case Nil{}:
      w
    case Con{r, rest}:
      d25.blocks(rest, (o + 50 : U32), d25.k(25n, 0, r, o, w))

# one butterfly: e at f[i], f[i + 1], o at f[j], f[j + 1]; e + w o and e - w o with w = (c, -s), as whisper.cpp
def bf.e(+i: U32, +j: U32, +er: F32, +ei: F32, +tr: F32, +ti: F32, f: Array<F32>) -> Array<F32>:
  Array.set(F32, Array.set(F32, Array.set(F32, Array.set(F32, f, i, (er + tr : F32)), (i + 1 : U32), (ei + ti : F32)), j, (er - tr : F32)), (j + 1 : U32), (ei - ti : F32))

def bf.d(+c: F32, +s: F32, +i: U32, +j: U32, +er: F32, +ei: F32, +or: F32, r: Array<F32> & F32) -> Array<F32>:
  (f, +oi) = r
  bf.e(i, j, er, ei, ((c * or : F32) + (s * oi : F32) : F32), ((c * oi : F32) - (s * or : F32) : F32), f)

def bf.c(+c: F32, +s: F32, +i: U32, +j: U32, +er: F32, +ei: F32, r: Array<F32> & F32) -> Array<F32>:
  (f, or) = r
  bf.d(c, s, i, j, er, ei, or, Array.get(F32, f, (j + 1 : U32)))

def bf.b(+c: F32, +s: F32, +i: U32, +j: U32, +er: F32, r: Array<F32> & F32) -> Array<F32>:
  (f, ei) = r
  bf.c(c, s, i, j, er, ei, Array.get(F32, f, j))

def bf.a(+c: F32, +s: F32, +i: U32, +j: U32, r: Array<F32> & F32) -> Array<F32>:
  (f, er) = r
  bf.b(c, s, i, j, er, Array.get(F32, f, (i + 1 : U32)))

def bf.go(tws: List<&2, Tw>, +i: U32, +h2: U32, f: Array<F32>) -> Array<F32>:
  match tws:
    case Nil{}:
      f
    case Con{Tw{+c, +s}, rest}:
      bf.go(rest, (i + 2 : U32), h2, bf.a(c, s, i, (i + h2 : U32), Array.get(F32, f, i)))

def bf.blocks(n: Nat, +tws: List<&2, Tw>, +i: U32, +h2: U32, f: Array<F32>) -> Array<F32>:
  match n:
    case 0n:
      f
    case 1n+p:
      bf.blocks(p, tws, (i + (2 * h2 : U32) : U32), h2, bf.go(tws, i, h2, f))

# the four passes: 8 joins of 25 + 25, 4 of 50 + 50, 2 of 100 + 100, 1 of 200 + 200 (h2: a half in cells)
def bf.levels(lv: List<&2, List<&2, Tw>>, +nb: Nat, +h2: U32, f: Array<F32>) -> Array<F32>:
  match lv:
    case Nil{}:
      f
    case Con{+tws, rest}:
      bf.levels(rest, Nat.div(nb, 2n), (2 * h2 : U32), bf.blocks(nb, tws, 0, h2, f))

# pw[k] = re^2 + im^2 of bin k
type PS is Type:
  PS{pw: Array<F32>, r: Array<F32> & F32}

def pw.step(+k: U32, +re: F32, pw: Array<F32>, r: Array<F32> & F32) -> PS:
  (f, +im) = r
  PS{Array.set(F32, pw, k, ((re * re : F32) + (im * im : F32) : F32)), Array.get(F32, f, ((2 * k : U32) + 2 : U32))}

def pw.go(n: Nat, +k: U32, s: PS) -> TA.P2:
  match n s:
    case 0n PS{pw, Tuple{f, x}}:
      TA.P2{f, pw}
    case 1n+p PS{pw, Tuple{f, +re}}:
      pw.go(p, (k + 1 : U32), pw.step(k, re, pw, Array.get(F32, f, ((2 * k : U32) + 1 : U32))))

# a filter's sum over the power, then y[o] = log10(max(sum, 1e-10))
def fl.dot(ws: List<&2, F32>, +k: U32, acc: F32, r: Array<F32> & F32) -> Array<F32> & F32:
  match ws r:
    case Nil{} Tuple{pw, x}:
      (pw, acc)
    case Con{w, rest} Tuple{pw, x}:
      fl.dot(rest, (k + 1 : U32), (acc + (x * w : F32) : F32), Array.get(F32, pw, (k + 1 : U32)))

def fl.set(+o: U32, y: Array<F32>, r: Array<F32> & F32) -> TA.P2:
  (pw, s) = r
  TA.P2{pw, Array.set(F32, y, o, F32.log10(F32.max(s, 0.0000000001)))}

def fl.go(fb: List<&2, Filt>, +o: U32, p: TA.P2) -> TA.P2:
  match fb p:
    case Nil{} TA.P2{pw, y}:
      TA.P2{pw, y}
    case Con{Filt{+lo, ws}, rest} TA.P2{pw, y}:
      fl.go(rest, (o + 1 : U32), fl.set(o, y, fl.dot(ws, lo, 0.0, Array.get(F32, pw, lo))))

def fr.e(pad: Array<F32>, fr: Array<F32>, f: Array<F32>, c25: Array<F32>, s25: Array<F32>, p: TA.P2) -> St:
  match p:
    case TA.P2{pw, y}:
      St{pad, y, fr, f, pw, c25, s25}

def fr.d(+cfg: Cfg, +i: U32, pad: Array<F32>, y: Array<F32>, fr: Array<F32>, c25: Array<F32>, s25: Array<F32>, p: TA.P2) -> St:
  match p:
    case TA.P2{f, pw}:
      fr.e(pad, fr, f, c25, s25, fl.go(cfg.fb(cfg), (i * U32.from_nat(cfg.n_mel(cfg)) : U32), TA.P2{pw, y}))

def fr.c(+cfg: Cfg, +i: U32, pad: Array<F32>, y: Array<F32>, w: W) -> St:
  match w:
    case W{fr, f, pw, c25, s25}:
      fr.d(cfg, i, pad, y, fr, c25, s25, pw.go(201n, 0, PS{pw, Array.get(F32, bf.levels(cfg.tws(cfg), 8n, 50, f), 0)}))

def fr.b(+cfg: Cfg, +i: U32, y: Array<F32>, f: Array<F32>, pw: Array<F32>, c25: Array<F32>, s25: Array<F32>, p: TA.P2) -> St:
  match p:
    case TA.P2{pad, fr}:
      fr.c(cfg, i, pad, y, d25.blocks(rev(), 0, W{fr, f, pw, c25, s25}))

# frame i: the 400 samples from pad[160 i], into row i of y
def fr.a(+cfg: Cfg, +i: U32, st: St) -> St:
  match st:
    case St{pad, y, fr, f, pw, c25, s25}:
      fr.b(cfg, i, y, f, pw, c25, s25, win.go(cfg.hann(cfg), (160 * i : U32), 0, fr, Array.get(F32, pad, (160 * i : U32))))

def frames.go(n: Nat, +cfg: Cfg, +i: U32, st: St) -> St:
  match n:
    case 0n:
      st
    case 1n+p:
      frames.go(p, cfg, (i + 1 : U32), fr.a(cfg, i, st))

def st.y(st: St) -> Array<F32>:
  match st:
    case St{pad, y, fr, f, pw, c25, s25}:
      y

# ---- the frames in parallel

# what the leaves share: the tables and the padded signal
type In is Type:
  In{cfg: Cfg, pad: Array<F32>}

# frames i0 .. i0 + n - 1, in arrays of the leaf's own, written into their rows of y
def leaf(s: In, i0: U32, n: Nat, y: Array<F32>) -> Array<F32>:
  match s:
    case In{+cfg, pad}:
      st.y(frames.go(n, cfg, i0, St{pad, y, K.zeros(400n), K.zeros(800n), K.zeros(201n), K.of.list(625n, cfg.c25(cfg)), K.of.list(625n, cfg.s25(cfg))}))

# ---- the whole signal

# max(x, lo), then (x + 4) / 4, over a[i .. i + n - 1]
def norm.go(n: Nat, +i: U32, +lo: F32, r: Array<F32> & F32) -> Array<F32>:
  match n r:
    case 0n Tuple{a, x}:
      a
    case 1n+p Tuple{a, x}:
      norm.go(p, (i + 1 : U32), lo, Array.get(F32, Array.set(F32, a, i, ((F32.max(x, lo) + 4.0 : F32) / 4.0 : F32)), (i + 1 : U32)))

# the spectrogram: n_len frames of n_mel numbers
type Mel is Type:
  Mel{n_len: Nat, n_mel: Nat, data: Array<F32>}

def mel.e(+cells: Nat, +n_len: Nat, +n_mel: Nat, r: Array<F32> & F32) -> Mel:
  (y, +top) = r
  Mel{n_len, n_mel, norm.go(cells, 0, (top - 8.0 : F32), Array.get(F32, y, 0))}

def mel.d(+n_len: Nat, +n_mel: Nat, y: Array<F32>) -> Mel:
  mel.e(Nat.mul(n_len, n_mel), n_len, n_mel, K.max(Nat.mul(n_len, n_mel), 0, y))

# n_len = (n + 480000) / 160 frames, of which the first min((n + 200) / 160 + 1, n_len) hold signal; the
# others are log10(1e-10) = -10
def mel.c(+cfg: Cfg, +n: Nat, +n_len: Nat, pad: Array<F32>) -> Mel:
  mel.d(n_len, cfg.n_mel(cfg), Par.range(~In, ~(s => i0 => k => y => leaf(s, i0, k, y)), Par.depth(Nat.min(Nat.add(Nat.div(Nat.add(n, 200n), 160n), 1n), n_len), 16n), 0, Nat.min(Nat.add(Nat.div(Nat.add(n, 200n), 160n), 1n), n_len), In{cfg, pad}, Array.new(F32, TA.cap_depth(Nat.mul(n_len, cfg.n_mel(cfg))), F32.neg(10.0))))

# the padded signal: 200 reflected samples (pad[199 - t] = pcm[1 + t]), the n samples, zeros
def mel.b(+cfg: Cfg, +n: Nat, p: TA.P2) -> Mel:
  match p:
    case TA.P2{pcm, pad}:
      mel.c(cfg, n, Nat.div(Nat.add(n, 480000n), 160n), K.p2.b(K.copy(Nat.min(200n, Nat.sub(n, 1n)), 1, 1, 199, 4294967295, pcm, pad)))

# the log-mel spectrogram of n samples at 16 kHz
def mel(+cfg: Cfg, +n: Nat, pcm: Array<F32>) -> Mel:
  mel.b(cfg, n, K.copy(n, 0, 1, 200, 1, pcm, K.zeros(Nat.add(n, 1000n))))
