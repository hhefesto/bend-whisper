# Whisper: speech to text. Signal -> segments of tokens -> text.
#
# `transcribe` is whisper.cpp's whisper_full with whisper-cli's defaults at temperature 0 and one decoder
# (-bs 1 -bo 1 -nf): windows of 30 s from frame `seek`, each conditioned on the tokens of the one before,
# the next starting where the last timestamp of this one says. That loop cannot be parallel: where a
# window starts, and what it is conditioned on, come out of decoding the one before it (inside a window
# the encoder and every product of the decoder are parallel: Encoder.bend, Decoder.bend).
# `Segments.bend` cuts the audio first and decodes the pieces in parallel.
import Base
import hhefesto-text@1.4.0.0/Utf8.bend as U8
import ./Kernel.bend as K
import ./Audio.bend as A
import ./Mel.bend as Mel
import ./Ggml.bend as G
import ./Model.bend as M
import ./Encoder.bend as E
import ./Decoder.bend as D
import ./Tokens.bend as T
import ./Greedy.bend as Gr
import ./Bpe.bend as Bp

# ---- what a run is given: the model's sizes, its special tokens, and the prompt's fixed end

# t: encoder positions; d: width; ah, th: the encoder's and the decoder's heads; nv: vocabulary;
# ctx: decoder positions; mels: mel bins; space: the token " "; mi: the latest first timestamp;
# n_max: the most tokens a window decodes; init: sot, language, task
type Cn is Data:
  Cn{t: Nat, d: Nat, ah: Nat, th: Nat, nv: Nat, ctx: Nat, mels: Nat, sp: T.Sp, space: U32, mi: U32, n_max: U32, init: List<&2, U32>}

def cn.t(c: Cn) -> Nat:
  match c:
    case Cn{t, d, ah, th, nv, ctx, mels, sp, space, mi, n_max, init}:
      t

def cn.d(c: Cn) -> Nat:
  match c:
    case Cn{t, d, ah, th, nv, ctx, mels, sp, space, mi, n_max, init}:
      d

def cn.ah(c: Cn) -> Nat:
  match c:
    case Cn{t, d, ah, th, nv, ctx, mels, sp, space, mi, n_max, init}:
      ah

def cn.th(c: Cn) -> Nat:
  match c:
    case Cn{t, d, ah, th, nv, ctx, mels, sp, space, mi, n_max, init}:
      th

def cn.nv(c: Cn) -> Nat:
  match c:
    case Cn{t, d, ah, th, nv, ctx, mels, sp, space, mi, n_max, init}:
      nv

def cn.ctx(c: Cn) -> Nat:
  match c:
    case Cn{t, d, ah, th, nv, ctx, mels, sp, space, mi, n_max, init}:
      ctx

def cn.mels(c: Cn) -> Nat:
  match c:
    case Cn{t, d, ah, th, nv, ctx, mels, sp, space, mi, n_max, init}:
      mels

def cn.sp(c: Cn) -> T.Sp:
  match c:
    case Cn{t, d, ah, th, nv, ctx, mels, sp, space, mi, n_max, init}:
      sp

def cn.n_max(c: Cn) -> U32:
  match c:
    case Cn{t, d, ah, th, nv, ctx, mels, sp, space, mi, n_max, init}:
      n_max

def cn.init(c: Cn) -> List<&2, U32>:
  match c:
    case Cn{t, d, ah, th, nv, ctx, mels, sp, space, mi, n_max, init}:
      init

def is.space(bs: List<&2, U32>) -> Bool:
  match bs:
    case Con{h, Nil{}}:
      U32.is_eq(h, 32)
    case _:
      False{}

# the id of the token whose bytes are one space (0 when the vocabulary has none)
def space.go(v: List<&2, List<&2, U32>>, +i: U32) -> U32:
  match v:
    case Nil{}:
      0
    case Con{h, t}:
      Bool.pick(U32, is.space(h), i, space.go(t, (i + 1 : U32)))

def cn(+h: G.HP, +vocab: List<&2, List<&2, U32>>, +lang: U32) -> Cn:
  match h:
    case G.HP{+n_vocab, +n_audio_ctx, n_audio_state, n_audio_head, n_audio_layer, +n_text_ctx, n_text_state, n_text_head, n_text_layer, n_mels, ftype}:
      +sp = T.sp(U32.from_nat(n_vocab))
      Cn{n_audio_ctx, n_text_state, n_audio_head, n_text_head, n_vocab, n_text_ctx, n_mels, sp, space.go(vocab, 0), U32.from_nat(Nat.div(Nat.add(Nat.mul(2n, n_audio_ctx), 30n), 60n)), U32.from_nat(Nat.sub(Nat.div(n_text_ctx, 2n), 4n)), T.prompt(sp, lang)}

# ---- a window

# live: whether the window was decoded (False: the audio had ended, and win means nothing)
type WR is Type:
  WR{live: Bool, enc: M.Enc, dec: M.Dec, mel: Array<F32>, win: Gr.Win}

def st.live(st: Gr.St) -> Bool:
  match st:
    case Gr.St{toks, plogs, n, tid0, has_ts, sd, rl, failed, done}:
      Bool.not(Bool.or(failed, done))

def st.head(st: Gr.St) -> U32:
  match st:
    case Gr.St{Con{h, t}, plogs, n, tid0, has_ts, sd, rl, failed, done}:
      h
    case _:
      0

# the state after choosing token number i from the logits
def pick(+c: Cn, +i: U32, +seek: U32, +seek_end: U32, +st: Gr.St, logits: Array<F32>) -> Gr.St:
  match c st:
    case Cn{t, d, ah, th, nv, ctx, mels, +sp, +space, +mi, +n_max, init} Gr.St{+toks, plogs, +n, tid0, +has_ts, +sd, rl, failed, done}:
      Gr.after(T.beg(sp), T.eot(sp), i, seek, seek_end, n_max, Gr.choose(sp, space, mi, toks, n, has_ts, sd, logits), st)

def next(live: Bool, +p: Nat, +id: U32, +c: Cn, s: D.DS) -> D.SO:
  match live:
    case True{}:
      D.step(True{}, p, id, cn.t(c), cn.d(c), cn.th(c), cn.nv(c), s)
    case False{}:
      D.SO{s, K.zeros(1n)}

# token after token, from the logits that follow the prompt (plen tokens), until the window ends, fails,
# or has n_max tokens
def go(fuel: Nat, live: Bool, +i: U32, +plen: Nat, +seek: U32, +seek_end: U32, +c: Cn, +st: Gr.St, r: D.SO) -> D.DS & Gr.St:
  match fuel live r:
    case 1n+f True{} D.SO{s, logits}:
      +st2 = pick(c, i, seek, seek_end, st, logits)
      +l2 = st.live(st2)
      go(f, l2, (i + 1 : U32), plen, seek, seek_end, c, st2, next(l2, Nat.add(plen, U32.to_nat(i)), st.head(st2), c, s))
    case _ _ D.SO{s, out}:
      (s, st)

def w.f(enc: M.Enc, mel: Array<F32>, +win: Gr.Win, s: D.DS) -> WR:
  match s:
    case D.DS{dec, cs}:
      WR{True{}, enc, dec, mel, win}

def w.e(+c: Cn, +seek: U32, +seek_end: U32, +nsp: F32, enc: M.Enc, mel: Array<F32>, r: D.DS & Gr.St) -> WR:
  (s, st) = r
  w.f(enc, mel, Gr.finish(T.beg(cn.sp(c)), seek, seek_end, nsp, st), s)

def w.d(+c: Cn, +plen: Nat, +seek: U32, +seek_end: U32, enc: M.Enc, mel: Array<F32>, s: D.DS, r: Array<F32> & F32) -> WR:
  (logits, nsp) = r
  w.e(c, seek, seek_end, nsp, enc, mel, go(U32.to_nat(cn.n_max(c)), True{}, 0, plen, seek, seek_end, c, Gr.st0(), D.SO{s, logits}))

def w.c(+c: Cn, +plen: Nat, +seek: U32, +seek_end: U32, enc: M.Enc, mel: Array<F32>, r: D.SO) -> WR:
  match r:
    case D.SO{s, logits}:
      w.d(c, plen, seek, seek_end, enc, mel, s, Gr.prob(cn.nv(c), T.nosp(cn.sp(c)), logits))

def w.a(+c: Cn, +prompt: List<&2, U32>, +seek: U32, +seek_end: U32, dec: M.Dec, r: E.ER) -> WR:
  match r:
    case E.ER{enc, mel, out}:
      w.c(c, List.length(&2, U32, prompt), seek, seek_end, enc, mel, D.feed(0n, prompt, cn.t(c), cn.d(c), cn.th(c), cn.nv(c), D.ready(cn.t(c), cn.d(c), cn.th(c), cn.ctx(c), dec, out)))

# the window at frame `seek` of a spectrogram of n_len frames, after the tokens `prompt`
def window(+c: Cn, +prompt: List<&2, U32>, +seek: U32, +seek_end: U32, enc: M.Enc, dec: M.Dec, +n_len: Nat, mel: Array<F32>) -> WR:
  w.a(c, prompt, seek, seek_end, dec, E.encode(cn.t(c), cn.d(c), cn.ah(c), cn.mels(c), enc, n_len, mel, U32.to_nat(seek)))

# ---- the windows of an audio, each after the one before

# the tokens of the text so far that the next window is conditioned on: the last ones, at most half
# the decoder's positions less one; none when under 5 s of audio are left
def cond(+c: Cn, +past: List<&2, U32>, +seek: U32, +seek_end: U32) -> List<&2, U32>:
  Bool.pick(List<&2, U32>, Bool.and(U32.is_gt(seek, 0), U32.is_ge((seek + 500 : U32), seek_end)), [], List.drop(&2, U32, past, Nat.sub(List.length(&2, U32, past), Nat.sub(Nat.div(cn.ctx(c), 2n), 1n))))

def prompt.of(+c: Cn, +cnd: List<&2, U32>) -> List<&2, U32>:
  match cnd:
    case Nil{}:
      cn.init(c)
    case Con{h, t}:
      T.prev(cn.sp(c)) <> List.append(&2, U32, cnd, cn.init(c))

def wnd(live: Bool, +c: Cn, +cnd: List<&2, U32>, +seek: U32, +seek_end: U32, enc: M.Enc, dec: M.Dec, +n_len: Nat, mel: Array<F32>) -> WR:
  match live:
    case True{}:
      window(c, prompt.of(c, cnd), seek, seek_end, enc, dec, n_len, mel)
    case False{}:
      WR{False{}, enc, dec, mel, Gr.Win{[], [], 0, 0, 0, True{}}}

def win.keep(w: Gr.Win) -> List<&2, U32>:
  match w:
    case Gr.Win{toks, keep, tid0, sd, step, quiet}:
      keep

def win.step(w: Gr.Win) -> U32:
  match w:
    case Gr.Win{toks, keep, tid0, sd, step, quiet}:
      step

type AR is Type:
  AR{enc: M.Enc, dec: M.Dec, mel: Array<F32>, segs: List<&2, Gr.Seg>}

# r: the window at `seek`, decoded after the tokens cnd; acc: the segments before it
def all.go(fuel: Nat, +c: Cn, +seek: U32, +seek_end: U32, +cnd: List<&2, U32>, +n_len: Nat, +acc: List<&2, Gr.Seg>, r: WR) -> AR:
  match fuel r:
    case 1n+f WR{True{}, enc, dec, mel, +win}:
      +past = List.append(&2, U32, cnd, win.keep(win))
      +seek2 = (seek + win.step(win) : U32)
      +cnd2 = cond(c, past, seek2, seek_end)
      all.go(f, c, seek2, seek_end, cnd2, n_len, List.append(&2, Gr.Seg, acc, Gr.segs(T.beg(cn.sp(c)), T.eot(cn.sp(c)), seek, win)), wnd(U32.is_lt((seek2 + 10 : U32), seek_end), c, cnd2, seek2, seek_end, enc, dec, n_len, mel))
    case _ WR{live, enc, dec, mel, win}:
      AR{enc, dec, mel, acc}

# the frames that hold signal: whisper.cpp's n_len_org
def frames(+n: Nat) -> Nat:
  Nat.add(1n, Nat.div(Nat.sub(Nat.add(n, 200n), 400n), 160n))

def tr.c(+h: G.HP, +cfg: Mel.Cfg, +vocab: List<&2, List<&2, U32>>, r: AR) -> M.Model & List<&2, Gr.Seg>:
  match r:
    case AR{enc, dec, mel, segs}:
      (M.Model{h, cfg, vocab, enc, dec}, segs)

def tr.b(+h: G.HP, +cfg: Mel.Cfg, +vocab: List<&2, List<&2, U32>>, +c: Cn, +init: List<&2, U32>, +seek_end: U32, enc: M.Enc, dec: M.Dec, m: Mel.Mel) -> M.Model & List<&2, Gr.Seg>:
  match m:
    case Mel.Mel{+n_len, n_mel, data}:
      tr.c(h, cfg, vocab, all.go(Nat.add(U32.to_nat(seek_end), 1n), c, 0, seek_end, cond(c, init, 0, seek_end), n_len, [], wnd(U32.is_lt(10, seek_end), c, cond(c, init, 0, seek_end), 0, seek_end, enc, dec, n_len, data)))

# the segments of a 16 kHz signal in the language `lang` (Tokens.lang), and the model handed back. `init`
# is the text before it, as tokens (whisper.cpp's initial prompt: what the first window is conditioned on)
def transcribe(m: M.Model, +lang: U32, +init: List<&2, U32>, a: A.Signal) -> M.Model & List<&2, Gr.Seg>:
  match m a:
    case M.Model{+h, +cfg, +vocab, enc, dec} A.Signal{rate, +n, pcm}:
      tr.b(h, cfg, vocab, cn(h, vocab, lang), init, U32.from_nat(frames(n)), enc, dec, Mel.mel(cfg, n, pcm))

# ---- text

# the text tokens (those under eot) of `toks`, as places in the vocabulary
def text.ids(+eot: U32, toks: List<&2, U32>) -> List<&2, Nat>:
  match toks:
    case Nil{}:
      []
    case Con{+id, t}:
      List.append(&2, Nat, Bool.pick(List<&2, Nat>, U32.is_lt(id, eot), [U32.to_nat(id)], []), text.ids(eot, t))

# their bytes: Bpe.decode, a homomorphism (LAWS.bend's bpe.app)
def bytes(+vocab: List<&2, List<&2, U32>>, +eot: U32, toks: List<&2, U32>) -> List<&2, U32>:
  Bp.decode(~U32, vocab, text.ids(eot, toks))

# the tokens of a text, as whisper.cpp's tokenize gives them (None when a byte begins no token)
def tokens(+vocab: List<&2, List<&2, U32>>, +text: List<&2, U32>) -> Maybe<&2, List<&2, Nat>>:
  Bp.encode(~U32, ~U32.is_eq, ~U32.to_nat, vocab, text)

def seg.toks(s: Gr.Seg) -> List<&2, U32>:
  match s:
    case Gr.Seg{t0, t1, toks}:
      toks

def toks(segs: List<&2, Gr.Seg>) -> List<&2, U32>:
  match segs:
    case Nil{}:
      []
    case Con{h, t}:
      List.append(&2, U32, seg.toks(h), toks(t))

# a segment's text
def seg.text(+vocab: List<&2, List<&2, U32>>, +eot: U32, s: Gr.Seg) -> String:
  U8.tx.utf8.lenient(bytes(vocab, eot, seg.toks(s)))

# the text of the segments
def text(+vocab: List<&2, List<&2, U32>>, +eot: U32, segs: List<&2, Gr.Seg>) -> String:
  U8.tx.utf8.lenient(bytes(vocab, eot, toks(segs)))
