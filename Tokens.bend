# Tokens: Whisper's special tokens and languages, as whisper.cpp numbers them from the vocabulary's size.
#
# A vocabulary of 51865 tokens or more is multilingual. The ids below eot are text (their bytes are in
# the model file); eot, sot, the languages, translate, transcribe, solm, prev, nosp and not follow, and
# the timestamps start at beg: token beg + k is the time 0.02 k seconds into the window.
import Base

type Sp is Data:
  Sp{nv: U32, multi: Bool, eot: U32, sot: U32, translate: U32, transcribe: U32, solm: U32, prev: U32, nosp: U32, not: U32, beg: U32}

def sp.at(+nv: U32, +multi: Bool, +m: U32, +dt: U32) -> Sp:
  Sp{nv, multi, (50256 + m : U32), (50257 + m : U32), (50357 + dt : U32), (50358 + dt : U32), (50359 + dt : U32), (50360 + dt : U32), (50361 + dt : U32), (50362 + dt : U32), (50363 + dt : U32)}

def sp.multi(+nv: U32, +multi: Bool) -> Sp:
  match multi:
    case True{}:
      sp.at(nv, True{}, 1, (nv - 51864 : U32))
    case False{}:
      sp.at(nv, False{}, 0, 0)

# the special tokens of a vocabulary of nv tokens
def sp(+nv: U32) -> Sp:
  sp.multi(nv, U32.is_ge(nv, 51865))

# the languages in id order: language k is the token sot + 1 + k
def langs() -> List<&2, String>:
  ["en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue"]

def lang.go(xs: List<&2, String>, +code: String, +i: U32) -> Maybe<&2, U32>:
  match xs:
    case Nil{}:
      None{}
    case Con{h, t}:
      Bool.pick(Maybe<&2, U32>, String.eq(h, code), Some{i}, lang.go(t, code, (i + 1 : U32)))

# a language code's id
def lang(+code: String) -> Maybe<&2, U32>:
  lang.go(langs(), code, 0)

# how many languages a vocabulary of nv tokens has (whisper.cpp's num_languages)
def n.langs(+s: Sp) -> U32:
  match s:
    case Sp{+nv, multi, eot, sot, translate, transcribe, solm, prev, nosp, not, beg}:
      ((nv - 51765 : U32) - Bool.to_u32(multi) : U32)

# what the decoder is given before the text: sot, and in a multilingual model the language and the task
def prompt(+s: Sp, +lang: U32) -> List<&2, U32>:
  match s:
    case Sp{nv, multi, eot, +sot, translate, +transcribe, solm, prev, nosp, not, beg}:
      match multi:
        case True{}:
          [sot, ((sot + 1 : U32) + lang : U32), transcribe]
        case False{}:
          [sot]

def beg(s: Sp) -> U32:
  match s:
    case Sp{nv, multi, eot, sot, translate, transcribe, solm, prev, nosp, not, beg}:
      beg

def eot(s: Sp) -> U32:
  match s:
    case Sp{nv, multi, eot, sot, translate, transcribe, solm, prev, nosp, not, beg}:
      eot

def sot(s: Sp) -> U32:
  match s:
    case Sp{nv, multi, eot, sot, translate, transcribe, solm, prev, nosp, not, beg}:
      sot

def prev(s: Sp) -> U32:
  match s:
    case Sp{nv, multi, eot, sot, translate, transcribe, solm, prev, nosp, not, beg}:
      prev

def nosp(s: Sp) -> U32:
  match s:
    case Sp{nv, multi, eot, sot, translate, transcribe, solm, prev, nosp, not, beg}:
      nosp
