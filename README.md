# bend-whisper

Speech to text in [Bend](https://github.com/HigherOrderCO/Bend) 2: OpenAI's Whisper (tiny and base),
ported from [whisper.cpp](https://github.com/ggml-org/whisper.cpp) 1.9.5 and compared with it stage by
stage, the way a reference build is an oracle: the spectrogram, the logits, the tokens.

    AudioSignal -> Text

    Whisper.transcribe : Model -> language -> prompt -> Signal -> Model & List<Seg>
    Whisper.text       : vocabulary -> List<Seg> -> String

A signal is 16 kHz samples; a segment is a start, an end and its tokens; the model is one of the ggml
files whisper.cpp reads (`ggml-tiny.bin`, `ggml-base.bin`: one model for English, Spanish and 97 more
languages). The decoding is whisper.cpp's greedy one (`whisper-cli -bs 1 -bo 1 -nf`): its rules over
the logits, its timestamps, its windows of 30 s each conditioned on the text before, its initial
prompt.

Text to speech, and training on a voice, are not here.

## Use

    nix develop                                     # Bend 2.0.40 (and whisper.cpp 1.9.5, sox, gcc for the tests)
    bend Main.bend -o whisper                       # a minute and a few GB
    ./whisper ggml-tiny.bin in.wav                  # English
    ./whisper ggml-base.bin in.wav es               # Spanish
    ./whisper ggml-base.bin in.wav en prompt "Bend, Haskell, telomare."   # names it should know
    ./whisper ggml-base.bin long.wav en pieces 30 +RTS --threads 16       # cut at silences, pieces at once

    [00:00:00.000 --> 00:00:10.500]   And so my fellow Americans ask not what your country can do for you, ask what you can do for your country.

`in.wav` is PCM, 16 bits, 16 kHz, one or two channels (another rate is refused: `sox in.wav -r 16000
out.wav`). `tokens` after the language prints every segment's token ids; `cuts SECONDS` prints the
pieces only. As a library: `import hhefesto-whisper@1.0.0.0/Whisper.bend as W` (the Bend hub,
0x3cb800c5dc2bbe7316642aca6bc6e75a, published at 5d0faed; fetched into an empty `BEND_LIB`, its
`Main.bend` built and gave jfk.wav's text), or the files beside yours.

## The modules

| module | what it is |
|---|---|
| `Audio.bend` | a signal: its rate and samples; a WAV file read (ezaudio's parser) |
| `Mel.bend` | Whisper's log-mel spectrogram: 400-point transform (as 16 x 25), 80 bands, hop 160, its clamp and scale; the frames in parallel |
| `F16.bend`, `Ggml.bend` | the ggml model file: sizes, mel filters, vocabulary, tensors, binary16 widened exactly |
| `Model.bend` | the weights by name, the decoder's matrices packed in cells of 8; `fork`: two handles to one model |
| `Kernel.bend`, `MatVec.bend`, `Par.bend` | loops over arrays, matrix times vector, and the one fork tree every parallel loop runs on |
| `Encoder.bend` | two convolutions (one sliding product each), GELU, positions, the blocks (attention heads and rows in parallel) |
| `Decoder.bend` | one position at a time: self-attention with a cache of keys and values, cross-attention (keys and values once per window, heads in parallel), the logits over the vocabulary in 64 tasks |
| `Tokens.bend` | the special tokens and the 100 languages, as whisper.cpp numbers them |
| `Greedy.bend` | whisper.cpp's rules over the logits (what may follow what, timestamps in pairs and never back), its choice, its segments |
| `Bpe.bend` | text to tokens (whisper.cpp's `tokenize`) and back |
| `Whisper.bend` | the windows of a sound one after the other, the initial prompt, the text |
| `Segments.bend` | a long sound cut at its quietest places, the pieces decoded at once |
| `Wav.bend`, `Tree.bend`, `Round.bend` | what the laws are about: a WAV file as bytes, the fold of pieces by halves, the two preorders of speech and text |
| `LAWS.bend`, `PROOF.bend` | the laws and their proofs |
| `Main.bend` | the command line |

It builds on the Bend hub's `bend-ml-tensor-array` (matrix products, cells of 8), `bend-ml-binary-read`
(floats from a file), `emerging-ezaudio` (WAV), `bend-ml-nat-lemmas`, `bend-ml-bpe-tokenizer` (a lemma),
and ours: `hhefesto-squares` (Free.bend, Galois.bend), `hhefesto-text` (UTF-8), `hhefesto-wire`.

## The laws: what is exact

`bend PROOF.bend --verdict` says ALL PROOFS CHECK (13 laws, rechecked by the BendTT kernel; the files
they are about import no `@unsafe` and no foreign code). `mutants.zsh` plants 20 mistakes (a false
variant of each law, a needed hypothesis made empty, a bug in the definition) and the checker refuses
all 20.

| law | what it says |
|---|---|
| `wav.round` | a WAV file read back is the sound it was written from: `decode(encode(p)) = Some(p)`, whenever the rate and the data's size take four bytes each |
| `bpe.round`, `bpe.round.nat` | a text's tokens decode to the text: `encode(v, bs) = Some(ids)` gives `decode(v, ids) = bs`, for every vocabulary; for any byte type with a sound equality, and for Nat bytes with nothing assumed |
| `bpe.app` | decoding is a homomorphism: `decode(v, xs ++ ys) = decode(v, xs) ++ decode(v, ys)` |
| `tree.ext` | a fold of a list by halves, the halves at once, is the fold in order: bend-squares' `Free.ext`, the unique homomorphism into a monoid that extends the function of one piece |
| `pieces.app` | so decoding piece by piece is a homomorphism: pieces one after the other (a sound, a silence, a sound) give their segments one after the other, at every depth of the tree |
| `speech.l`, `speech.r` | given the round trip RT (what is said is what is heard: `stt(tts(t)) = t`), tts -\| stt, between texts under equality and sounds ordered by what is heard in them (bend-squares' `Galois.bend`) |
| `hearing.l`, `hearing.r` | and stt -\| tts: the two preorders are equivalent |
| `homophones` | RT is a hypothesis, and it fails for every stt once two texts are said the same |
| `say.rt`, `say.lost` | a model where RT holds (every symbol said twice, every other sample heard), in which what is heard and said again is not the sound: the counit is no identity |

What the laws do not say. RT for Whisper and a real voice is not a law and cannot be one (homophones):
it is to be measured on a corpus once there is a text to speech. `wav.round` is about `Wav.bend`, a
specification on lists; the reader the command line runs is ezaudio's, and `test/WavRound.bend` checks
the two agree both ways on 20,000 random words. `bpe.round` holds for U32 bytes if `U32.is_eq` is
sound, which the kernel cannot prove of a primitive. `Segments.run` is `Tree.fold` with the model's
weights handed to every leaf; a template's function is closed, so the weights cannot be inside
`Tree.fold`'s f, and `run` is a twin written with shared handles (`@unsafe`): that the twin is the fold
is checked by running it (`test/pieces.sh`), not by the kernel. That a sound is its pieces (cutting at
silence changes no word) is not a law either: it is what Measured says.

## Measured: against whisper.cpp 1.9.5 (nixpkgs)

Never called laws. `oracle/build.sh` builds the reference programs from nixpkgs' whisper.cpp (its own
mel function cut from its source; its logits and its tokenizer through libwhisper); `test/gate.sh` runs
`whisper-cli -bs 1 -bo 1 -nf` and compares token ids, segment by segment. The test sounds: `jfk.wav`
(11 s of speech), four synthetic sentences (espeak and Piper, English and Spanish, 5 to 7 s), and two
long ones made of them (45 s and 39 s, more than one window).

| stage | against | result |
|---|---|---|
| spectrogram | whisper.cpp's `log_mel_spectrogram` | largest difference 2.5e-5 on jfk.wav (4100 x 80 cells), 6.4e-5 on the others |
| logits | `whisper_decode` after the prompt, flash attention off | tiny: largest difference 0.0071 over 51865 logits (rms 0.0039), the same argmax; base, after 20 tokens: 0.0058 (rms 0.0029) |
| tokenizer | `whisper_tokenize` | the same ids on 12 lines (240 tokens: English, Spanish, CJK and Cyrillic, contractions, digits, white space), tiny and base |
| tokens, tiny | `whisper-cli` (its defaults) | the same on 7 of 7 sounds (26, 26, 23, 25, 24, 132 and 163 tokens) |
| tokens, tiny, with a prompt | `whisper-cli -nfa --prompt` | the same on 7 of 7 |
| tokens, base | `whisper-cli -nfa` | the same on 6 of 7; on jfk.wav ours closes a segment after "for you," and whisper.cpp does not (27 tokens, ours 28: the same words) |
| tokens, base, with a prompt | `whisper-cli -nfa --prompt` | the same on 7 of 7 |
| tokens, base | `whisper-cli` (flash attention on) | the same on 3 of 7 |
| pieces | `pieces` against `pieces-seq`; each piece cut out with sox, through `whisper-cli -nfa` | at once = in order, and each piece's tokens = whisper.cpp's, tiny and base, pieces of 30 s and of 12 s, both long sounds |

Why not every token of base. whisper.cpp's ggml does part of its arithmetic in binary16: GELU through a
table, the convolutions' columns, the decoder's cache of keys and values, and, with flash attention
(whisper-cli's default), the attention itself. This port is binary32 throughout. The logits then agree
to about 0.005, and a choice that close flips: on jfk.wav with base, the rule "a timestamp when the
timestamps together are more likely than any text token" is decided by a margin of +0.0007 here and
-0.0007 there. whisper.cpp disagrees with itself the same way: with base, flash attention on and off
give different tokens on 3 of the 7 sounds. Emulating the binary16 steps (tried: rounding at each of
those places, with a rounding checked against the CPU's on 2,000,000 values) did not bring the logits
closer, so it is not in the code.

## Parallel, and what is not

On every core: the spectrogram's frames; in the encoder, the convolutions' rows, the attention's heads
and the rows of every matrix product, block after block; in the decoder, the logits over the
vocabulary (64 tasks), the cross-attention's heads, and its keys and values once per window; with
`pieces`, whole pieces of the sound.

Not parallel, and why:
- the tokens of a window: each is chosen from the logits the one before gave (the decoder's own
  matrices times one vector are small: forks there cost more than they save, measured);
- the layers of a network: each reads the one before;
- the windows of a sound in order (`Whisper.transcribe`): where a window starts and what text it is
  conditioned on come out of decoding the one before. `Segments.transcribe` trades that conditioning
  for independence: it cuts first;
- where to cut (`Segments.pieces`): each cut is found from the one before; it reads a few hundred
  numbers. The energies under it are one pass of a multiply-add per sample, in order on purpose:
  computed by a fork tree of such small leaves, every later fork of the run stayed on one core
  (measured on jfk.wav: 5.7 s instead of 1.8 s).

## Speed

Measured 2026-12-30 on olimpo (Ryzen 7 3700X, 8 cores, 16 threads, no GPU), while it was busy with
other jobs (load average 12 to 35), each run alone inside `systemd-run -p CPUQuota=600%`; seconds, the
least of three runs (one run for one thread). Ours: load + transcribe, as `whisper` prints them;
whisper.cpp: `whisper-cli -bs 1 -bo 1 -nf`, its total time.

| model, sound | ours, 6 threads | ours, `pieces 30`, 6 threads | whisper.cpp `-t 6` | ours, 1 thread | whisper.cpp `-t 1` |
|---|---|---|---|---|---|
| tiny, jfk.wav (11 s) | 0.4 + 2.4 | 0.4 + 2.4 | 2.4 | 0.5 + 8.8 | 3.3 |
| tiny, 45 s (2 windows) | 0.5 + 6.0 | 0.5 + 5.1 | 11.7 | 0.5 + 20.1 | 8.8 |
| base, jfk.wav | 0.6 + 5.2 | 0.7 + 5.3 | 3.3 | 0.7 + 15.6 | 3.9 |
| base, 45 s | 0.8 + 13.7 | 0.7 + 10.0 | 12.1 | 0.7 + 37.5 | 13.7 |

What to read in it. On one thread, where the other jobs matter least, whisper.cpp is 2.3 to 4 times
faster: its SIMD kernels and BLAS against Bend's compiled loops (0.35 ns a multiply-add in the packed
products here). On 6 threads the two came out near each other, but that flatters this port: under this
load whisper.cpp's six threads were no faster than its one, and on an idle machine it would be ahead
by the one-thread ratio or more. No idle-machine numbers were taken.

The stages, tiny, jfk.wav, 6 threads (an earlier, quieter hour: load 5 to 14): spectrogram 18 ms;
encoder 1.4 s (one thread: 4.6 to 5.6 s); the cross-attention's keys and values 0.13 s a window; 8.6 ms
a token (whisper.cpp: 5.3 to 6.5 ms); the model's load 0.4 s, most of it packing the decoder's matrices.
`pieces 30` took 16% and 27% less time than the windows in order on the 45 s sound (two pieces): the
two pieces' token loops, each one core's work, run side by side. A piece costs a whole 30 s window of
the encoder however short it is, so short pieces cost more than they save (`pieces 12`: five encoder
passes for 45 s).

## Checking

    ./check.zsh      # the laws under --verdict, every module and test under --check-only (in `nix develop`)
    ./mutants.zsh    # 20 planted mistakes, each refused
    bash oracle/build.sh ORA            # whisper.cpp's mel, logits and tokenize, from nixpkgs
    bash test/gate.sh ./whisper MODEL.bin OUT jfk.wav:en es.wav:es ...      # tokens against whisper-cli
    bash test/pieces.sh ./whisper MODEL.bin OUT 30 long.wav:en             # the pieces, three ways

`test/MelCmp`, `test/LogitsCmp`, `test/TokCmp` and `test/WavRound` are the comparisons of the table
above; `test/Stages` and `test/Bench` time the stages.

The flake pins what all of it ran with: Bend 2.0.40 (upstream at 0e2f38f7, with BendTT for
`--verdict`), and the nixpkgs revision whose whisper.cpp is 1.9.5, which the test scripts name too.
`nix build .#hub` is the package as the hub has it. The flake has no `checks`: the modules import the
hub's packages, which Bend fetches when it first meets them, and a Nix build has no network. The models: `ggml-tiny.bin` and `ggml-base.bin` from
https://huggingface.co/ggerganov/whisper.cpp.

## Not done

- Whisper small and larger (nothing in the code is tied to a size; not run), beam search, temperature
  fallback, language detection, word timestamps, translation.
- A reader of the Hugging Face safetensors (the ggml files are read instead).
- Resampling: the input must be 16 kHz.
- A GPU: Bend's needs CUDA.
- Text to speech, the round trip measured, and refining the weights on a voice.
