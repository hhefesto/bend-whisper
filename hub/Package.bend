# bend-whisper on the Bend hub: every module of it, so that an import of any one
# (hhefesto-whisper@VERSION/FILE.bend) finds it.
#
# Speech to text: OpenAI's Whisper (tiny and base, the ggml files whisper.cpp reads) in Bend 2, ported
# from whisper.cpp 1.9.5 and compared with it stage by stage. Whisper.transcribe: a 16 kHz signal's
# segments of tokens (whisper.cpp's greedy decoding, its windows, its initial prompt); Whisper.text:
# their text; Segments.transcribe: a long sound cut at its silences, the pieces decoded at once.
# Main.bend is the command line (bend Main.bend -o whisper).
#
# The laws (LAWS.bend, proved in PROOF.bend, `bend PROOF.bend --verdict`): a WAV file read back is the
# sound written (Wav.bend), a text's tokens decode to the text and decoding is a homomorphism
# (Bpe.bend), a fold of pieces by halves is Free.ext (Tree.bend), tts -| stt and stt -| tts given the
# round trip (Round.bend, bend-squares' Galois.bend). The rest is measured against whisper.cpp.
#
# The README, the oracle and the tests: https://github.com/hhefesto/bend-whisper. Bend 2.0.40.
import Base
import ./Wav.bend as Wav
import ./Bpe.bend as Bpe
import ./Tree.bend as Tree
import ./Round.bend as Round
import ./LAWS.bend as LAWS
import ./PROOF.bend as PROOF
import ./Kernel.bend as Kernel
import ./Par.bend as Par
import ./MatVec.bend as MatVec
import ./F16.bend as F16
import ./Audio.bend as Audio
import ./Mel.bend as Mel
import ./Ggml.bend as Ggml
import ./Model.bend as Model
import ./Encoder.bend as Encoder
import ./Decoder.bend as Decoder
import ./Tokens.bend as Tokens
import ./Greedy.bend as Greedy
import ./Whisper.bend as Whisper
import ./Segments.bend as Segments
import ./Main.bend as Main

# The package's version.
def version() -> String:
  "1.0.0.0"
