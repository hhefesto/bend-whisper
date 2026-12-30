// oracle/logits: whisper.cpp's decoder logits after a given token sequence, through libwhisper's
// public API (the model's own mel, encoder and decoder; the encoder on the window from frame 0).
//   logits MODEL.bin IN.wav FLASH OUT.f32 TOKEN...
// FLASH is 0 or 1 (flash attention off or on). Writes the n_vocab logits that follow the last
// token as raw little-endian float32 and prints n_vocab and the largest logit's token.
#include "whisper.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: logits MODEL.bin IN.wav FLASH OUT.f32 TOKEN...\n"); return 2; }
    std::vector<float> pcm;
    {
        FILE * f = fopen(argv[2], "rb");
        if (!f) { perror(argv[2]); return 1; }
        unsigned char h[12];
        if (fread(h, 1, 12, f) != 12) return 1;
        for (;;) {
            unsigned char c[8];
            if (fread(c, 1, 8, f) != 8) return 1;
            uint32_t sz = c[4] | (c[5] << 8) | (c[6] << 16) | ((uint32_t) c[7] << 24);
            if (memcmp(c, "data", 4) == 0) {
                std::vector<int16_t> s(sz / 2);
                size_t got = fread(s.data(), 2, s.size(), f);
                s.resize(got);
                for (int16_t v : s) pcm.push_back(v / 32768.0f);
                break;
            }
            fseek(f, sz + (sz & 1), SEEK_CUR);
        }
        fclose(f);
    }
    ggml_backend_load_all();
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    cp.flash_attn = atoi(argv[3]) != 0;
    whisper_context * ctx = whisper_init_from_file_with_params(argv[1], cp);
    if (!ctx) return 1;
    std::vector<whisper_token> toks;
    for (int i = 5; i < argc; i++) toks.push_back(atoi(argv[i]));
    if (whisper_pcm_to_mel(ctx, pcm.data(), (int) pcm.size(), 4) != 0) return 1;
    if (whisper_encode(ctx, 0, 4) != 0) return 1;
    if (whisper_decode(ctx, toks.data(), (int) toks.size(), 0, 4) != 0) return 1;
    const int nv = whisper_n_vocab(ctx);
    const float * lg = whisper_get_logits(ctx) + (size_t) nv * (toks.size() - 1);
    int best = 0;
    for (int i = 1; i < nv; i++) if (lg[i] > lg[best]) best = i;
    FILE * o = fopen(argv[4], "wb");
    fwrite(lg, 4, nv, o);
    fclose(o);
    printf("%d %d %f\n", nv, best, lg[best]);
    whisper_free(ctx);
    return 0;
}
