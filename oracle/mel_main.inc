// oracle/mel: whisper.cpp's own log_mel_spectrogram (cut from its source by build.sh), run on a
// 16 kHz mono PCM16 WAV with the filters of a ggml model, written as raw little-endian float32,
// mel-major as whisper.cpp keeps it: data[j * n_len + i] for mel bin j and frame i.
//   mel MODEL.bin IN.wav OUT.f32      prints: n_mel n_len n_len_org
int main(int argc, char ** argv) {
    if (argc != 4) { fprintf(stderr, "usage: mel MODEL.bin IN.wav OUT.f32\n"); return 2; }
    whisper_filters filters;
    {
        FILE * f = fopen(argv[1], "rb");
        if (!f) { perror(argv[1]); return 1; }
        fseek(f, 4 + 11 * 4, SEEK_SET);
        if (fread(&filters.n_mel, 4, 1, f) != 1 || fread(&filters.n_fft, 4, 1, f) != 1) return 1;
        filters.data.resize(filters.n_mel * filters.n_fft);
        if (fread(filters.data.data(), 4, filters.data.size(), f) != filters.data.size()) return 1;
        fclose(f);
    }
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
    whisper_state st;
    whisper_mel mel;
    log_mel_spectrogram(st, pcm.data(), (int) pcm.size(), WHISPER_SAMPLE_RATE, WHISPER_N_FFT, WHISPER_HOP_LENGTH,
                        filters.n_mel, 4, filters, false, mel);
    FILE * o = fopen(argv[3], "wb");
    fwrite(mel.data.data(), 4, mel.data.size(), o);
    fclose(o);
    printf("%d %d %d\n", mel.n_mel, mel.n_len, mel.n_len_org);
    return 0;
}
