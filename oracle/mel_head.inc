#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>
#define WHISPER_SAMPLE_RATE 16000
#define WHISPER_N_FFT 400
#define WHISPER_HOP_LENGTH 160
#define WHISPER_ASSERT(x) assert(x)
struct whisper_filters { int32_t n_mel; int32_t n_fft; std::vector<float> data; };
struct whisper_mel { int n_len; int n_len_org; int n_mel; std::vector<float> data; };
struct whisper_state { int64_t t_mel_us = 0; };
static int64_t ggml_time_us() { return 0; }
