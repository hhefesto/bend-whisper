// oracle/tokenize: whisper.cpp's tokens of every line of a text file (whisper_tokenize, the function
// whisper-cli's --prompt goes through).
//   tokenize MODEL.bin TEXT.txt
// prints a line of token ids for each line of the file.
#include "whisper.h"
#include "ggml-backend.h"
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: tokenize MODEL.bin TEXT.txt\n"); return 2; }
    ggml_backend_load_all();
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    whisper_context * ctx = whisper_init_from_file_with_params(argv[1], cp);
    if (!ctx) return 1;
    std::ifstream in(argv[2]);
    std::string line;
    while (std::getline(in, line)) {
        std::vector<whisper_token> t(4096);
        int n = whisper_tokenize(ctx, line.c_str(), t.data(), (int) t.size());
        if (n < 0) { fprintf(stderr, "too many tokens\n"); return 1; }
        for (int i = 0; i < n; i++) printf(i ? " %d" : "%d", t[i]);
        printf("\n");
    }
    whisper_free(ctx);
    return 0;
}
