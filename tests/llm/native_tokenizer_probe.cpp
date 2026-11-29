// cf659f24의 실제 토크나이저만 사용한다. 컨텍스트·가중치 텐서·추론은 만들지 않는다.
#include "llama.h"
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], params);
    if (!model) return 3;
    auto * vocab = llama_model_get_vocab(model);
    std::ifstream input(argv[2], std::ios::binary);
    if (!input) { llama_model_free(model); return 4; }
    const std::string text((std::istreambuf_iterator<char>(input)), {});
    std::printf("{\"vocab_only\":true,\"eos_id\":%d,\"bos_id\":%d,\"add_bos\":%s,\"add_eos\":%s,\"variants\":[",
                llama_vocab_eos(vocab), llama_vocab_bos(vocab),
                llama_vocab_get_add_bos(vocab) ? "true" : "false",
                llama_vocab_get_add_eos(vocab) ? "true" : "false");
    for (int mode = 0; mode < 3; ++mode) {
        const bool add_special = mode == 0;
        const bool parse_special = mode != 2;
        const int capacity = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0,
                                              add_special, parse_special);
        if (capacity <= 0) { llama_model_free(model); return 5; }
        std::vector<llama_token> tokens(capacity);
        const int n = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), capacity,
                                     add_special, parse_special);
        if (n != capacity) { llama_model_free(model); return 6; }
        std::printf("%s{\"add_special\":%s,\"parse_special\":%s,\"input_ids\":[", mode ? "," : "",
                    add_special ? "true" : "false", parse_special ? "true" : "false");
        for (int i = 0; i < n; ++i) std::printf("%s%d", i ? "," : "", tokens[i]);
        std::printf("]}");
    }
    std::printf("]}\n");
    llama_model_free(model);
    return 0;
}
