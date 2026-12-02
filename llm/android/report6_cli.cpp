#include "report6_native.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

static int rank(const char *path, const std::string &input) {
    constexpr size_t dimension = 1024;
    constexpr size_t top_k = 4;
    std::array<float, dimension> query{};
    if (input.size() != sizeof(query)) return 1;
    std::memcpy(query.data(), input.data(), sizeof(query));
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) return 1;
    const auto size = stream.tellg();
    if (size <= 0) return 1;
    std::vector<uint8_t> vectors(static_cast<size_t>(size));
    if (!stream.seekg(0).read(reinterpret_cast<char *>(vectors.data()), size)) return 1;
    std::array<uint32_t, top_k> rows{};
    std::array<float, top_k> scores{};
    const auto code = nova_report6_corpus_topk(vectors.data(), vectors.size(), query.data(), top_k,
                                              rows.data(), scores.data());
    if (code != 0) return code;
    for (size_t i = 0; i < top_k; ++i) std::printf("%u\t%.8f\n", rows[i], scores[i]);
    return 0;
}

static int embed_stream(const char *model, std::istream &stream) {
    nova_report6_embedder *handle = nullptr;
    const int code = nova_report6_embedder_open(model, 4, nullptr, nullptr, &handle);
    if (code != 0) return code;
    const std::unique_ptr<nova_report6_embedder, decltype(&nova_report6_embedder_close)>
        owned(handle, nova_report6_embedder_close);
    std::string line;
    std::array<float, 1024> values{};
    while (std::getline(stream, line)) {
        if (line.find('\0') != std::string::npos) return 1;
        const int result = nova_report6_embedder_run(handle, line.c_str(), values.data());
        if (result != 0) return result;
        if (std::fwrite(values.data(), sizeof(float), values.size(), stdout) != values.size()) return 3;
    }
    return stream.eof() && std::fflush(stdout) == 0 ? 0 : 3;
}

int main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "runtime") {
        return std::puts(NOVA_REPORT6_LLAMA_REVISION) < 0 ? 3 : 0;
    }
    if (argc < 4) return 1;
    const std::string mode(argv[1]);
    if (argc != (mode == "generate-eval-adapter" ? 5 : 4)) return 1;
    std::ifstream file;
    if (std::string(argv[3]) != "-") {
        file.open(argv[3], std::ios::binary);
        if (!file) return 1;
    }
    auto &stream = file.is_open() ? static_cast<std::istream &>(file) : std::cin;
    if (mode == "embed-many") return embed_stream(argv[2], stream);
    const std::string input((std::istreambuf_iterator<char>(stream)), {});
    if (mode == "rank") return rank(argv[2], input);
    if (mode == "embed") {
        std::array<float, 1024> values{};
        const auto code = nova_report6_embed(argv[2], input.c_str(), values.data(), 4, nullptr, nullptr);
        if (code != 0) return code;
        std::fwrite(values.data(), sizeof(float), values.size(), stdout);
        return 0;
    }
    if (mode == "generate") {
        std::array<char, 32768> result{};
        size_t count = 0;
        const auto code = nova_report6_generate(argv[2], input.c_str(), result.data(), result.size(),
                                                 &count, 4, 512, nullptr, nullptr, nullptr);
        if (code != 0) return code;
        std::fwrite(result.data(), 1, count, stdout);
        return 0;
    }
    if (mode == "generate-eval" || mode == "generate-eval-adapter") {
        std::array<char, 32768> result{};
        size_t count = 0;
        nova_report6_generation_metrics metrics{};
        const auto code = mode == "generate-eval-adapter"
            ? nova_report6_generate_eval_adapter(argv[2], argv[4], input.c_str(), result.data(),
                                                 result.size(), &count, &metrics)
            : nova_report6_generate_eval(argv[2], input.c_str(), result.data(), result.size(), &count, &metrics);
        std::fprintf(stderr, "NOVA_METRICS %zu %zu %llu %d\n", metrics.prompt_tokens,
                     metrics.generated_tokens, static_cast<unsigned long long>(metrics.first_token_us),
                     metrics.stop_token);
        if (code == 0 || code == 4) std::fwrite(result.data(), 1, count, stdout);
        return code;
    }
    return 1;
}
