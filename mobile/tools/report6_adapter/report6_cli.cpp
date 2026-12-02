#include "report6_native.h"

#include <array>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>

int main(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "runtime") {
        return std::puts(NOVA_REPORT6_LLAMA_REVISION) < 0 ? 3 : 0;
    }
    if (argc != 4) return 1;
    std::ifstream stream(argv[3], std::ios::binary);
    if (!stream) return 1;
    const std::string input((std::istreambuf_iterator<char>(stream)), {});
    const std::string mode(argv[1]);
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
                                                 &count, 4, 384, nullptr, nullptr, nullptr);
        if (code != 0) return code;
        std::fwrite(result.data(), 1, count, stdout);
        return 0;
    }
    return 1;
}
