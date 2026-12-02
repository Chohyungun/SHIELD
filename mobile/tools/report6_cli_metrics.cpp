#include "report6_native.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <sys/resource.h>

using Clock = std::chrono::steady_clock;

struct Timing {
    Clock::time_point start = Clock::now();
    long long first_ms = -1;

    long long elapsed_ms() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
    }

    void report(int code) const {
        rusage usage{};
        long long rss_kib = -1;
        if (getrusage(RUSAGE_SELF, &usage) == 0) {
            rss_kib = usage.ru_maxrss;
#ifdef __APPLE__
            rss_kib /= 1024;
#endif
        }
        std::fprintf(stderr, "NOVA508_REPORT6_METRICS %d %lld %lld %lld\n", code, first_ms, elapsed_ms(), rss_kib);
    }
};

int main(int argc, char **argv) {
    Timing timing;
    if (argc != 4) return 1;
    std::ifstream stream(argv[3], std::ios::binary);
    if (!stream) return 1;
    const std::string input((std::istreambuf_iterator<char>(stream)), {});
    const std::string mode(argv[1]);
    if (mode == "embed") {
        std::array<float, 1024> values{};
        const auto code = nova_report6_embed(argv[2], input.c_str(), values.data(), 4, nullptr, nullptr);
        timing.report(code);
        if (code != 0) return code;
        return std::fwrite(values.data(), sizeof(float), values.size(), stdout) == values.size() ? 0 : 1;
    }
    if (mode == "generate") {
        std::array<char, 32768> result{};
        size_t count = 0;
        const auto code = nova_report6_generate(argv[2], input.c_str(), result.data(), result.size(),
            &count, 4, 384, nullptr, [](void *user) {
                auto &t = *static_cast<Timing *>(user);
                t.first_ms = t.elapsed_ms();
            }, &timing);
        timing.report(code);
        if (code != 0) return code;
        return std::fwrite(result.data(), 1, count, stdout) == count ? 0 : 1;
    }
    return 1;
}
