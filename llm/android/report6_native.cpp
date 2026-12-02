#include "report6_native.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int dimension = 1024;
constexpr int input_limit = 1536;
constexpr int default_context = 2048;
constexpr int embedding_context = 512;
constexpr int output_limit = 512;
constexpr llama_token text_eos = 248044;
constexpr llama_token chat_eos = 248046;

struct cancellation {
    nova_report6_cancel fn;
    void *user;

    bool requested() const { return fn && fn(user); }
};

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;
using sampler_ptr = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;
using adapter_ptr = std::unique_ptr<llama_adapter_lora, decltype(&llama_adapter_lora_free)>;

model_ptr load_model(const char *path, cancellation &state) {
    static std::once_flag initialized;
    std::call_once(initialized, llama_backend_init);
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    params.progress_callback = [](float, void *data) {
        return !static_cast<cancellation *>(data)->requested();
    };
    params.progress_callback_user_data = &state;
    model_ptr model(llama_model_load_from_file(path, params), llama_model_free);
    if (!model) throw std::runtime_error("model");
    return model;
}

context_ptr context(llama_model *model, int threads, bool embeddings, cancellation &state) {
    auto params = llama_context_default_params();
    params.n_ctx = embeddings ? embedding_context : default_context;
    params.n_batch = params.n_ctx;
    params.n_ubatch = 512;
    params.n_threads = threads;
    params.n_threads_batch = threads;
    params.embeddings = embeddings;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (embeddings) params.pooling_type = LLAMA_POOLING_TYPE_LAST;
    context_ptr ctx(llama_init_from_model(model, params), llama_free);
    if (!ctx) throw std::runtime_error("context");
    llama_set_abort_callback(ctx.get(), [](void *data) {
        return static_cast<cancellation *>(data)->requested();
    }, &state);
    return ctx;
}

std::vector<llama_token> tokenize(const llama_vocab *vocab, const char *value, bool parse_special) {
    const size_t size = std::strlen(value);
    if (size == 0 || size > 32768) throw std::runtime_error("input size");
    int needed = -llama_tokenize(vocab, value, size, nullptr, 0, false, parse_special);
    if (needed <= 0 || needed > default_context) throw std::runtime_error("token budget");
    std::vector<llama_token> tokens(needed);
    const int count = llama_tokenize(vocab, value, size, tokens.data(), needed, false, parse_special);
    if (count != needed) throw std::runtime_error("tokenization");
    return tokens;
}

void decode(llama_context *ctx, llama_token *tokens, int count, const cancellation &state) {
    if (state.requested() || llama_decode(ctx, llama_batch_get_one(tokens, count)) != 0)
        throw std::runtime_error("decode");
}

int error_code(const cancellation &state) {
    return state.requested() ? 2 : 3;
}
} // namespace

struct nova_report6_embedder {
    cancellation state;
    model_ptr model;
    const llama_vocab *vocab;
    context_ptr ctx;

    nova_report6_embedder(const char *path, int threads, cancellation cancel)
        : state(cancel), model(load_model(path, state)), vocab(llama_model_get_vocab(model.get())),
          ctx(context(model.get(), threads, true, state)) {
        // Pinned Qwen3 embedding HF EOS is im_end (151645), not the GGUF default EOG.
        if (tokenize(vocab, "<|im_end|>", true) != std::vector<llama_token>{151645}
            || llama_model_n_embd(model.get()) != dimension) throw std::runtime_error("embedding model");
    }
};

int nova_report6_embedder_open(const char *path, int threads, nova_report6_cancel cancel,
                              void *user, nova_report6_embedder **handle) {
    if (!handle) return 1;
    *handle = nullptr;
    if (!path || threads < 1 || threads > 8) return 1;
    cancellation state{cancel, user};
    try {
        *handle = new nova_report6_embedder(path, threads, state);
        return 0;
    } catch (const std::exception &) {
        return error_code(state);
    }
}

int nova_report6_embedder_run(nova_report6_embedder *handle, const char *input, float output[1024]) {
    if (!handle || !input || !output) return 1;
    try {
        auto tokens = tokenize(handle->vocab, input, false);
        if (tokens.size() >= embedding_context) return 3;
        tokens.push_back(151645);
        auto *ctx = handle->ctx.get();
        // Clear attention state between input rows, including after a failed decode.
        llama_memory_clear(llama_get_memory(ctx), true);
        decode(ctx, tokens.data(), tokens.size(), handle->state);
        const auto *values = llama_get_embeddings_seq(ctx, 0);
        if (!values) return 3;
        double sum = 0.0;
        for (int i = 0; i < dimension; ++i) {
            if (!std::isfinite(values[i])) return 3;
            sum += static_cast<double>(values[i]) * values[i];
        }
        if (!std::isfinite(sum) || sum <= 0.0) return 3;
        const double norm = std::sqrt(sum);
        for (int i = 0; i < dimension; ++i) output[i] = static_cast<float>(values[i] / norm);
        return 0;
    } catch (const std::exception &) {
        return error_code(handle->state);
    }
}

void nova_report6_embedder_close(nova_report6_embedder *handle) {
    delete handle;
}

namespace {
float half_at(const uint8_t *data) {
    const uint32_t value = data[0] | uint32_t(data[1]) << 8;
    const uint32_t exponent = (value >> 10) & 31;
    const uint32_t fraction = value & 1023;
    if (exponent == 0) {
        const float magnitude = std::ldexp(static_cast<float>(fraction), -24);
        return value & 0x8000 ? -magnitude : magnitude;
    }
    const uint32_t sign = (value & 0x8000) << 16;
    const uint32_t bits = sign | ((exponent == 31 ? 255 : exponent + 112) << 23) | (fraction << 13);
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

struct corpus_hit {
    double cosine;
    uint32_t row;
};
} // namespace

int nova_report6_corpus_topk(const uint8_t *vectors, size_t bytes, const float query[1024],
                            size_t count, uint32_t *rows, float *cosines) {
    constexpr size_t row_bytes = 2 * dimension;
    const size_t size = bytes / row_bytes;
    if (!vectors || !query || !rows || !cosines || bytes % row_bytes || count == 0
        || count > size || size > UINT32_MAX) return 1;
    try {
        double square_query = 0;
        for (int i = 0; i < dimension; ++i) square_query += double(query[i]) * query[i];
        if (!(square_query >= .998 && square_query <= 1.003)) return 3;
        std::vector<corpus_hit> ranking;
        ranking.reserve(size);
        for (uint32_t row = 0; row < size; ++row) {
            const auto *data = vectors + row * row_bytes;
            double square_row = 0;
            double dot = 0;
            for (int i = 0; i < dimension; ++i) {
                const double value = half_at(data + 2 * i);
                square_row += value * value;
                dot += value * query[i];
            }
            if (!(square_row >= .998 && square_row <= 1.003)) return 3;
            ranking.push_back({std::clamp(dot / std::sqrt(square_query * square_row), -1.0, 1.0), row});
        }
        std::partial_sort(ranking.begin(), ranking.begin() + count, ranking.end(),
                          [](const corpus_hit &a, const corpus_hit &b) {
            return a.cosine == b.cosine ? a.row < b.row : a.cosine > b.cosine;
        });
        for (size_t i = 0; i < count; ++i) {
            rows[i] = ranking[i].row;
            cosines[i] = static_cast<float>(ranking[i].cosine);
        }
        return 0;
    } catch (const std::exception &) {
        return 3;
    }
}

int nova_report6_embed(const char *model_path, const char *input, float output[1024],
                       int threads, nova_report6_cancel cancel, void *user) {
    if (!input || !output) return 1;
    nova_report6_embedder *handle = nullptr;
    const int code = nova_report6_embedder_open(model_path, threads, cancel, user, &handle);
    if (code != 0) return code;
    const std::unique_ptr<nova_report6_embedder, decltype(&nova_report6_embedder_close)>
        owned(handle, nova_report6_embedder_close);
    return nova_report6_embedder_run(handle, input, output);
}

static int generate(const char *model_path, const char *rendered_prompt,
                           char *output, size_t capacity, size_t *count, int threads,
                           int max_new_tokens, nova_report6_cancel cancel,
                           nova_report6_first_token first_token, void *user,
                           nova_report6_generation_metrics *metrics, const char *adapter_path = nullptr) {
    const auto started = std::chrono::steady_clock::now();
    if (metrics) *metrics = {0, 0, 0, -1};
    if (count) *count = 0;
    if (!model_path || !rendered_prompt || !output || !count || capacity == 0
        || threads < 1 || threads > 8 || max_new_tokens < 1 || max_new_tokens > output_limit) return 1;
    cancellation state{cancel, user};
    try {
        auto model = load_model(model_path, state);
        adapter_ptr adapter(adapter_path ? llama_adapter_lora_init(model.get(), adapter_path) : nullptr,
                            llama_adapter_lora_free);
        if (adapter_path && !adapter) return 3;
        const auto *vocab = llama_model_get_vocab(model.get());
        if (llama_vocab_eos(vocab) != chat_eos || !llama_vocab_is_eog(vocab, chat_eos)
            || !llama_vocab_is_eog(vocab, text_eos)) return 3;
        auto tokens = tokenize(vocab, rendered_prompt, true);
        if (metrics) metrics->prompt_tokens = tokens.size();
        if (tokens.size() > input_limit) return 1;
        auto ctx = context(model.get(), threads, false, state);
        if (adapter) {
            auto *weights = adapter.get();
            float scale = 1.0f;
            if (llama_set_adapters_lora(ctx.get(), &weights, 1, &scale) != 0) return 3;
        }
        decode(ctx.get(), tokens.data(), tokens.size(), state);
        sampler_ptr sampler(llama_sampler_init_greedy(), llama_sampler_free);
        if (!sampler) return 3;

        std::string result;
        std::vector<char> piece(128);
        for (int i = 0; i < max_new_tokens; ++i) {
            if (state.requested()) return 2;
            auto token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
            if (llama_vocab_is_eog(vocab, token)) {
                if (metrics) metrics->stop_token = token;
                if (result.empty()) return 3;
                std::memcpy(output, result.data(), result.size());
                *count = result.size();
                return 0;
            }
            int size = llama_token_to_piece(vocab, token, piece.data(), piece.size(), 0, false);
            if (size < 0) {
                piece.resize(-size);
                size = llama_token_to_piece(vocab, token, piece.data(), piece.size(), 0, false);
            }
            if (size < 0 || result.size() + static_cast<size_t>(size) > capacity) return 3;
            if (size > 0 && result.empty() && first_token) first_token(user);
            if (metrics) {
                if (metrics->generated_tokens == 0) {
                    metrics->first_token_us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - started).count();
                }
                ++metrics->generated_tokens;
            }
            result.append(piece.data(), size);
            decode(ctx.get(), &token, 1, state);
        }
        if (metrics) {
            std::memcpy(output, result.data(), result.size());
            *count = result.size();
        }
        return 4; // truncation
    } catch (const std::exception &) {
        return error_code(state);
    }
}

int nova_report6_generate(const char *model_path, const char *rendered_prompt,
                          char *output, size_t capacity, size_t *count, int threads,
                          int max_new_tokens, nova_report6_cancel cancel,
                          nova_report6_first_token first_token, void *user) {
    return generate(model_path, rendered_prompt, output, capacity, count, threads,
                    max_new_tokens, cancel, first_token, user, nullptr);
}

int nova_report6_generate_eval(const char *model_path, const char *rendered_prompt,
                              char *output, size_t capacity, size_t *count,
                              nova_report6_generation_metrics *metrics) {
    if (!metrics) return 1;
    return generate(model_path, rendered_prompt, output, capacity, count, 4, 512,
                    nullptr, nullptr, nullptr, metrics);
}

int nova_report6_generate_eval_adapter(const char *model_path, const char *adapter_path,
                                      const char *rendered_prompt, char *output, size_t capacity,
                                      size_t *count, nova_report6_generation_metrics *metrics) {
    if (!adapter_path || !metrics) return 1;
    return generate(model_path, rendered_prompt, output, capacity, count, 4, 512,
                    nullptr, nullptr, nullptr, metrics, adapter_path);
}
