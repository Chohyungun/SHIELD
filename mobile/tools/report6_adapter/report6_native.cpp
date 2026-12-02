#include "report6_native.h"
#include "llama.h"

#include <algorithm>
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
constexpr int output_limit = 384;

struct cancellation {
    nova_report6_cancel fn;
    void *user;

    bool requested() const { return fn && fn(user); }
};

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;
using sampler_ptr = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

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

int nova_report6_embed(const char *model_path, const char *input, float output[1024],
                       int threads, nova_report6_cancel cancel, void *user) {
    if (!model_path || !input || !output || threads < 1 || threads > 8) return 1;
    cancellation state{cancel, user};
    try {
        auto model = load_model(model_path, state);
        const auto *vocab = llama_model_get_vocab(model.get());
        auto tokens = tokenize(vocab, input, false);
        // Pinned Qwen3 embedding HF EOS is im_end (151645), not the GGUF default EOG.
        const auto eos = tokenize(vocab, "<|im_end|>", true);
        if (eos != std::vector<llama_token>{151645} || tokens.size() >= embedding_context
            || llama_model_n_embd(model.get()) != dimension) return 3;
        tokens.push_back(eos[0]);
        auto ctx = context(model.get(), threads, true, state);
        decode(ctx.get(), tokens.data(), tokens.size(), state);
        const auto *values = llama_get_embeddings_seq(ctx.get(), 0);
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
        return error_code(state);
    }
}

int nova_report6_generate(const char *model_path, const char *rendered_prompt,
                           char *output, size_t capacity, size_t *count, int threads,
                           int max_new_tokens, nova_report6_cancel cancel,
                           nova_report6_first_token first_token, void *user) {
    if (count) *count = 0;
    if (!model_path || !rendered_prompt || !output || !count || capacity == 0
        || threads < 1 || threads > 8 || max_new_tokens < 1 || max_new_tokens > output_limit) return 1;
    cancellation state{cancel, user};
    try {
        auto model = load_model(model_path, state);
        const auto *vocab = llama_model_get_vocab(model.get());
        auto tokens = tokenize(vocab, rendered_prompt, true);
        if (tokens.size() > input_limit) return 1;
        auto ctx = context(model.get(), threads, false, state);
        decode(ctx.get(), tokens.data(), tokens.size(), state);
        sampler_ptr sampler(llama_sampler_init_greedy(), llama_sampler_free);
        if (!sampler) return 3;

        std::string result;
        std::vector<char> piece(128);
        for (int i = 0; i < max_new_tokens; ++i) {
            if (state.requested()) return 2;
            auto token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
            if (llama_vocab_is_eog(vocab, token)) {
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
            result.append(piece.data(), size);
            decode(ctx.get(), &token, 1, state);
        }
        return 4; // truncation
    } catch (const std::exception &) {
        return error_code(state);
    }
}
