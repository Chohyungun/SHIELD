#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*nova_report6_cancel)(void *user);
typedef void (*nova_report6_first_token)(void *user);
typedef struct nova_report6_embedder nova_report6_embedder;
typedef struct nova_report6_generation_metrics {
    size_t prompt_tokens;
    size_t generated_tokens;
    uint64_t first_token_us;
    int32_t stop_token;
} nova_report6_generation_metrics;

// Success is 0. Errors leave count at zero and never publish partial output.
int nova_report6_embed(const char *model, const char *input, float output[1024],
                       int threads, nova_report6_cancel cancel, void *user);
// Each handle processes one document at a time. The caller owns the handle and its callback data.
int nova_report6_embedder_open(const char *model, int threads, nova_report6_cancel cancel,
                              void *user, nova_report6_embedder **handle);
int nova_report6_embedder_run(nova_report6_embedder *handle, const char *input, float output[1024]);
void nova_report6_embedder_close(nova_report6_embedder *handle);
// Rank the little-endian float16 corpus rows by cosine, breaking ties by row number.
int nova_report6_corpus_topk(const uint8_t *vectors, size_t bytes, const float query[1024],
                            size_t count, uint32_t *rows, float *cosines);
int nova_report6_generate(const char *model, const char *rendered_prompt,
                           char *output, size_t capacity, size_t *count, int threads,
                           int max_new_tokens, nova_report6_cancel cancel,
                           nova_report6_first_token first_token, void *user);
// Offline evaluation only. A capped response can return partial bytes with status 4.
int nova_report6_generate_eval(const char *model, const char *rendered_prompt,
                              char *output, size_t capacity, size_t *count,
                              nova_report6_generation_metrics *metrics);
int nova_report6_generate_eval_adapter(const char *model, const char *adapter,
                                      const char *rendered_prompt, char *output, size_t capacity,
                                      size_t *count, nova_report6_generation_metrics *metrics);

#ifdef __cplusplus
}
#endif
