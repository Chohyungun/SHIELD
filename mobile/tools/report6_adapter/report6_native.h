#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*nova_report6_cancel)(void *user);
typedef void (*nova_report6_first_token)(void *user);

// Success is 0. Errors leave count at zero and never publish partial output.
int nova_report6_embed(const char *model, const char *input, float output[1024],
                       int threads, nova_report6_cancel cancel, void *user);
int nova_report6_generate(const char *model, const char *rendered_prompt,
                           char *output, size_t capacity, size_t *count, int threads,
                           int max_new_tokens, nova_report6_cancel cancel,
                           nova_report6_first_token first_token, void *user);

#ifdef __cplusplus
}
#endif
