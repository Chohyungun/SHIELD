// 가중치·추론 없이 고정 runtime의 인자 파서와 LOG 출력만 검사한다.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama-impl.h"
#include <cstring>

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    const auto kind = std::strcmp(argv[1], "embedding") == 0
        ? LLAMA_EXAMPLE_EMBEDDING : LLAMA_EXAMPLE_COMPLETION;
    common_init();
    common_params params;
    if (!common_params_parse(argc - 1, argv + 1, params, kind)) return 1;
    // 실제 libllama callback 경로. 합성 메시지이며 모델/GPU를 로드하지 않는다.
    LLAMA_LOG_INFO("synthetic_libllama_info: offloaded 29/29 layers to GPU\n");
    LOG("{\"native_probe\":true}\n");
    common_log_flush(common_log_main());
    return 0;
}
