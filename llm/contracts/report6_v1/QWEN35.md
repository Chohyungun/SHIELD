# Report6 생성 모델 Qwen3.5-2B 고정안

사용자 결정 2026-11-30 15:05 KST. 승인 모델은 `Qwen/Qwen3.5-2B` `15852e8c16360a2fea060d615a32b45270f8a8fc`. 파일별 지문은 별도로 승인된 모델 원장에서 확인한다. 공개 모델은 아래 공식 리비전에서 확인할 수 있다. 모델 파일 수신은 Colab 안에서 수행한다. 임베딩 모델은 기존 Qwen3-Embedding-0.6B Q4다. [Qwen 공식 모델](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc)

## 학습과 변환

- 원본은 멀티모달 조건부 생성 모델이다. 텍스트 24층은 Gated DeltaNet 18층과 full attention 6층이다. 고정 인덱스에서 `model.language_model.*` 320개 텐서를 text-only safetensors로 옮긴다. `Qwen3_5ForCausalLM`에 이름을 매핑하고 입력 임베딩과 LM head의 tied weight를 검사한다. 비전 297개와 MTP 15개 텐서는 학습기와 폰용 가중치에서 제외한다. [Transformers 아키텍처 문서](https://huggingface.co/docs/transformers/v5.5.4/en/model_doc/qwen3_5)
- 학습은 Transformers 5.5.4, PEFT 0.19.1, Accelerate 1.13.0, PyTorch 2.10.0 CUDA 12.8, torchvision 0.25.0, safetensors 0.7.0, huggingface-hub 1.7.2로 고정한다. 변환은 PyTorch 2.10.0 CPU를 별도 패키지 공간에 설치한다. LoRA r16·alpha 32·dropout 0.05는 attention q/k/v/o(24), DeltaNet qkv/z/a/b/out(90), MLP gate/up/down(72) projection에 적용한다. 텍스트 기반 가중치는 동결한다. [Transformers v5.5.4](https://github.com/huggingface/transformers/releases/tag/v5.5.4) · [PEFT v0.19.1](https://github.com/huggingface/peft/releases/tag/v0.19.1) · [PyTorch wheel 조합](https://pytorch.org/get-started/previous-versions/#v2100)
- 학습과 변환은 각각 시스템 패키지와 사용자 site를 차단한 Python 가상환경에서 실행한다. 학습 패키지 전체 이름·판본은 `TRAIN_PACKAGES.json`에 남긴다. 실행 초기에 Qwen3.5의 두 attention 종류를 포함하는 작은 모델에서 실제 LoRA 설정으로 단일 optimizer step과 어댑터 저장·재로드 검사를 수행한다. 리허설의 `L1_STEP_TIMING`은 torch 대체 경로의 스텝 실측을, `L1_FORMAL_ESTIMATE`는 정식 525/75행·3 epoch의 계산 시간을 기록한다.
- 2B 모델의 원본 템플릿은 추론 모드를 기본으로 끈다. 학습과 앱에서도 `enable_thinking=false`를 명시한다. assistant prefix의 빈 think 블록을 마스킹하고 정답 JSON 뒤에 대화 종료 `<|im_end|>`(248046)를 한 번 학습한다. 텍스트 모델의 설정 EOS와 토크나이저 PAD는 `<|endoftext|>`(248044)다. 고정 Jinja와 앱 ChatML의 입력 바이트 및 완성 턴의 종료 접미사를 350행에서 대조했다. [원본 chat template](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/chat_template.jinja) · [원본 tokenizer_config.json](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/tokenizer_config.json)
- 학습과 변환은 Transformers 5.5.4·Tokenizers 0.22.2·Jinja2 3.1.6을 사용한다. `fix_mistral_regex=False`를 명시한다. 실제 학습 토크나이저와 원본 `tokenizer.json`에서 읽은 Rust 토크나이저로 고정 표본과 모든 학습·검증 행의 프롬프트·정답 ID를 대조한다. ChatML과 완성 턴 접미사도 확인한다. 백엔드 규칙의 JSON 차이는 `TOKENIZER_RULES.json`에 남긴다. [Transformers 5.5.4 로더](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/tokenization_utils_tokenizers.py#L1141-L1259) · [Tokenizers 0.22.2](https://pypi.org/project/tokenizers/0.22.2/)
- F16·Q4_K_M의 `tokenizer.ggml.eos_token_id`는 248046, `tokenizer.ggml.padding_token_id`는 248044로 검사한다. 폰에서 `llama_vocab_is_eog`는 두 ID 모두를 종료로 처리한다. 로드한 어휘의 EOS와 두 EOG를 확인한 뒤 생성한다. 학습·폰의 응답 한도는 512토큰이다. 리허설 정답 35행이 기존 384를 넘었고, 최대 498토큰이었다. 입력 1,536 + 출력 512가 문맥 2,048에 들어간다. [고정 llama.cpp EOG 등록](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/llama-vocab.cpp#L3059-L3093)
- llama.cpp v1.1.0 주석 태그가 가리키는 커밋은 `171527522610996f5f0acf12334e185156ca8f44`다. 릴리스 API의 `target_commitish` 대신 태그 객체를 역참조한 커밋을 사용한다. `Qwen3_5ForCausalLM`을 등록한 공식 PR과 릴리스의 converter·qwen35 그래프·quantize 경로를 확인했다. BF16에 병합 후 `--outtype f16 --no-mtp`, 이어 CPU `llama-quantize … Q4_K_M`을 사용한다. 별도 `--mmproj` 작업 없이 텍스트 GGUF 한 개를 만든다. [v1.1.0 릴리스](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0) · [텍스트 converter PR](https://github.com/ggml-org/llama.cpp/pull/20119) · [Qwen3.5 그래프](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/src/models/qwen35.cpp)

## Android 어댑터가 쓰는 C API

| 호출 | cf659f24 → v1.1.0 | Android 적용 |
|---|---|---|
| `llama_batch_get_one` | 기존 인자·반환형 유지. v1.1에서 deprecated 표시 | 기존 어댑터는 호환 호출 유지. 후속 정리 때 `llama_batch_ext_init`·`llama_batch_ext_add_token`으로 이동 |
| `llama_decode` | 기존 인자·반환형 유지. v1.1에서 deprecated 표시 | 현재 decode 경로 유지. 후속 정리 때 `llama_process(…, LLAMA_PROCESS_TYPE_DECODE)` 검증 |
| `llama_backend_init`, `llama_model_default_params`, `llama_model_load_from_file`, `llama_model_free`, `llama_context_default_params`, `llama_init_from_model`, `llama_free` | 호출 형태 유지 | 동판 헤더에서 다시 링크한다. 기본 파라미터, mmap, CPU offload 0을 사용 |
| `llama_set_abort_callback`, `llama_model_get_vocab`, `llama_model_n_embd`, `llama_get_embeddings_seq`, `llama_tokenize`, `llama_token_to_piece`, `llama_vocab_eos`, `llama_vocab_is_eog`, `llama_sampler_init_greedy`, `llama_sampler_sample`, `llama_sampler_free` | 어댑터가 쓰는 호출 형태 유지 | 생성 EOS 248046과 두 EOG 248044·248046을 확인한다. 임베딩 EOS 151645·1,024차원·last/L2를 사용한다. |

[고정 릴리스 llama.h](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/include/llama.h)

## Android arm64와 계약 인계

```sh
cmake -S llm/android -B /tmp/report6-qwen35-arm64 -G Ninja \
  -DLLAMA_SOURCE=/path/to/llama.cpp-1715275 \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
  -DANDROID_STL=c++_static -DCMAKE_BUILD_TYPE=Release \
  -DGGML_OPENMP=OFF -DGGML_BLAS=OFF -DGGML_CPU_KLEIDIAI=OFF -DGGML_CCACHE=OFF \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF
cmake --build /tmp/report6-qwen35-arm64 --target nova508-report6 --parallel 4
```

- Android 앱의 `mobile/app/src/demo/java/org/nova508/ondevice/demo/report/PhoneExplanation.kt`에서 모델 ID와 `RUNTIME` 핀을 교체한다. 자산의 `generation_revision`을 호출 전에 검사한다. 기존 `ReportLanguage`의 비사고 ChatML과 302/303 요약 규칙은 위 바이트 대조를 기준으로 맞춘다. 리허설 자산은 `mode=internal_rehearsal`을 별도로 검사하며 화면 표시·감사와 USB 전송 경로를 분리한다. 리허설 응답을 일반 설명 블록으로 승격하거나 전송 후보에 넣으면 안 된다.
- `mobile/app/build.gradle.kts`의 기존 arm64 두 파일 슬롯에 새 `libnova508_report6.so`와 실행 파일 `nova508-report6`(패키징 이름 `libnova508_report6_cli.so`)을 넣는다. `report6-pins.json`의 native·CLI·manifest SHA와 Gradle 인자 `nova508.report6Pins`를 갱신한다. `gguf` 무압축과 실행 라이브러리 추출 설정을 이용한다.
- 공통 계약 v2에 넘길 변화는 `generator.model_id=Qwen/Qwen3.5-2B`와 그 `gguf_sha256`, `sft_run_id`, `prompt_template_sha`의 신규 실측 값이다. 자산 원장에 `generation_revision`을 담고 `runtime_revision`을 교체했다. 해당 SHA 필드와 timestamp의 형식, E02 검출·묶음 필드, 출처 ID 규칙은 현행 형식을 따른다. v2 공통 지문은 발행 뒤 반영한다.

## 메모리 계획

| 항목 | S22+ 8 GB | S23 8 GB |
|---|---:|---:|
| Qwen3.5 텍스트 Q4_K_M 파일 예상 | 1.29~1.40 GB | 1.29~1.40 GB |
| 임베딩 포함 두 GGUF 파일 | 1.69~1.80 GB | 1.69~1.80 GB |
| 생성 프로세스 예상 RSS(문맥 2,048) | 1.8~2.7 GiB | 1.8~2.7 GiB |
| 임베딩 프로세스 예상 RSS | 0.6~1.0 GiB | 0.6~1.0 GiB |
| 앱과 자식 합계 측정 상한 | PSS 3.5 GiB · RSS 4 GiB | PSS 3.5 GiB · RSS 4 GiB |

Q4 범위는 같은 모델의 텍스트 양자화 공개 사례를 참고했다. 이 표는 실측 전 메모리 계획이다. 기존 S22+ 앱 PSS 약 0.85 GiB, 모델 mmap 상주와 KV/DeltaNet·작업 버퍼를 고려해 예산을 잡았다. 임베딩 프로세스를 닫고 생성 프로세스를 열어 두 모델의 피크가 겹치지 않게 한다. 설치 파일과 첫 실행 자산 복사를 위해 다른 앱 데이터와 별도로 **4 GiB 여유**를 잡는다. 실폰에서 시스템 가용 1 GiB 이상, OOM 0, warm TTFT p95 15초·완료 p95 90초 목표를 확인한다. [동일 모델 양자화 파일 크기](https://huggingface.co/Xylolabs/Qwen3.5-2B-GGUF) · [Samsung S22+ 사양](https://news.samsung.com/us/new-samsung-galaxy-s22-s22-deliver-revolutionary-camera-experiences-day-night/) · [Samsung S23 사양](https://www.samsung.com/de/support/mobile-devices/vergleich-galaxy-s23-galaxy-s22/)
