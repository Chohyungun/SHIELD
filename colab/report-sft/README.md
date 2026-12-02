# 보고서 언어모델 SFT

런타임을 확인하고 리허설한 뒤 생성 검증과 정식 학습을 따로 진행했습니다. 이어 중앙 학습의 LoRA, QLoRA, CAR-LoRA를 비교했습니다. L4에서 병합 BF16 모델로 합성 검증 75건의 응답을 생성했습니다. CAR-LoRA 방식은 직접 구현했습니다. 정식 학습과 생성 검증의 시작 셀은 입력 지문을 확인한 뒤 부트스트랩을 호출합니다.

정식 SFT를 당시 조건으로 실행하려면 별도로 보관한 실행용 소스 사본이 필요합니다. `configs/llm/report6_cell_inputs.sha256`은 그 사본과 승인 파일을 검증하는 목록입니다. 공개 소스 중 일부는 당시 사본과 지문이 다릅니다. 실행용 소스 사본의 `configs/llm/approvals/`에 모델과 런타임의 승인 JSON을 두고 지문을 대조합니다. 가중치와 런타임은 실행 설정에 지정한 별도 경로에서 불러옵니다. 공개 저장소는 구현과 실행 기록을 읽고 합성 시험을 돌리는 데 사용할 수 있습니다.

[`d3-colab-bootstrap.py`](d3-colab-bootstrap.py)의 소스 커밋 오류는 풀어 놓은 소스 ZIP의 `SOURCE_COMMIT`과 셀에서 기대하는 리비전을 대조하라는 뜻입니다. 리허설 데이터 원장 오류는 자료 ZIP의 `DATASET.json`에서 `rehearsal: true`를 확인하면 원인을 찾을 수 있습니다.

이전에 실행한 시작 셀도 소스 ZIP의 `SOURCE_COMMIT`, 자료 ZIP의 `DATASET.json`, 파일 목록의 지문을 먼저 확인합니다. 과거 오류에 붙은 실행 구분 이름은 표의 시작 셀을 가리킵니다. 소스 커밋 오류라면 해당 셀의 `SOURCE_COMMIT` 값을, 리허설 원장 오류라면 자료 ZIP의 `rehearsal` 값과 SHA-256을 확인하세요.

## Qwen 리허설의 로컬 스냅샷

[스냅샷 분리 셀](rehearsal-qwen-isolated-01.py)은 Qwen 리허설을 새 모델 경로에서 시작하기 전에, 앞선 실행이 사용한 스냅샷을 보존할 때 썼습니다. 현재 경로의 모델을 읽거나 쓰는 학습·다운로드가 끝난 뒤 Colab VM에서 실행합니다. 먼저 새 실행 폴더의 존재 여부를 출력합니다. 폴더가 표시되면 이미 시작한 실행이 스냅샷을 쓰는지 확인하고 작업을 분리하세요. 셀은 실행 중인 작업을 감지하거나 중단하는 기능이 없습니다.

기존 모델 폴더가 있으면 같은 상위 디렉터리에서 이름에 `.runb-keep`을 붙입니다. 모델 파일을 복사하거나 삭제하지 않으면서 다음 리허설이 원래 경로에서 모델을 준비할 수 있게 하는 동작입니다. 보존 이름이 이미 있으면 `KEEP_ALREADY_EXISTS`를 출력하고 이름을 바꾸지 않습니다. 이 경우 원래 폴더와 보존 폴더의 내용과 사용 중인 실행을 먼저 확인합니다. 원래 모델 폴더가 없으면 이름 변경 없이 목록만 출력합니다. [캐시 사용 리허설 셀](rehearsal-qwen-with-cache-01.py)은 기존 스냅샷을 모델 입력으로 쓰는 별도 실행입니다.

| 셀 또는 노트북 | 실행일 | 연결된 코드 커밋 | 원본 셀 SHA-256 |
|---|---|---|---|
| [c-colab-bootstrap.py](./c-colab-bootstrap.py) | 2026-11-30 | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` · `83734fd92d8d5c4bd9f14215b5a3160993805e30` · `a0710bcf37426a67138cb80ee2c4b6c1a79a1d62` · `cf659f240b232e15700b1721bbb43c1d973c52e9` | `5c7983b05aae7fd19da5f24529b733d9223b7a07d20a5f753ce735ef10cebb02` |
| [check-python-01.py](./check-python-01.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `7eb798ac6ddbfcbdf4546868eac76111110bdc5ff454d07f4a95c4877b05400d` |
| [compare-adapters-01.py](./compare-adapters-01.py) | 2026-11-30/12-01 | 셀 본문에 별도 표기 없음 | `aca4ffe3b423806253c942094495223281e7e0274773e8f1a197ed564d9ce72a` |
| [compare-adapters-02.py](./compare-adapters-02.py) | 2026-11-30/12-01 | `b05b60b70f7ec2c787936ec0fc0a842ff9e3c898` | `855e2dcbb78086aacb0b22d6def05df89ec4546bfca22ccaedca188d63b5defc` |
| [d2-colab-bootstrap.py](./d2-colab-bootstrap.py) | 2026-11-30 | `15852e8c16360a2fea060d615a32b45270f8a8fc` · `171527522610996f5f0acf12334e185156ca8f44` · `c1bcad9459c16214dca80bc1846a7182bbb909f1` | `aefd43d91e6ea936c5cac21a74f56a91280fd1b5297e98f6c542322fd0ed9c12` |
| [d3-colab-bootstrap.py](./d3-colab-bootstrap.py) | 2026-11-30 | `15852e8c16360a2fea060d615a32b45270f8a8fc` · `171527522610996f5f0acf12334e185156ca8f44` · `b90360e74e8fec743b7967455ad716aa747de7b7` | `bf340288f0f42357c6bfe084979ba08418ab6edcba9e3b558fc86d6178616116` |
| [d4-colab-bootstrap.py](./d4-colab-bootstrap.py) | 2026-11-30 | `15852e8c16360a2fea060d615a32b45270f8a8fc` · `171527522610996f5f0acf12334e185156ca8f44` · `891000d3619d5cbb48f7aa8e995e8df351f84764` | `7b3e7bd186ac79a99f2453a9ba19ea5617fc41fa04c110c49bdf427325dc58a3` |
| [d5-colab-bootstrap.py](./d5-colab-bootstrap.py) | 2026-11-30 | `003aba51a49b85c0ecf082cfe34c1f63129bbf25` · `15852e8c16360a2fea060d615a32b45270f8a8fc` · `171527522610996f5f0acf12334e185156ca8f44` | `f0ee0f867bcbccfc618915e42a66cefa88b4ee43d37736e071c67088a95eb006` |
| [f-eval-bootstrap.py](./f-eval-bootstrap.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `b8c865435b3d3ceda941eb7f27697443f549b131caf15bacf27290ca352291e2` |
| [f-formal-bootstrap.py](./f-formal-bootstrap.py) | 2026-11-30 | `059fc992e3b2a48e2eff39a5f8474499a1279483` · `15852e8c16360a2fea060d615a32b45270f8a8fc` · `171527522610996f5f0acf12334e185156ca8f44` | `a118fa315c01d7be05f32cd151c552834829399df9cb26533833b69136bebea9` |
| [initial-bootstrap-launch.py](./initial-bootstrap-launch.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `08bac04eb4ce4dc38700ad7f560917c432c8cbe39e6f64ab12e5c359517e321e` |
| [rehearsal-initial-01.py](./rehearsal-initial-01.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `b88b579e018973e29617736e5327b15f12e5e9afeae5d1b2b488bbaf32154600` |
| [rehearsal-isolated-venv-01.py](./rehearsal-isolated-venv-01.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `ef76b38b456a3ba5b947373ebc5e853a2e3189dade3f9b0eb1680a2c00630130` |
| [rehearsal-qwen-01.py](./rehearsal-qwen-01.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `f8840326ea5717d5563959d4009628c59406f85050018046a2927e1c5ed3ab44` |
| [rehearsal-qwen-isolated-01.py](./rehearsal-qwen-isolated-01.py) | 2026-11-30 | `15852e8c16360a2fea060d615a32b45270f8a8fc` | `98a6fe420f8cd45a704a4b7cb1a9d097041ea18bf89384a75b74c725383570c2` |
| [rehearsal-qwen-with-cache-01.py](./rehearsal-qwen-with-cache-01.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `91cb699328c6cc926931d6942f494aa9db75edc9ac830f5e67a71cee649038d4` |
| [rehearsal-tokenizer-pin-01.py](./rehearsal-tokenizer-pin-01.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `ef7ed9ad633885f2456b5016b994e40f4daa65a05dd36db6f9006bd2957d1750` |
| [train-report-v1-01.py](./train-report-v1-01.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `db7e024ff2fe72985b750fc5aea23f7773a472835dd8427bf16b6572da87929c` |
| [verify-generation-01.py](./verify-generation-01.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `69afa493a0ed61d6c376a31d3351601df6ec272d857c2f7c1f32166d18ffe8d0` |
