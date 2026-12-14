# SHIELD · 선박 도장 검사

**Ship Hull Inspection on Edge with vision-Language model & Drones**

<a name="전체-실험-설계"></a>

## 상세 연구 설계도

[![도장 사진 전처리와 증강, FedAvg, 세 가지 LoRA 방식의 비교, 휴대폰 검출과 검사 보고서, 평가지표까지 이어지는 SHIELD 연구 설계도](docs/diagrams/research-design.png)](https://raw.githubusercontent.com/Chohyungun/SHIELD/main/docs/diagrams/research-design.png)

[설계도 확대(SVG)](docs/diagrams/research-design.svg) · [학습 방식 선택과 평가식](docs/ARCHITECTURE.md#학습-방식-선택과-평가식) · [연구 설계와 비교 조건](docs/ARCHITECTURE.md#연구-설계와-비교-조건)

SHIELD는 UNIST NOVA508 DualBrain 팀이 만든 선박 도장 검사 도구입니다. 휴대폰으로 외판을 찍으면 Android 앱이 긁힘이나 도막 벗겨짐이 의심되는 곳에 상자를 그립니다. 검사자는 노트북에서 원본 사진과 상자를 대조하고, 보고서에 적힌 원인과 조치가 현장 상황에 맞는지 확인합니다.

최종 보고서 — [논문형 보고서(PDF)](docs/paper/Dual_Brain.pdf) · [보충자료(PDF)](docs/paper/Dual_Brain_appendix.pdf) · [LaTeX 원본과 조판 방법](docs/paper/README.md)

## 시스템 설계도

- 시스템 구성 — [전체 아키텍처](docs/diagrams/inspection-demo/README.md#전체-아키텍처) · [실행 구조도](docs/diagrams/inspection-demo/README.md#실행-구조도) · [데이터 흐름도](docs/diagrams/inspection-demo/README.md#데이터-흐름도)
- 설명 생성과 검사 상태 — [에이전트의 도구 선택·종료 흐름도](docs/diagrams/inspection-demo/README.md#에이전트의-도구-선택종료-흐름도) · [상태 전이도](docs/diagrams/inspection-demo/README.md#상태-전이도)
- 사용자와 코드 — [유스케이스 다이어그램](docs/diagrams/inspection-demo/README.md#유스케이스-다이어그램) · [활동 다이어그램](docs/diagrams/inspection-demo/README.md#활동-다이어그램) · [클래스 다이어그램](docs/diagrams/inspection-demo/README.md#클래스-다이어그램) · [시퀀스 다이어그램](docs/diagrams/inspection-demo/README.md#시퀀스-다이어그램)

## 내 컴퓨터에서 보고서 열기

Python 3.11과 `uv`가 필요합니다. 아래 예제는 합성 사진을 사용하므로 휴대폰이나 모델 가중치 없이 실행할 수 있습니다.

```bash
git clone https://github.com/Chohyungun/SHIELD.git
cd SHIELD
NOVA508_INGEST_TOKEN=local-synthetic-demo-only uv run --locked --extra server python -m uvicorn server.app:create_app --factory --host 127.0.0.1 --port 8000
```

서버가 뜨면 두 번째 터미널에서 같은 `SHIELD` 폴더로 이동해 검사 기록을 보냅니다.

```bash
NOVA508_INGEST_TOKEN=local-synthetic-demo-only uv run --locked --extra server python -m server.tools.replay --base-url http://127.0.0.1:8000 --n 6 --out .scratch/demo.json
```

[검사 목록](http://127.0.0.1:8000)에서 구역 이름을 누르면 보고서가 열립니다. 전송 방식 세 가지를 각각 6번씩 시험해 총 18건이 생깁니다. 보고서에서 검출 위치와 재촬영 사유를 볼 수 있습니다. 예제에는 원인·조치 지식표가 없어 원인은 ‘미상’으로 나옵니다.

## 코드와 실행 방법

| 작업 | 코드 | 실행 방법 |
|---|---|---|
| AI Hub 사진·라벨 가공, 촬영 묶음별 분할, 현장 영상 프레임 추출 | [data](data/) | [데이터 준비](docs/DATA_PREPARATION.md) |
| 공장별 개별 학습, 중앙 학습, 연합학습(FedAvg) 비교 | [training](training/) · [fl](fl/) | [합성 데이터로 시작하기](docs/REPRODUCIBILITY.md) · [검출기 학습·평가](docs/DETECTOR_RUN.md) |
| 문헌 검색, 설명 모델 학습, 보고서 평가 | [llm](llm/) · [rq3_eval](rq3_eval/) | [문답 생성과 모델 학습](docs/LANGUAGE_MODELS.md) |
| 휴대폰용 모델 변환, Android 앱 빌드 | [export](export/) · [mobile](mobile/) | [FP32·FP16·INT8 변환](docs/QUICKSTART.md#모델-변환) · [앱 빌드](docs/QUICKSTART.md#android) |
| USB로 검사 기록 전송, 보고서 조회 | [server](server/) · [webapp](webapp/) | [서버와 USB 설정](server/README.md) |

실제 데이터로 학습하려면 AI Hub 71447 원본과 해당 실험의 분할 목록이 필요합니다. 실선박 촬영 자료, 학습 가중치, 이용이 제한된 문헌 원문은 별도로 관리합니다. [실험별 재현 조건](docs/REPRODUCIBILITY.md)

<a name="최종-실험-결과"></a>

## 검증 결과

가상 공장 세 곳의 시험 사진 594장에서 연합학습 모델의 mAP50은 0.818, 중앙 학습 모델은 0.841이었습니다. 이 시험셋에는 긁힘 정답만 있어 도막 벗겨짐의 성능은 따로 측정할 수 없었습니다.

실선박 검증 사진 14장에서 별도 GPU 모델은 AI가 1차로 표시한 상자 20개 중 4개를 찾고 16개를 놓쳤습니다. 표시와 일치하지 않는 검출도 5개 있었습니다. 이 사진들은 검출 설정을 고를 때도 사용했고, 1차 표시에는 사람 검수가 남아 있습니다.

어두운 외판에 그어진 가는 줄은 놓치고, 다른 장면에서는 밧줄이나 난간 그림자에 상자를 그리기도 했습니다. 보고서를 볼 때는 영상을 앞뒤로 돌려 자국이 외판의 같은 위치에 남는지 살펴봅니다. [현장 사진별 판독 사례](docs/RESULTS.md#실선박-사진에서-작업자가-다시-볼-곳) · [전체 측정값과 평가 기준](docs/RESULTS.md) · [구현 현황](docs/STATUS.md)
