# SHIELD · 선박 도장 검사

선박 외판을 촬영하면 Android 앱이 스크래치나 도막이 떨어진 것으로 보이는 곳을 표시합니다. 검사자는 노트북에서 촬영 자료를 열어 표시된 부위를 살펴보고, 보고서에 적힌 원인과 조치가 현장 상황에 맞는지 검토합니다. UNIST NOVA508 DualBrain 팀이 만든 검사 도구입니다.

모델이나 선박 사진 없이도 아래 예제로 검사 보고서를 열어 볼 수 있습니다. [앱과 서버 설계](docs/ARCHITECTURE.md) · [공개된 실험 결과](docs/RESULTS.md) · [Android 빌드와 학습 방법](docs/QUICKSTART.md)

## 전체 실험 설계

생산라인의 강판은 정해진 위치에서 촬영할 수 있지만, 작업자가 선박 외판을 찍을 때는 거리와 각도가 달라집니다. 공장별 사진을 한곳에 모으기도 어렵습니다. SHIELD는 이 조건에서 세 가지를 따로 묻습니다. 사진 대신 가중치를 공유하면 검출 성능이 얼마나 달라지는지, 학습한 모델을 휴대폰에 옮겨도 같은 부위를 찾는지, 문헌을 붙인 설명이 작업자의 수정을 줄이는지를 비교합니다. [고정 카메라를 사용한 조선소 도장 검사 연구](https://www.mdpi.com/2076-3417/12/5/2412)

[![그림 1. 촬영 묶음 분할, 개별·통합·연합학습의 공통 검출 평가, 휴대폰 정밀도 비교, 문헌 검색과 미세조정을 포함한 네 보고서 조건](docs/diagrams/experimental-design.png)](docs/diagrams/experimental-design.png)

그림 1. (a) 촬영 묶음 단위로 학습·검증·시험 자료를 나눈다. (b) 공장별 개별학습, 사진을 모은 통합학습, 가중치만 합친 연합학습을 같은 시험 분할에서 비교한다. (c) 정밀도 세 가지를 검증셋에서 비교하고, 배포 모델은 실물 폰과 PC에서 따로 점검한다. (d) 같은 검사 기록으로 네 방식의 보고서를 작성해 수정 건수와 근거 적합성을 평가하는 설계다. 도장면·검출 상자·열지도는 모두 설명을 위한 그림이다. [PNG 크게 보기](docs/diagrams/experimental-design.png) · [모델 내부 구조와 세부 지표](docs/diagrams/experimental-design.svg)

<details>
<summary>실험별 비교 조건과 방법의 근거</summary>

- **RQ1 · 검출기 학습.** 가상 공장 세 곳에서 같은 분할과 채점기를 사용한다. 전체 시험셋에서는 중앙 학습과 연합학습의 mAP50 차이를 구하고, 공장별 시험셋에서는 연합모델이 각 공장의 개별 모델과 얼마나 차이가 나는지 계산한다. 후속 비교에서 연합모델은 시드 세 개를 사용했고 중앙·개별 모델은 각각 한 개를 사용했다. 열지도는 맞게 검출한 사례에서 최댓점이 정답 상자 안에 드는지 채점한다. 두 결함을 학습한 후속 모델의 판정용 시험셋에는 스크래치 정답만 있어, 도막 떨어짐의 검출 성능은 그 시험으로 판정할 수 없다. [FedAvg 원 논문](https://proceedings.mlr.press/v54/mcmahan17a.html) · [검출기 열지도 평가 방법](https://openaccess.thecvf.com/content/CVPR2021/html/Petsiuk_Black-Box_Explanation_of_Object_Detectors_via_Saliency_Maps_CVPR_2021_paper.html) · [학습 코드](fl/)
- **RQ2 · 휴대폰 배포.** 스크래치 모델(E01)은 같은 가중치를 FP32·FP16·INT8로 변환해 같은 검증 사진에서 비교한다. INT8의 mAP50 하락 허용폭은 팀이 정한 2%p다. 후속 두 종류 검출 모델(E02)의 실기기 시험에서는 프레임 처리 시간과 폰·PC의 검출 수 및 상자 겹침(IoU)을 확인한다. [MLPerf Mobile 측정 설계](https://proceedings.mlsys.org/paper_files/paper/2022/hash/a2b2702ea7e682c5ea2c20e8f71efb0c-Abstract.html) · [정밀도 변환 절차](export/colab/README-e01.md)
- **RQ3 · 보고서 품질.** 같은 검사 60건에 고정 서식, 기본 언어모델, 검색을 더한 모델(RAG), 검색과 지도 미세조정을 함께 적용한 모델(RAG+SFT)을 대입하는 설계다. 검색을 쓰는 두 조건은 같은 문헌 근거를 받는다. 작성 방식을 가린 채 수정할 내용의 수와 근거 적합성을 평가한다. 이 정식 평가의 사람 점수는 아직 없다. 언어모델의 추가 학습에서는 LoRA·QLoRA·CAR-LoRA의 합성 검증 결과와 GPU 메모리를 따로 비교했다. 별도의 합성 문항 시험은 인용과 판단 보류 규칙을 확인하는 데 쓴다. [추가 학습 실험](colab/report-sft/README.md) · [RAG 원 논문](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html) · [LoRA 원 논문](https://arxiv.org/abs/2106.09685) · [설명 모델과 평가 코드](rq3_eval/README.md)
- **현장 사례의 해석.** 별도 GPU 모델은 시연 영상 일부를 학습에도 사용했다. 이 영상은 검출 위치와 보고서를 살펴보는 사례로 제시한다. 현장 진단 정확도와 작업 시간 절감 효과는 별도 검증이 필요하다. [시스템 구현 범위](docs/STATUS.md)

</details>

## 내 컴퓨터에서 보고서 열기

Python 3.11과 `uv`를 준비합니다. 첫 번째 터미널에서 저장소를 내려받고 검사 서버를 띄웁니다.

```bash
git clone https://github.com/Chohyungun/SHIELD.git
cd SHIELD
NOVA508_INGEST_TOKEN=local-synthetic-demo-only uv run --locked --extra server python -m uvicorn server.app:create_app --factory --host 127.0.0.1 --port 8000
```

`Uvicorn running`이 보이면 두 번째 터미널을 같은 `SHIELD` 폴더에서 열고 아래 명령을 실행합니다. 예제 토큰은 이 로컬 시연에만 사용합니다.

```bash
NOVA508_INGEST_TOKEN=local-synthetic-demo-only uv run --locked --extra server python -m server.tools.replay --base-url http://127.0.0.1:8000 --n 6 --out .scratch/demo.json
```

1. 브라우저에서 [검사 목록](http://127.0.0.1:8000)을 엽니다. 처음 실행하면 합성 촬영 6건을 전송 방식 세 가지로 보낸 기록이 총 18건 보입니다.
2. 목록에서 구역 이름을 누릅니다. 보고서 맨 위에 검출한 부위 수나 재촬영이 필요한 이유가 나옵니다.
3. ‘촬영 자료’와 ‘확인할 사항’을 대조합니다. 예제의 기본 지식표는 비어 있어 원인은 ‘미상’으로 표시됩니다.

## 공개한 실험 결과

한 데이터셋을 가상 공장 세 곳에 나눠 배정한 뒤, 스크래치 검출 모델을 세 가지 방법으로 학습했습니다. 아래 수치는 중간발표 때 검증 사진 210장으로 한 번 실행한 결과입니다. 각 공장에서 계산한 지표를 단순 평균했습니다.

| 검출 지표 | 공장별로 따로 학습 (Local) | 가중치만 모아 학습 (FedAvg) | 사진을 한데 모아 학습 (Pooled) |
|---|---:|---:|---:|
| mAP50 | 0.280 | 0.374 | 0.486 |
| mAP50–95 | 0.105 | 0.152 | 0.211 |
| 재현율 | 0.313 | 0.414 | 0.571 |

학습 사진이 90장인 공장 3에서 가장 큰 차이가 났습니다. 이 공장의 mAP50은 개별학습 0.009에서 연합학습 0.180으로 올랐습니다. 도막 떨어짐까지 다루는 후속 모델의 학습·채점 코드도 공개했습니다. 위 표는 스크래치만 평가한 수치입니다. [공장별 결과](docs/RESULTS.md) · [실험 조건](docs/REPRODUCIBILITY.md)

휴대폰용 모델은 정밀도(FP32·FP16·INT8)를 바꿔 검출 성능과 처리 시간을 비교합니다. 보고서 초안은 고정 서식부터 문헌 검색과 추가 학습을 적용한 모델까지 네 조건에서 검사자가 얼마나 고쳐야 하는지 평가합니다. [평가 설계](docs/RESULTS.md)

## 코드와 문서

| 찾는 내용 | 바로 가기 |
|---|---|
| 사진을 나누고 검출 모델을 학습하는 방법 | [데이터 준비](data/) · [검출 모델 학습](training/) · [연합학습](fl/) · [Colab 실행 예제](colab/README.md) |
| 휴대폰용 모델 변환과 Android 앱 빌드 | [FP32·FP16·INT8 변환](export/) · [앱 소스](mobile/) · [빌드 순서](docs/QUICKSTART.md#android) |
| 검사 기록을 받고 보고서로 여는 방법 | [서버와 USB 전송 설정](server/README.md) · [보고서 화면](webapp/) |
| 문헌을 찾아 설명을 만들고 품질을 평가하는 방법 | [설명 모델](llm/README.md) · [검사자가 고친 내용과 문헌 근거 평가](rq3_eval/README.md) |
| 구현한 기능과 남은 검증 | [구현 현황](docs/STATUS.md) · [재현 조건](docs/REPRODUCIBILITY.md) |

합성 시연에 필요한 사진과 기록은 실행할 때 만듭니다. 실제 촬영 자료로 학습하거나 폰에서 검출하려면 해당 작업에 맞는 데이터와 모델을 별도로 준비해야 합니다. AI Hub 71447 원본 사진·라벨·분할 목록, 학습 가중치, 이용이 제한된 문헌 원문은 공개 저장소에서 배포하지 않습니다.
