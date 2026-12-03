# SHIELD · 선박 도장 검사

선박 외판을 촬영하면 Android 앱이 스크래치나 도막이 떨어진 것으로 보이는 곳을 표시합니다. 검사자는 노트북에서 촬영 자료를 열어 표시된 부위를 살펴보고, 보고서에 적힌 원인과 조치가 현장 상황에 맞는지 검토합니다. UNIST NOVA508 DualBrain 팀이 만든 검사 도구입니다.

모델이나 선박 사진 없이도 아래 예제로 검사 보고서를 열어 볼 수 있습니다. [앱과 서버 설계](docs/ARCHITECTURE.md) · [공개된 실험 결과](docs/RESULTS.md) · [Android 빌드와 학습 방법](docs/QUICKSTART.md)

## 전체 실험 설계

생산라인의 강판은 정해진 위치에서 촬영할 수 있지만, 작업자가 선박 외판을 찍을 때는 거리와 각도가 달라집니다. 공장별 사진을 한곳에 모으기도 어렵습니다. SHIELD는 이 조건에서 세 가지를 따로 묻습니다. 사진 대신 가중치를 공유하면 검출 성능이 얼마나 달라지는지, 학습한 모델을 휴대폰에 옮겨도 같은 부위를 찾는지, 문헌을 붙인 설명이 작업자의 수정을 줄이는지를 비교합니다. [고정 카메라를 사용한 조선소 도장 검사 연구](https://www.mdpi.com/2076-3417/12/5/2412)

[![SHIELD 아키텍처. 세 가상 공장이 검출기 가중치를 주고받고, 합성 문답으로 조정한 설명 모델을 휴대폰에 배포한다. 현장에서는 촬영, 검출, 문헌 검색, 설명 작성, 작업자 판정이 이어진다.](docs/diagrams/experimental-design.png)](docs/diagrams/experimental-design.png)

**그림 1. SHIELD의 학습과 현장 검사.** 팀이 중간발표에서 제시한 S500과 하부 스마트폰을 기준으로 정지 선박의 드라이독 촬영 장면을 그렸다. 검출기는 세 가상 공장에서 학습하고, 설명 모델은 문헌 기반 합성 문답으로 조정한다. 두 모델을 현장 폰에 배포한다. 실물 검증에는 손 촬영과 저장 영상을 썼다. [벡터 확대](docs/diagrams/experimental-design.svg) · [기존 상세 연구 설계도](docs/diagrams/experimental-design-original.svg)

<details>
<summary>실험별 비교 조건과 방법의 근거</summary>

- **RQ1 · 검출기 학습.** 가상 공장 세 곳에서 같은 분할과 채점기를 사용한다. 전체 시험셋에서는 중앙 학습과 연합학습의 mAP50 차이를 구하고, 공장별 시험셋에서는 연합모델이 각 공장의 개별 모델과 얼마나 차이가 나는지 계산한다. 후속 비교에서 연합모델은 시드 세 개를 사용했고 중앙·개별 모델은 각각 한 개를 사용했다. 열지도는 맞게 검출한 사례에서 최댓점이 정답 상자 안에 드는지 채점한다. 두 결함을 학습한 후속 모델의 판정용 시험셋에는 스크래치 정답만 있어, 도막 떨어짐의 검출 성능은 그 시험으로 판정할 수 없다. [FedAvg 원 논문](https://proceedings.mlr.press/v54/mcmahan17a.html) · [검출기 열지도 평가 방법](https://openaccess.thecvf.com/content/CVPR2021/html/Petsiuk_Black-Box_Explanation_of_Object_Detectors_via_Saliency_Maps_CVPR_2021_paper.html) · [학습 코드](fl/)
- **RQ2 · 휴대폰 배포.** 스크래치 모델(E01)은 같은 가중치를 FP32·FP16·INT8로 변환해 같은 검증 사진에서 비교한다. INT8의 mAP50 하락 허용폭은 팀이 정한 2%p다. 후속 두 종류 검출 모델(E02)의 실기기 시험에서는 프레임 처리 시간과 폰·PC의 검출 수 및 상자 겹침(IoU)을 확인한다. [MLPerf Mobile 측정 설계](https://proceedings.mlsys.org/paper_files/paper/2022/hash/a2b2702ea7e682c5ea2c20e8f71efb0c-Abstract.html) · [정밀도 변환 절차](export/colab/README-e01.md)
- **RQ3 · 보고서 품질.** 같은 검사 60건에 고정 서식, 기본 언어모델, 검색을 더한 모델(RAG), 검색과 지도 미세조정을 함께 적용한 모델(RAG+SFT)을 대입하는 설계다. 검색을 쓰는 두 조건은 같은 문헌 근거를 받는다. 작성 방식을 가린 채 수정할 내용의 수와 근거 적합성을 평가한다. 이 정식 평가의 사람 점수는 아직 없다. 언어모델의 추가 학습에서는 LoRA·QLoRA·CAR-LoRA의 합성 검증 결과와 GPU 메모리를 따로 비교했다. 별도의 합성 문항 시험은 인용과 판단 보류 규칙을 확인하는 데 쓴다. [추가 학습 실험](colab/report-sft/README.md) · [RAG 원 논문](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html) · [LoRA 원 논문](https://arxiv.org/abs/2106.09685) · [설명 모델과 평가 코드](rq3_eval/README.md)
- **합성 문답과 평가셋.** DeepSeek가 문헌 후보의 문구와 근거를 대조한 뒤, 채택한 원인·조치 항목으로 생성기가 관찰·인용·유보·거절 문답을 구성했다. 전체 750건 가운데 525건은 학습, 75건은 세 가지 SFT 방식의 검증, 봉인한 150건은 자동 채점에 썼다. 검출용 사진 시험셋은 따로 구성했다. 가상 공장의 판정용 시험은 594장, 참고용 공통 보류셋은 447장이다. [합성 문답 구성 코드](llm/report6_formal_v1.py) · [SFT 데이터와 평가 절차](llm/contracts/report6_v1/README.md)
- **사용자 검토와 철판 시연.** 팀 검수에서는 표시 상자 34개, 원인·조치 11행, 문헌 근거 42행을 살펴본다. 팀 판정은 지식표와 보고서 문구에 반영한다. 네 방식의 보고서 품질 평가에서는 DeepSeek의 가림 채점과 사람 표본 12건의 일치도를 확인할 계획이다. 드론에 휴대폰을 달아 도장 철판을 촬영하고 착륙 뒤 USB로 보고서를 여는 경로는 시연 계획이며, 촬영 시각과 기체 위치 기록을 연결하는 부분은 모의자료로 확인했다.
- **현장 사례의 해석.** 별도 GPU 모델은 시연 영상 일부를 학습에도 사용했다. 이 영상은 검출 위치와 보고서를 살펴보는 사례로 제시한다. 현장 진단 정확도와 작업 시간 절감 효과는 별도 검증이 필요하다. [시스템 구현 범위](docs/STATUS.md)

</details>

## 발표 도식

| 발표 위치 | 도식 | 그림 파일 |
|---|---|---|
| 본문 3장 | 전체 아키텍처 | [SVG](docs/diagrams/inspection-demo/architecture.svg) · [PNG](docs/diagrams/inspection-demo/architecture.png) |
| 본문 13장 | 데이터 흐름도 | [SVG](docs/diagrams/inspection-demo/data-flow.svg) · [PNG](docs/diagrams/inspection-demo/data-flow.png) |
| 부록 18장 | 실행 구조도 | [SVG](docs/diagrams/inspection-demo/runtime.svg) · [PNG](docs/diagrams/inspection-demo/runtime.png) |
| 부록 19장 | 에이전트의 도구 선택·종료 흐름도 | [SVG](docs/diagrams/inspection-demo/tool-routing.svg) · [PNG](docs/diagrams/inspection-demo/tool-routing.png) |
| 부록 20장 | 상태 전이도 | [SVG](docs/diagrams/inspection-demo/state.svg) · [PNG](docs/diagrams/inspection-demo/state.png) |
| 부록 21장 | 유스케이스 | [SVG](docs/diagrams/inspection-demo/use-case.svg) · [PNG](docs/diagrams/inspection-demo/use-case.png) |
| 부록 22장 | 활동 다이어그램 | [SVG](docs/diagrams/inspection-demo/activity.svg) · [PNG](docs/diagrams/inspection-demo/activity.png) |
| 부록 23장 | 클래스 다이어그램 | [SVG](docs/diagrams/inspection-demo/classes.svg) · [PNG](docs/diagrams/inspection-demo/classes.png) |
| 부록 24장 | 시퀀스 다이어그램 | [SVG](docs/diagrams/inspection-demo/sequence.svg) · [PNG](docs/diagrams/inspection-demo/sequence.png) |
| 부록 25장 | 전체 연구 설계도 | [SVG](docs/diagrams/experimental-design.svg) · [PNG](docs/diagrams/experimental-design.png) |

[구현 클래스와 도식의 대응](docs/diagrams/inspection-demo/README.md)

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

## 최종 실험 결과

### 고정 시험셋에서 측정한 검출 성능

가상 공장 시험 사진은 594장이다. 긁힘 사진 362장에 정답 상자 479개가 있고 나머지 232장은 정상이다. 두 종류로 학습했지만 이 시험에서는 박리 AP를 산출할 수 없다.

| 모델 | mAP50 | mAP50–95 | 정밀도 | 재현율 | F1 | 정상 사진당 FP |
|---|---|---|---|---|---|---|
| FedAvg · 시드 3개 평균 | 0.818 | 0.576 | 0.674 | 0.818 | 0.739 | 0.023 |
| Pooled · 시드 0 | 0.841 | 0.512 | 0.744 | 0.827 | 0.783 | 0.013 |

중앙 대비 연합학습의 mAP50 격차는 **2.34%p**였다. 자기 공장에서 연합학습에 참여해 얻은 이득은 **+4.22%p**로 목표 +5%p에 미달했다. [시드별 상자 수와 중간발표 결과](docs/RESULTS.md)

### 실기기와 현장 사진

| 질문 | 입력·조건 | 실측 |
|---|---|---|
| 모델과 실제 표시 속도 | Galaxy S22+ 고정 영상 3×250프레임 / 별도 손 촬영 1,668 유효 프레임 | 고정 영상 모델 p50 27.8ms / 손 촬영 모델 50.7ms, 화면 191.4ms, 12.2 FPS |
| 다른 촬영 조건에서도 찾는가 | 별도 현장 GPU 모델 · 설정을 고른 검증 사진 14장 | 정답 20개 중 TP 4, FP 5, FN 16. P 0.444, R 0.200, F1 0.276 |
| 정상 도장 질감으로 이상을 찾는가 | 정상 24장 학습 + 정상 24장 보정. 현장 검증 정상 9장, 결함 5장 | 정상 9/9 경보, 결함 5/5 경보, 최고점이 정답 안에 든 결함 사진 0/5 |
| USB가 보고서로 이어지는가 | 실물 S22+ 합성 16프레임 × 3회, USB 기연결 | 각 대표 JPEG 2장 일치. 첫 전송 명령~초안 0.267초. 재촬영 판단과 사유를 저장 후 이력에서 확인 |
| 설명에 적절한 근거를 붙이는가 | 폰과 같은 Q4를 Mac CPU로 채점, 봉인 합성 150문항 | 정답 항목 완전일치 150/150, 인용 75/76. 실제 보고서 60건의 사람 가림 평가는 미집계 |

<details>
<summary>25개 평가지표의 목표와 결과 · 핵심 5/8, 전체 13/25 달성</summary>

| 항목 | 사전 목표 | 관측 결과 | 판정 |
|---|---|---|---|
| 1. ★ 중앙 대비 격차 | ≤ 5%p | 2.34%p | 달성 |
| 2. 자기 공장 참여 이득 | ≥ +5%p | +4.22%p | 미달 |
| 3. 연합학습 원본 비전송 | 사진 0장 · 통신량 보고 | 원본 0장 · 추정 4.56GB | 달성 |
| 4. ★ mAP50 | ≥ 0.60 | 0.818 | 달성 |
| 5. 운영점 재현율 | ≥ 0.80 | 0.818 | 달성 |
| 6. 운영점 정밀도 | ≥ 0.70 | 0.674 | 미달 |
| 7. 정상 사진당 오탐 상자 | ≤ 0.10 | 0.023개/장 | 달성 |
| 8. ★ 폰 모델 처리 p50 | ≤ 200ms | S22+ · 27.8ms | 달성 |
| 9. FP16 모델 크기 | FP32의 50% 이하 | 50.11% | 미달 |
| 10. 변환 충실도 | 최대오차 ≤ 0.01 · cos ≥ .999 | 최대 .0019 · 최소 cos .9999996 | 달성 |
| 11. 폰·PC 검출 일치 | 수 ≥ 90% · IoU ≥ .90 | 검출 수 45/50 · 62/95 | 미달 |
| 12. ★ 최대점 위치 적중 | ≥ 0.52 | 0.832 | 달성 |
| 13. 상자 안 반응 에너지 | 상자 면적 비율 초과 | 0.516 > 0.216 | 달성 |
| 14. ★ 원인·조치 선택 | 완전일치 ≥ 90% | 합성 150/150 | 달성 |
| 15. 추가 학습 효과 | ≥ +20%p | +100%p | 달성 |
| 16. 출력 형식 준수 | ≥ 98% | 150/150 | 달성 |
| 17. ★ 금지 주장 | 봉인·실촬영 모두 0건 | 봉인 0/150 · 폰 실촬영 미확정 | 미확정 |
| 18. 인용 정밀도 | 100% | 75/76 · 98.68% | 미달 |
| 19. 문헌 검색 Hit@4 | ≥ 0.95 | 개발 통제 190/190 · 정식 미측정 | 미측정 |
| 20. 근거 없을 때 유보 | 100% | 검색 없음 120/120 · 모델 없음 150/150 | 달성 |
| 21. ★ 보고서 네 필드 | 전부 일치 100% | 독립 폰 원자료 대조 대기 | 미확정 |
| 22. 사람 가림 평가 | 수정 감소 · 근거 개선 · κ ≥ .61 | 60건 × 4방식 · 사람 점수 미집계 | 미측정 |
| 23. ★ USB → 보고서 표시 | 케이블 삽입부터 ≤ 60초 | 전송 명령 → 초안 0.267초는 별도 | 미측정 |
| 24. 연속 리허설 | 전체 구간 5회 연속 성공 | USB 기연결 합성 3회는 별도 | 미측정 |
| 25. 외부 클라우드 전송 | 사진·프롬프트 0건 | 정식 트래픽 계측 대기 | 미측정 |

★는 핵심 목표다. 미확정·미측정은 달성 수에 포함하지 않는다. 문헌 검색 190/190은 개발 통제 질의 결과다.

</details>

### 계산식과 측정 단위

같은 종류의 정답과 검출을 IoU ≥ 0.50으로 일대일 대응한다. 고정 운영점은 점수 0.25, 종류별 NMS IoU 0.70이다. $TP$는 대응 검출, $FP$는 남은 검출, $FN$은 놓친 정답이다.

$$
\mathrm{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|},\qquad P=\frac{TP}{TP+FP},\qquad R=\frac{TP}{TP+FN},\qquad F_1=\frac{2PR}{P+R}
$$

$AP_t$는 IoU 문턱 $t$에서 점수 순위로 그린 정밀도–재현율 곡선을 101개 재현율 지점에서 보간해 평균한 값이다. 정답이 있는 종류 집합 $C$만 평균한다. 이번 594장에서는 긁힘만 해당한다.

$$
\mathrm{mAP}_t=\frac{1}{|C|}\sum_{c\in C} AP_{c,t},\qquad \mathrm{mAP}_{50:95}=\frac{1}{10}\sum_{j=0}^{9}\mathrm{mAP}_{0.50+0.05j}
$$

공장 $k$의 사진 수 $n_k$로 가중치를 평균한다. 중앙 대비 격차는 Pooled mAP50에서 FedAvg mAP50을 뺀 값이다. 참여 이득은 각 공장의 자기 시험에서 FedAvg에서 Local을 뺀 뒤 세 공장에 같은 비중을 줘 평균한다.

$$
w_{t+1}=\sum_k\frac{n_k}{\sum_j n_j}w^{(k)}_{t+1}
$$

정상 사진당 오탐은 정상 사진에서 그린 오탐 **상자** 수를 정상 사진 수로 나눈다. 정상 경보율은 오탐이 하나 이상인 **사진** 수를 분자로 쓴다. Grad-CAM 위치 적중률은 평가한 참양성 중 열지도 최댓점이 대응 정답 상자 안에 든 비율이다. 상자 안 반응 에너지는 상자 안 열지도 값의 합을 전체 값의 합으로 나눈다.

## 코드와 문서

| 찾는 내용 | 바로 가기 |
|---|---|
| 사진을 나누고 검출 모델을 학습하는 방법 | [데이터 준비](data/) · [검출 모델 학습](training/) · [연합학습](fl/) · [Colab 실행 예제](colab/README.md) |
| 휴대폰용 모델 변환과 Android 앱 빌드 | [FP32·FP16·INT8 변환](export/) · [앱 소스](mobile/) · [빌드 순서](docs/QUICKSTART.md#android) |
| 검사 기록을 받고 보고서로 여는 방법 | [서버와 USB 전송 설정](server/README.md) · [보고서 화면](webapp/) |
| 문헌을 찾아 설명을 만들고 품질을 평가하는 방법 | [설명 모델](llm/README.md) · [검사자가 고친 내용과 문헌 근거 평가](rq3_eval/README.md) |
| 구현한 기능과 남은 검증 | [구현 현황](docs/STATUS.md) · [재현 조건](docs/REPRODUCIBILITY.md) |

합성 시연에 필요한 사진과 기록은 실행할 때 만듭니다. 실제 촬영 자료로 학습하거나 폰에서 검출하려면 해당 작업에 맞는 데이터와 모델을 별도로 준비해야 합니다. AI Hub 71447 원본 사진·라벨·분할 목록, 학습 가중치, 이용이 제한된 문헌 원문은 공개 저장소에서 배포하지 않습니다.
