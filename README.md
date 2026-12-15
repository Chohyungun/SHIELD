# SHIELD · 선박 도장 검사

**Ship Hull Inspection on Edge with Vision and Language models & Drones**

SHIELD는 UNIST NOVA508 Dual Brain 팀이 만든 선박 도장 검사 도구입니다. 휴대폰으로 선체 외판을 찍으면 Android 앱이 긁힘이나 박리가 의심되는 곳에 박스를 그립니다. 촬영이 끝나면 휴대폰 안의 언어모델이 검출 기록과 기기 안에서 찾은 보수 규격을 받아 원인과 조치를 적고 규격에 근거가 없으면 비워 둡니다. 검사자는 노트북에서 사진과 박스를 대조하며 이 기록을 확인합니다.

검출기는 공장마다 자기 사진으로 학습한 가중치만 모아 평균하는 연합학습으로 만들었습니다. 실험에서는 공개 도장 사진을 촬영 구역과 촬영 묶음에 따라 나눈 세 가상 공장을 사용했습니다.

<table>
  <tr>
    <td align="center"><img src="docs/media/phone-app.gif" width="230" alt="Galaxy S22+ 앱이 실선박 외판 영상을 재생하며 긁힘 후보에 박스를 그리는 화면"></td>
    <td align="center"><img src="docs/media/report.jpg" width="560" alt="노트북에서 연 검사 보고서. 세로 긁힘 의심 항목의 검출 위치, 작업 지시, 판독 근거가 보인다"></td>
  </tr>
  <tr>
    <td align="center">휴대폰 앱이 실선박 외판 영상에서<br>긁힘 후보를 찾는 화면</td>
    <td align="center">노트북에서 여는 검사 보고서</td>
  </tr>
</table>

시연 영상: [휴대폰 앱 화면 녹화](#휴대폰-앱-화면-녹화) · [검사 보고서 시연](#검사-보고서-시연) · [드론 비행 기록과 결함 검출 위치](#드론-비행-기록과-결함-검출-위치)

최종 보고서: [논문형 보고서(PDF)](docs/paper/Dual_Brain.pdf) · [보충자료(PDF)](docs/paper/Dual_Brain_appendix.pdf) · [LaTeX 원본과 조판 방법](docs/paper/README.md)

<a name="최종-실험-결과"></a>

## 결과 요약

| 평가 | 결과 |
|---|---|
| 연합학습 모델의 검출 성능 | 세 가상 공장의 시험 사진 594장에서 긁힘 AP50 0.818. 사진을 한곳에 모은 중앙 학습(0.841)보다 2.34%p 낮아 사전에 정한 허용 범위 5%p 안 |
| 공장별 자체 시험 | 세 공장 모두 개별 학습보다 높음. 개선 폭은 평균 4.22%p(목표 5%p), 공장별로 A 3.52%p, B 7.35%p, C 1.79%p |
| 검출 정밀도와 재현율 | 정밀도 0.674(목표 0.70), 재현율 0.818 |
| 휴대폰 처리 시간(Galaxy S22+, 중앙값) | 검출기 실행 27.8ms(고정 영상), 50.7ms(직접 촬영). 후보가 없는 장면을 직접 촬영할 때 입력부터 화면 표시까지 191.4ms |
| 실선박 영상 7편 | 프레임의 80%에 후보 표시. 대표 사진 21장의 후보 34개 중 15개를 팀원이 맞는 검출로 판정 |
| 검사 기록의 원인과 조치 | 합성 문답 150건(120건은 근거가 없어 비워 두는 것이 정답)에서 미세조정 모델이 제시된 규격 항목을 모두 정확히 기재. 인용 76건 중 75건 유효 |

AP50은 예측 박스와 정답 박스의 겹침(IoU)이 0.50 이상일 때 맞힌 것으로 세어 구한 평균 정밀도입니다. 고정 영상은 검증 사진 50장으로 만든 250프레임 영상입니다.

[전체 측정값과 평가 방법](docs/RESULTS.md) · [한계](docs/RESULTS.md#한계) · [검출 이후의 판독 절차](docs/RESULTS.md#검출-이후의-판독-절차) · [구현 현황](docs/STATUS.md)

## 보고서 화면

<table>
  <tr>
    <td width="50%"><img src="docs/media/repair-guide.jpg" alt="선박 도막보수 가이드 창. 상도만 손상된 경우와 강재가 드러난 경우의 조치와 규격 원문 쪽수가 나뉘어 있다"></td>
    <td width="50%"><img src="docs/media/gradcam.jpg" alt="모델의 반응 위치 화면. 박스 안의 긁힘 자국에 Grad-CAM 반응이 겹쳐 있다"></td>
  </tr>
  <tr>
    <td>작업 지시의 근거를 누르면 보수 규격의 해당 쪽 발췌가 열립니다.</td>
    <td>박스를 판정할 때 모델이 강하게 반응한 곳을 Grad-CAM으로 보여 줍니다.</td>
  </tr>
  <tr>
    <td><img src="docs/media/original-video.jpg" alt="촬영 원본 화면. 햇빛이 비친 선체와 흰 눈금이 보이는 원본 영상"></td>
    <td><img src="docs/media/review.png" alt="사람 검토 양식. 검토 결과로 재촬영 요청을 고르고 검토 메모를 적는다"></td>
  </tr>
  <tr>
    <td>박스가 나온 장면을 원본 영상에서 다시 봅니다.</td>
    <td>검사자가 검토 결과와 재촬영 사유를 남깁니다.</td>
  </tr>
</table>

## 시연 영상

### 휴대폰 앱 화면 녹화

Galaxy S22+ 앱에서 실선박 외판 영상을 느리게 재생하면 긁힘 후보에 박스가 그려집니다. 영상이 끝나면 저장된 촬영 묶음 화면에서 묶음별 검출 수와 설명 생성, USB 전송 상태를 확인합니다.

https://github.com/user-attachments/assets/f8a0fca2-ab68-4a60-9afb-d6b09abfb76e

### 검사 보고서 시연

노트북에서 실선박 검사 보고서를 열어 작업 지시와 판독 근거를 읽은 뒤 촬영 원본, 보수 규격 발췌, 모델의 반응 위치를 차례로 확인합니다.

https://github.com/user-attachments/assets/46b55cff-c0ee-4953-9684-a87cc7d2a78a

### 드론 비행 기록과 결함 검출 위치

12월 3일 실외 비행 기록에 12월 7일 철판 촬영 보고서 두 건의 촬영 구간을 같은 길이로 겹친 3D 화면입니다. 대표 사진 6장이 비행 중 어느 위치에 해당하는지 보여 줍니다. 재생하면 드론이 사진 지점을 지날 때마다 오른쪽에 그 사진의 검출 박스와 Grad-CAM, 드론 높이, GPS 좌표가 나옵니다. 왼쪽 아래에는 이륙 영상, 드론에 실은 휴대폰으로 찍은 영상, 흔들림 시험 결과가 있습니다.

[브라우저에서 3D 화면 열기](https://chohyungun.github.io/SHIELD/media/flight3d.html)

https://github.com/user-attachments/assets/325e3b15-1cfa-4eb1-bdd3-742671ec81e3

<a name="전체-실험-설계"></a>

## 연구 설계

[![도장 사진 전처리와 증강, FedAvg, 세 가지 LoRA 방식의 비교, 휴대폰 검출과 검사 보고서, 평가지표까지 이어지는 SHIELD 연구 설계도](docs/diagrams/research-design.png)](https://raw.githubusercontent.com/Chohyungun/SHIELD/main/docs/diagrams/research-design.png)

[설계도 확대(SVG)](docs/diagrams/research-design.svg) · [학습 방식 선택과 평가식](docs/ARCHITECTURE.md#학습-방식-선택과-평가식) · [연구 설계와 비교 조건](docs/ARCHITECTURE.md#연구-설계와-비교-조건)

- 시스템 구성: [전체 아키텍처](docs/diagrams/inspection-demo/README.md#전체-아키텍처) · [실행 구조도](docs/diagrams/inspection-demo/README.md#실행-구조도) · [데이터 흐름도](docs/diagrams/inspection-demo/README.md#데이터-흐름도)
- 설명 생성과 검사 상태: [에이전트의 도구 선택·종료 흐름도](docs/diagrams/inspection-demo/README.md#에이전트의-도구-선택종료-흐름도) · [상태 전이도](docs/diagrams/inspection-demo/README.md#상태-전이도)
- 사용자와 코드: [유스케이스 다이어그램](docs/diagrams/inspection-demo/README.md#유스케이스-다이어그램) · [활동 다이어그램](docs/diagrams/inspection-demo/README.md#활동-다이어그램) · [클래스 다이어그램](docs/diagrams/inspection-demo/README.md#클래스-다이어그램) · [시퀀스 다이어그램](docs/diagrams/inspection-demo/README.md#시퀀스-다이어그램)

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

[검사 목록](http://127.0.0.1:8000)에서 구역 이름을 누르면 보고서가 열립니다. 전송 방식 세 가지를 각각 6번씩 시험해 총 18건이 생깁니다. 보고서에서 검출 위치와 재촬영 사유를 볼 수 있습니다. 예제에는 원인·조치 지식표가 없어 원인은 ‘미상’으로 나옵니다. 위 시연의 실선박 보고서 화면 가운데 작업 지시, 보수 규격 발췌, 촬영 원본, 모델의 반응 위치 화면은 이 저장소에 들어 있지 않습니다.

## 코드와 실행 방법

| 작업 | 코드 | 실행 방법 |
|---|---|---|
| AI Hub 사진·라벨 가공, 촬영 묶음별 분할, 현장 영상 프레임 추출 | [data](data/) | [데이터 준비](docs/DATA_PREPARATION.md) |
| 공장별 개별 학습, 중앙 학습, 연합학습(FedAvg) 비교 | [training](training/) · [fl](fl/) | [합성 데이터로 시작하기](docs/REPRODUCIBILITY.md) · [검출기 학습·평가](docs/DETECTOR_RUN.md) |
| 문헌 검색, 설명 모델 학습, 보고서 평가 | [llm](llm/) · [rq3_eval](rq3_eval/) | [문답 생성과 모델 학습](docs/LANGUAGE_MODELS.md) |
| 휴대폰용 모델 변환, Android 앱 빌드 | [export](export/) · [mobile](mobile/) | [FP32·FP16·INT8 변환](docs/QUICKSTART.md#모델-변환) · [앱 빌드](docs/QUICKSTART.md#android) |
| USB로 검사 기록 전송, 보고서 조회 | [server](server/) · [webapp](webapp/) | [서버와 USB 설정](server/README.md) |

실제 데이터로 학습하려면 AI Hub 71447 원본과 해당 실험의 분할 목록이 필요합니다. 실선박 촬영 자료, 학습 가중치, 이용이 제한된 문헌 원문은 별도로 관리합니다. [실험별 재현 조건](docs/REPRODUCIBILITY.md)
