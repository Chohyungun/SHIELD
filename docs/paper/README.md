# SHIELD 논문형 보고서

[프로젝트 소개로 돌아가기](../../README.md)

UNIST NOVA508 수업의 최종 보고서입니다. acmart `sigconf, nonacm` 양식으로 조판했으며 본문 8쪽과 참고문헌 1쪽입니다.

| 파일 | 내용 |
|---|---|
| [Dual_Brain.pdf](Dual_Brain.pdf) | 보고서 본문 |
| [Dual_Brain_appendix.pdf](Dual_Brain_appendix.pdf) | 보충자료(표 7개, 그림 1개) |
| [src/](src/) | LaTeX 원본(`main.tex`, `appendix.tex`, `sections/`, `figures/`, `references.bib`) |

## 다시 조판하기

`src/`에서 XeLaTeX 계열 엔진으로 조판합니다. 본문과 보충자료는 따로 컴파일합니다.

```bash
cd docs/paper/src
tectonic main.tex
tectonic appendix.tex
```

Overleaf에서는 `src/` 폴더를 올린 뒤 컴파일러를 XeLaTeX로 선택합니다. 한글 글꼴은 환경에 따라 달라지므로 쪽 나눔이 PDF와 다를 수 있습니다.

## 그림 속 사진

그림 2의 사진은 AI Hub 「선박 도장 품질 측정 데이터」(데이터셋 71447)의 학습 사진이고, 그림 7과 그림 8의 사진은 팀이 촬영한 실선박 외판 사진입니다. 데이터셋 원본과 라벨, 촬영 원본은 이 저장소에 포함하지 않습니다.
