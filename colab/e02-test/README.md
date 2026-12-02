# E02 시험셋 1회 채점 준비

준비 셀 다음에 승인 초안을 검증하는 셀까지 실행했습니다. 시험셋 채점 실행이 확인된 경우에만 채점 셀을 추가합니다.

첫 셀은 별도로 확보한 승인된 ZIP에서 표에 적힌 소스 커밋의 tar를 읽고, ZIP과 tar의 SHA-256을 각각 대조합니다. 이 ZIP과 그 안의 고정 소스는 공개 클론에 포함되지 않습니다.

| 셀 또는 노트북 | 실행일 | 연결된 코드 커밋 | 원본 셀 SHA-256 |
|---|---|---|---|
| [sealed-test-preflight-01.py](./sealed-test-preflight-01.py) | 2026-11-30 | `96c0d1835086495c0d4c73e1007ee3f08b83e24e` | `ff829671ef1d80bd82ed1f0e3a412fa1fcbebe7f2df5e4f093566155b3381874` |
| [sealed-test-preflight-02.py](./sealed-test-preflight-02.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `4a27cd363d8d1a68e6f683eb3cdad004048f824890f40a3332f2af0c0abe697b` |
