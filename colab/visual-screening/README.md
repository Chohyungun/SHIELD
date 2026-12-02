# 시각 선별 파일럿

범위를 복구하고 진단 환경을 준비한 뒤 선별 파일럿을 실행했습니다. 이어 진단을 재개하고 진단 전용 실행을 시도했습니다. 초기 준비와 집계에서 오류가 난 뒤에는 수정본을 사용했습니다.

[`selection-pilot-01.py`](selection-pilot-01.py)는 [노트북 생성기](../../vlm/notebook_build.py)의 `pilot_prep_cell`에서 만든 `V_pilot`을 같은 런타임에서 읽습니다. 출력 순서는 원장 예약 수, 준비 완료 여부, 원장 중복 확인 완료 여부, 파일럿 실행 여부입니다. 이 셀은 상태만 출력합니다.

[`diagnostic-preflight-02.py`](diagnostic-preflight-02.py)는 같은 런타임에서 중단된 파일럿 준비를 이어갑니다. [노트북 생성기](../../vlm/notebook_build.py)의 `c4_notebook`이 만든 첫 코드 셀에서 `PARAMS`를 설정합니다. 앞서 실행한 파일럿 준비 셀은 `PILOT_PARAMS`와 `V_pilot`을 만듭니다. 준비 중 범위 확인까지 성공했고 아직 파일럿을 실행하지 않은 경우, 이 셀이 `PARAMS["colab_vlm_dir"]`에서 보관한 복구 셀을 읽고 SHA-256을 확인합니다. 복구 코드는 앞선 범위 확인 결과를 대조하고 중복 검사와 입력 목록 준비를 마저 진행합니다.

[파일럿 실행 셀](selection-pilot-02.py)은 준비 목록이 완성된 런타임에서 선별과 진단을 시작합니다. [중단 뒤 통계 확인](resume-selection-01.py)은 원장에 남은 출력 잘림 통계를 읽습니다. 이어 실행 셀과 진단 전용 셀은 앞선 실행이 멈췄을 때만 이어갑니다. 각 보관 셀의 해시 오류에는 불러오려던 셀 이름이 표시됩니다. `PARAMS["colab_vlm_dir"]`에서 그 Python 사본과 셀에 고정된 SHA-256을 대조하세요.

보관 셀의 파일명과 지문은 실행 기록과 대조할 수 있도록 유지합니다. 오류에 표시되는 A는 첫 유료 검증의 준비 셀, A2는 엔진 SHA-256 검사 뒤 중단된 준비를 이어가는 셀입니다. B는 첫 유료 검증, D3는 출력 잘림 통계 읽기, B2는 같은 런타임에서 남은 선별을 이어가는 셀, B3는 선별을 마감하고 진단만 실행하는 셀입니다. 생성 코드는 각각 [노트북 생성기](../../vlm/notebook_build.py)의 `pilot_prep_cell`, `pilot_resume_cell`, `pilot_paid_cell`, `pilot_truncation_cell`, `pilot_continue_cell`, `pilot_diag_only_cell`에 있습니다.

[원장 복원 구현](../../vlm/pilot.py)의 `recover_ledger()`에서 준비 셀과 결과가 다르다고 나오면, 재구성된 입력 목록과 이전 원장 스냅샷의 SHA-256 앞자리를 `B4_EXPECTED`와 대조합니다. `V B4 recover: OK`는 이 대조가 끝났다는 표시입니다. 새 CPU 런타임에서 복원하는 절차와 유료 진단을 시작할 조건은 노트북 생성기의 `b4_notebook`에 있습니다.

| 셀 또는 노트북 | 실행일 | 연결된 코드 커밋 | 원본 셀 SHA-256 |
|---|---|---|---|
| [diagnostic-preflight-02.py](./diagnostic-preflight-02.py) | 2026-11-09 | 셀 본문에 별도 표기 없음 | `dff115169310fd1eb8a1d8723411a42e84c8a1ae7604528b464e9fcd55e3deeb` |
| [restore-with-overlap-guard-01.py](./restore-with-overlap-guard-01.py) | 2026-11-09 | 셀 본문에 별도 표기 없음 | `d3405947be8e00383d632786e92e00970168c5478a39830468ef87ffe3d03cf0` |
| [resume-selection-01.py](./resume-selection-01.py) | 2026-11-09 | 셀 본문에 별도 표기 없음 | `e5f63b34ae923f905826727c319ceaa6f4b49aed12850b98e1f6cef4ce5a8a81` |
| [resume-selection-02.py](./resume-selection-02.py) | 2026-11-09 | 셀 본문에 별도 표기 없음 | `e3b4faadd34bd4ef6efa83e676253ee2142f6cccdaa90ad98b06259e8312efee` |
| [selection-pilot-01.py](./selection-pilot-01.py) | 2026-11-09 | 셀 본문에 별도 표기 없음 | `34e8418b356305d33c8cf1a81502e4662362a48acf1b4676613cb03f562269e1` |
| [selection-pilot-02.py](./selection-pilot-02.py) | 2026-11-09 | 셀 본문에 별도 표기 없음 | `d7d3085243ee42ed89a159a6f12473c3ba29c50533f0c0eb568cc4d2e24936d3` |
| [start-diagnostic-only-01.py](./start-diagnostic-only-01.py) | 2026-11-09 | 셀 본문에 별도 표기 없음 | `fcd654ff92e4ffe92794592fc4791ccddb0ab7b72bf800db631261081109ea24` |
