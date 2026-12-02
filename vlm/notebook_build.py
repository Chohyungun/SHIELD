"""Build a support ZIP and a read-only notebook to diagnose the saved collection.
The publish option creates new files on the Drive desktop mount.

Real Drive IDs and paths come only from the untracked ``configs/local/vlm.yaml`` (and the
archived restore's ``params.json`` it points to). Built artifacts go to an output directory
outside the repository; nothing built here is committed.

Saved output names use C4 for the read-only restore check and 072b for the
archived restore. The scope-only retry needs the prior local restore report.

    python -m vlm.notebook_build --out <dir> [--folder <name>] [--publish]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import pprint
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SUPPORT_FILES = ("vlm/__init__.py", "vlm/session.py", "vlm/errors.py", "vlm/ledger.py", "vlm/scope.py",
                 "vlm/diag.py", "vlm/diag_table.py", "vlm/c4.py", "vlm/drive_copy.py", "vlm/pilot.py", "configs/vlm/diag_prompt_v1.txt")
ANNOTATIONS = {"relative": "nova508_work/selections/e01-reference-selection/e01_v1_1/annotations.jsonl",
               "sha256": "4b603639678ecf076301a357d52b003a8b7d709485535c6db425bb79d263c355"}
PINNED_CONSTANTS = {  # hashes and sizes, not identifiers
    "a_checkpoint_sha256": "5ef66f729d51adcbf115fe265b3cc0a8df3924853b191b1c1b2e1de1ed5190fd",
    "a_checkpoint_bytes": 126262,
    "engine_zip_bytes": 4830327689,
}
LEGACY_KEYS = ("cold_id", "cold_sha256", "restorer_sha256", "selection_id", "selection_sha256", "holdout_id",
               "holdout_sha256", "engine_zip_id", "support_sha256", "population_sha256")
FIXED_TIME = (2026, 11, 8, 0, 0, 0)


def sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def support_zip(root: Path = ROOT) -> bytes:
    manifest = {name: sha((root / name).read_bytes()) for name in SUPPORT_FILES}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(SUPPORT_FILES) + ["MANIFEST.json"]:
            info = zipfile.ZipInfo(name, FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            body = (json.dumps(manifest, sort_keys=True, indent=1).encode() if name == "MANIFEST.json"
                    else (root / name).read_bytes())
            z.writestr(info, body)
    return buffer.getvalue()


def _cell(source: str, kind: str = "code") -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": source.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def c4_notebook(params: dict, support_name: str, support_sha: str, folder: str) -> dict:
    # The cell needs Python literals so booleans and None parse as Python.
    p = pprint.pformat(dict(sorted(params.items())), width=100, sort_dicts=True)
    ast.literal_eval(p)
    cells = [
        _cell(f"""# 저장된 수집 원장 복원 검사

**CPU 런타임 → 모두 실행 → Drive 연결 허용.** 키 입력 없음, 유료 호출 0, Drive 쓰기 0.

- 이 복원 검사를 실행했던 런타임은 쓰지 마세요. **런타임 연결 해제 및 삭제 → 새 CPU 런타임**에서 실행합니다.

- 기록은 Colab 로컬 `/content/V_c4_events.jsonl` · `/content/V_c4_report.json` 에만 남습니다(화면 연결이 끊겨도 보존).
- 연결이 끊기면 **셀 4(다시 보기)만** 실행하세요. 셀 3 을 다시 실행하지 마세요.
- 지원 코드: `{folder}/{support_name}` (sha256 `{support_sha}`)
""", "markdown"),
        _cell(f"""# 1. 고정값 — 수정하지 마세요.
import os
if globals().get('_v_c4_attempted') or os.path.exists('/content/V_c4_report.json'):
    raise RuntimeError('이미 실행한 런타임입니다. 셀 4 로 결과만 다시 보세요.')
_v_c4_attempted = True
PARAMS = {p}
SUPPORT = {{'path': PARAMS['colab_vlm_dir'] + '/{support_name}', 'sha256': '{support_sha}'}}
"""),
        _cell("""# 2. Drive 연결 · 지원 코드 해시 확인
import hashlib, io, json, sys, uuid, zipfile
from pathlib import Path
if not os.environ.get('COLAB_RELEASE_TAG') or Path('/dev/nvidia0').exists():
    raise RuntimeError('Colab CPU 런타임에서 실행하세요.')
from google.colab import drive, auth
drive.mount('/content/drive')
auth.authenticate_user()
import google.auth
from google.auth.transport.requests import AuthorizedSession
_credentials, _ = google.auth.default()
_body = Path(SUPPORT['path']).read_bytes()
if hashlib.sha256(_body).hexdigest() != SUPPORT['sha256']:
    raise RuntimeError('지원 코드 ZIP 해시 불일치 — 중지')
_root = Path('/content') / ('V_' + uuid.uuid4().hex)
_root.mkdir()
with zipfile.ZipFile(io.BytesIO(_body)) as _z:
    _manifest = json.loads(_z.read('MANIFEST.json'))
    if set(_z.namelist()) != set(_manifest) | {'MANIFEST.json'}:
        raise RuntimeError('지원 코드 구성 불일치')
    for _name, _digest in _manifest.items():
        _data = _z.read(_name)
        if hashlib.sha256(_data).hexdigest() != _digest:
            raise RuntimeError('지원 코드 내부 해시 불일치')
        (_root / _name).parent.mkdir(parents=True, exist_ok=True)
        with (_root / _name).open('xb') as _f: _f.write(_data)
sys.path.insert(0, str(_root))
from vlm import c4 as V_c4
print('support ok', SUPPORT['sha256'][:16])
"""),
        _cell("""# 3. 읽기 전용 진단 실행 (수십 분 걸릴 수 있음, 1분마다 watchdog 줄 출력)
with AuthorizedSession(_credentials) as _session:
    V_report = V_c4.run_c4(_session, PARAMS)
print(V_c4.compact(V_report))
"""),
        _cell("""# 4. 다시 보기 — 연결이 끊겼을 때 이 셀만 실행
import json, hashlib
from pathlib import Path
_p = Path('/content/V_c4_report.json')
if _p.exists():
    _b = _p.read_bytes(); _r = json.loads(_b); _r['report_sha256'] = hashlib.sha256(_b).hexdigest()
    from vlm import c4 as V_c4
    print(V_c4.compact(_r))
else:
    print('보고서 없음 — 진행 중이거나 중단됨. 마지막 기록:')
_e = Path('/content/V_c4_events.jsonl')
print(''.join(_e.read_text().splitlines(keepends=True)[-15:]) if _e.exists() else '기록 없음')
"""),
    ]
    return {"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"name": "python3",
            "display_name": "Python 3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}


def scratch_cell_r3(support_name: str, support_sha: str) -> str:
    """Retry the restore in the same Colab runtime using its PARAMS and _credentials.
    Loads the new support ZIP, drops the old ``vlm`` modules, and calls ``rerun_loaded``."""
    return f"""# 복원 재실행 — 보관 원장 복원 검사를 시작했던 런타임에서만 실행합니다. 키 0 · 결제 0 · Drive 쓰기 0.
# 복원 + 재집계 + 범위 시운전을 identity 인코딩으로 다시 돈다(약 25~30분). 결과: /content/V_c4r3_report.json
import hashlib, io, json, sys, uuid, zipfile
from pathlib import Path
assert 'PARAMS' in globals() and '_credentials' in globals(), '복원 설정과 인증이 없습니다. 새 복원 검사 노트북에서 Drive 연결부터 시작하세요.'
assert not Path('/content/V_c4r3_report.json').exists(), '복원 보고서가 이미 있습니다. 아래 다시 보기 줄로 결과를 확인하세요.'
_S = {{'path': PARAMS['colab_vlm_dir'] + '/{support_name}', 'sha256': '{support_sha}'}}
_b = Path(_S['path']).read_bytes()
assert hashlib.sha256(_b).hexdigest() == _S['sha256'], '지원 코드 해시 불일치 — 중지'
_r = Path('/content') / ('V3_' + uuid.uuid4().hex)
_r.mkdir()
with zipfile.ZipFile(io.BytesIO(_b)) as _z:
    _m = json.loads(_z.read('MANIFEST.json'))
    assert set(_z.namelist()) == set(_m) | {{'MANIFEST.json'}}, '구성 불일치'
    for _n, _d in _m.items():
        _x = _z.read(_n)
        assert hashlib.sha256(_x).hexdigest() == _d, '내부 해시 불일치'
        (_r / _n).parent.mkdir(parents=True, exist_ok=True)
        (_r / _n).write_bytes(_x)
for _k in [k for k in sys.modules if k == 'vlm' or k.startswith('vlm.')]:
    del sys.modules[_k]
sys.path.insert(0, str(_r))
from vlm import c4 as V_c4
assert V_c4.__file__.startswith(str(_r)), '새 지원 코드가 로드되지 않음'
from google.auth.transport.requests import AuthorizedSession
with AuthorizedSession(_credentials) as _session:
    V_report3 = V_c4.rerun_loaded(_session, PARAMS)
print(V_c4.compact(V_report3))
# 다시 보기(연결이 끊겼을 때 새 셀에): print(open('/content/V_c4r3_events.jsonl').read()[-4000:])
"""


def scratch_cell_r4(support_name: str, support_sha: str) -> str:
    """Preview scope in the restore runtime using its local report, without replaying the ledger."""
    cell = scratch_cell_r3(support_name, support_sha)
    cell = cell.replace("# 복원 재실행 — 보관 원장 복원 검사를 시작했던 런타임에서만 실행합니다.",
                        "# 복원을 재실행한 런타임에서 입력 범위 시운전만 실행합니다.")
    cell = cell.replace("# 복원 + 재집계 + 범위 시운전을 identity 인코딩으로 다시 돈다(약 25~30분). 결과: /content/V_c4r3_report.json",
                        "# 보호 데이터와 내용이 같은 우선 범위 행은 제외 · 기록(가드 완화 없음). 약 1~3분. 결과: /content/V_c4r4_report.json")
    cell = cell.replace("assert not Path('/content/V_c4r3_report.json').exists(), '복원 보고서가 이미 있습니다. 아래 다시 보기 줄로 결과를 확인하세요.'",
                        "assert Path('/content/V_c4r3_report.json').exists(), '복원 재실행 보고서가 없습니다. 복원을 재실행한 런타임을 사용하세요.'\n"
                        "assert not Path('/content/V_c4r4_report.json').exists(), '범위 검사 보고서가 이미 있습니다. 아래 다시 보기 줄로 결과를 확인하세요.'")
    cell = cell.replace("('V3_' + uuid.uuid4().hex)", "('V4_' + uuid.uuid4().hex)")
    cell = cell.replace("V_report3 = V_c4.rerun_loaded(_session, PARAMS)\nprint(V_c4.compact(V_report3))",
                        "V_report4 = V_c4.run_scope_only(_session, PARAMS)\nprint(V_c4.compact(V_report4))")
    cell = cell.replace("/content/V_c4r3_events.jsonl", "/content/V_c4r4_events.jsonl")
    for marker in ("run_scope_only", "V_c4r4_report.json", "V4_", "범위 시운전만"):
        if marker not in cell:
            raise RuntimeError("The scope-only cell is missing a required template marker")
    return cell


def _support_loader(support_name: str, support_sha: str, prefix: str) -> str:
    return f"""_S = {{'path': PARAMS['colab_vlm_dir'] + '/{support_name}', 'sha256': '{support_sha}'}}
_b = Path(_S['path']).read_bytes()
assert hashlib.sha256(_b).hexdigest() == _S['sha256'], '지원 코드 해시 불일치 — 중지'
_r = Path('/content') / ('{prefix}' + uuid.uuid4().hex)
_r.mkdir()
with zipfile.ZipFile(io.BytesIO(_b)) as _z:
    _m = json.loads(_z.read('MANIFEST.json'))
    assert set(_z.namelist()) == set(_m) | {{'MANIFEST.json'}}, '구성 불일치'
    for _n, _d in _m.items():
        _x = _z.read(_n)
        assert hashlib.sha256(_x).hexdigest() == _d, '내부 해시 불일치'
        (_r / _n).parent.mkdir(parents=True, exist_ok=True)
        (_r / _n).write_bytes(_x)
for _k in [k for k in sys.modules if k == 'vlm' or k.startswith('vlm.')]:
    del sys.modules[_k]
sys.path.insert(0, str(_r))
"""


PILOT_CAPS_LITERAL = ("{'select_calls': 20, 'diag_calls': 20, 'pilot_usd': '0.45', "
                      "'combined_stop_usd': '45', 'ceiling_usd': '50'}")


def pilot_prep_cell(support_name: str, support_sha: str) -> str:
    """Build the pilot lists in the scope preview runtime before asking for a key."""
    return f"""# 유료 검증 준비 — 복원과 입력 범위 검사를 마친 같은 런타임에서 실행합니다. 키 0 · 결제 0 · Drive 쓰기 0.
# 복원(약 25분) + flaking 재고(약 6분) + 범위 + 엔진커버 647장 SHA + 원장 중복 제거 + 파일럿 목록. 약 45~60분.
# 결과: /content/V_pilot_prep.json, 진행: /content/V_pilot_events.jsonl (60초마다 watchdog 줄)
import hashlib, io, json, sys, uuid, zipfile
from decimal import Decimal
from pathlib import Path
assert 'PARAMS' in globals() and '_credentials' in globals(), '복원 설정과 인증이 없습니다. 복원과 입력 범위 검사를 시작했던 런타임을 사용하세요.'
assert json.loads(Path('/content/V_c4r4_report.json').read_text())['verdict']['ready_for_paid_run'] is True, '복원 검사 결과의 ready_for_paid_run이 true여야 합니다. 입력 범위 검사 결과를 확인하세요.'
assert not Path('/content/V_pilot_report.json').exists(), '이미 유료 셀을 실행함 — 다시 준비하지 말 것'
assert Path(PARAMS['colab_vlm_dir']).is_dir(), 'Drive 마운트 없음'
{_support_loader(support_name, support_sha, 'VP_')}from vlm import pilot as V_pilot_mod
assert V_pilot_mod.__file__.startswith(str(_r)), '새 지원 코드가 로드되지 않음'
assert V_pilot_mod.CAPS == {PILOT_CAPS_LITERAL}, '상한 변경 — 중지'
assert V_pilot_mod.SELECT_RESERVE == Decimal('0.0098304') and V_pilot_mod.DIAG_RESERVE == Decimal('0.0122880')
assert 20 * V_pilot_mod.SELECT_RESERVE + 20 * V_pilot_mod.DIAG_RESERVE <= Decimal('0.45')
_project = PARAMS['colab_vlm_dir'].rsplit('/nova508_work/', 1)[0]
PILOT_PARAMS = dict(PARAMS, annotations_path=_project + '/{ANNOTATIONS["relative"]}',
                    annotations_sha256='{ANNOTATIONS["sha256"]}')
from google.auth.transport.requests import AuthorizedSession
_pilot_session = AuthorizedSession(_credentials)
V_pilot = V_pilot_mod.PilotRun(_pilot_session, PILOT_PARAMS)
print(V_pilot.prepare())
# 다시 보기(연결이 끊겼을 때 새 셀에): print(open('/content/V_pilot_events.jsonl').read()[-4000:])
"""


def pilot_paid_cell() -> str:
    """After preparation and approval, ask the user for the key with getpass and run the pilots."""
    return f"""# 첫 유료 검증 — 준비 셀 완료 뒤 사용자가 외부 API로 보낼 이미지 범위, 선별·진단 각 20장과 상한 US$0.45를 승인하면 키를 직접 입력합니다.
# 키는 getpass 로만 받고 파일 · 로그 · 출력에 남기지 않는다. 실패해도 자동 재시도 없음(이 셀을 다시 돌리지 말 것).
import getpass, json, warnings
from decimal import Decimal
from pathlib import Path
assert 'V_pilot' in globals() and V_pilot.prepared and V_pilot.dedup_done, '유료 검증 준비 셀에서 입력과 중복 원장 검사를 먼저 마치세요.'
assert not V_pilot.ran and not Path('/content/V_pilot_report.json').exists(), '이미 실행함 — 자동 재시도 금지'
assert V_pilot_mod.CAPS == {PILOT_CAPS_LITERAL}, '상한 변경 — 중지'
assert 20 * V_pilot_mod.SELECT_RESERVE + 20 * V_pilot_mod.DIAG_RESERVE <= Decimal('0.45')
assert len(V_pilot.select_rows) == 20 and len(V_pilot.diag_rows) == 20, '파일럿 목록 수 이상'
assert V_pilot.report['scope']['priority_after_protection'] == 1849, '보호 집합 · 제외 변경'
print('ledger_dedup', json.dumps(V_pilot.report['ledger_dedup'], ensure_ascii=False))
with warnings.catch_warnings():
    warnings.simplefilter('error', getpass.GetPassWarning)
    _key = getpass.getpass('DeepSeek API 키 (저장 · 출력하지 않음): ')
try:
    print(V_pilot.run_pilot(_key))
except RuntimeError as _e:
    print('중지(자동 재시도 없음):', _e)
finally:
    _key = None
    del _key
_s = V_pilot.report['pilot_summary']
print('pilot_summary', json.dumps(_s, ensure_ascii=False), 'report_sha256', V_pilot.report.get('pilot_sha256'))
assert _s['paid_calls'] <= 40 and _s.get('select_calls', 0) <= 20 and _s.get('diag_calls', 0) <= 20, '호출 상한 위반'
assert _s.get('pilot_spent_upper_usd') is None or Decimal(_s['pilot_spent_upper_usd']) <= Decimal('0.45'), '비용 상한 위반'
"""


def pilot_diag_cell() -> str:
    """Inspect the failed preparation in memory (no network, no key, no write)."""
    return """# 준비 실패 확인 — 준비가 멈춘 런타임의 메모리와 로컬 로그를 읽습니다(네트워크 0 · 키 0 · 쓰기 0).
import json
from collections import defaultdict
assert 'V_pilot' in globals() and not V_pilot.prepared and not V_pilot.ran, '유료 검증 준비가 실패한 런타임에서 실행하세요.'
_eng = [r for r in V_pilot.priority if r['source_kind'] == 'engine']
print('priority', len(V_pilot.priority), 'engine', len(_eng), 'engine_hashed', sum(bool(r.get('image_sha256')) for r in _eng))
_by = defaultdict(list)
for _row in V_pilot.priority:
    if _row.get('image_sha256'):
        _by[_row['image_sha256']].append(_row)
for _d, _rows in sorted(_by.items()):
    if len(_rows) > 1:
        print('dup', _d[:16], json.dumps([{_f: _row.get(_f) for _f in ('image_key', 'split', 'group_id', 'source_kind',
                                                                         'crc32', 'source_bytes')} for _row in _rows],
                                          ensure_ascii=False))
for _line in open('/content/V_pilot_events.jsonl').read().splitlines()[-3:]:
    print(_line[:600])
"""


def pilot_resume_cell(support_name: str, support_sha: str) -> str:
    """Reuse the verified restore and scope checks from the interrupted preparation."""
    return f"""# 준비 이어서 실행 — 엔진 SHA-256 확인 뒤에 멈춘 런타임에서 실행합니다. 키 0 · 결제 0 · Drive 쓰기 0.
# 앞선 준비의 복원·재집계·입력 범위 결과를 대조해 재사용하고, 고정 모듈·보관 원장 폴더·
# 과거 원장 스냅샷 · 엔진 ZIP 메타를 다시 확인한 뒤 우선 범위 내부 중복 제외 → 원장 중복 제거 → 목록. 약 1~5분.
# 결과: /content/V_pilot_prep_r2.json, 진행: /content/V_pilot_events.jsonl (60초마다 watchdog 줄)
import hashlib, io, json, sys, uuid, zipfile
from decimal import Decimal
from pathlib import Path
assert 'PARAMS' in globals() and '_credentials' in globals() and 'PILOT_PARAMS' in globals(), '준비 실패 당시의 런타임에서 실행하세요.'
assert 'V_pilot' in globals() and not V_pilot.prepared and not V_pilot.ran, '유료 검증 준비가 실패한 런타임에서 실행하세요.'
assert V_pilot.report['phases']['scope']['status'] == 'ok', '입력 범위 검사가 끝나지 않았습니다. 새 런타임에서 준비부터 실행하세요.'
assert not Path('/content/V_pilot_report.json').exists(), '이미 유료 셀을 실행함'
assert not Path('/content/V_pilot_prep_r2.json').exists(), '이어서 실행한 준비 보고서가 이미 있습니다. 아래 다시 보기 줄로 결과를 확인하세요.'
{_support_loader(support_name, support_sha, 'VP2_')}from vlm import pilot as V_pilot_mod
assert V_pilot_mod.__file__.startswith(str(_r)), '새 지원 코드가 로드되지 않음'
assert V_pilot_mod.CAPS == {PILOT_CAPS_LITERAL}, '상한 변경 — 중지'
assert V_pilot_mod.SELECT_RESERVE == Decimal('0.0098304') and V_pilot_mod.DIAG_RESERVE == Decimal('0.0122880')
assert 20 * V_pilot_mod.SELECT_RESERVE + 20 * V_pilot_mod.DIAG_RESERVE <= Decimal('0.45')
_pilot_a = V_pilot
V_pilot = V_pilot_mod.PilotRun(_pilot_session, PILOT_PARAMS, prep_name='V_pilot_prep_r2.json')
print(V_pilot.resume_prepare(_pilot_a))
# 다시 보기(연결이 끊겼을 때 새 셀에): print(open('/content/V_pilot_events.jsonl').read()[-4000:])
"""


def pilot_truncation_cell(support_name: str, support_sha: str) -> str:
    """Summarize output truncation from the restored ledger without a key.
    The ledger allows reads only inside ``exclusive()`` on the cell's main thread."""
    return f"""# 출력 잘림 확인 — 첫 유료 검증이 멈춘 런타임에서 보관 원장을 읽습니다. 키 0 · 결제 0 · 쓰기 0.
# 원장은 단독 읽기 컨텍스트 안에서 셀의 주 스레드로만 읽습니다.
import hashlib, io, json, sys, uuid, zipfile
from pathlib import Path
assert 'V_pilot' in globals() and V_pilot.ran and V_pilot._key is None, '첫 유료 검증이 멈춘 런타임에서 실행하세요.'
{_support_loader(support_name, support_sha, 'VD3_')}from vlm import pilot as V_pilot_mod2
assert V_pilot_mod2.__file__.startswith(str(_r)), '새 지원 코드가 로드되지 않음'
_stats = V_pilot_mod2.legacy_truncation_stats(V_pilot.runtime['visual_journal'],
                                              V_pilot.modules['cold_restore_visual']._proof_payload(V_pilot.ro))
print('legacy_truncation', json.dumps(_stats, ensure_ascii=False, sort_keys=True))
"""


def pilot_continue_cell(support_name: str, support_sha: str) -> str:
    """Continue the selection pilot after it stops in the current runtime."""
    return f"""# 선별 재개 — 첫 유료 검증이 9번째 선별의 출력 잘림에서 멈춘 런타임에서 실행합니다.
# 사용자가 남은 이미지의 외부 API 전송과 기존 비용을 포함한 US$0.45 상한을 승인한 뒤 키를 직접 입력합니다.
# 남은 선별 11 + 진단 20. 이미 호출한 9장은 다시 부르지 않음. 출력 잘림은 선별 20장 중 최대 3장까지 판정 없음으로 기록, 그 밖의 실패는 정지.
import getpass, hashlib, io, json, sys, uuid, warnings, zipfile
from decimal import Decimal
from pathlib import Path
assert 'V_pilot' in globals() and V_pilot.ran and V_pilot._key is None, '첫 유료 검증이 멈춘 런타임에서 실행하세요.'
assert V_pilot.report['phases']['select_smoke']['status'] == 'error' and 'diag_pilot' not in V_pilot.report['phases']
assert Path('/content/V_pilot_report.json').exists() and not Path('/content/V_pilot_report_r2.json').exists(), '첫 실행 기록이 없거나 선별 재개 결과가 이미 있습니다.'
_s0 = V_pilot.report['pilot_summary']
assert _s0['paid_calls'] == 9 and _s0['select_calls'] == 9 and _s0['diag_calls'] == 0 and _s0['pending_reservations'] == 0
{_support_loader(support_name, support_sha, 'VB2_')}from vlm import pilot as V_pilot_mod2
assert V_pilot_mod2.__file__.startswith(str(_r)), '새 지원 코드가 로드되지 않음'
assert V_pilot_mod2.CAPS == {PILOT_CAPS_LITERAL}, '상한 변경 — 중지'
assert V_pilot_mod2.MAX_SELECT_TRUNCATED == 3
assert Decimal(_s0['pilot_spent_upper_usd']) + 11 * V_pilot_mod2.SELECT_RESERVE + 20 * V_pilot_mod2.DIAG_RESERVE <= Decimal('0.45')
with warnings.catch_warnings():
    warnings.simplefilter('error', getpass.GetPassWarning)
    _key = getpass.getpass('DeepSeek API 키 (저장 · 출력하지 않음): ')
_pilot_b = V_pilot
V_pilot2 = V_pilot_mod2.PilotRun(_pilot_session, PILOT_PARAMS, report_name='V_pilot_report_r2.json')
try:
    print(V_pilot2.continue_pilot(_pilot_b, _key))
except RuntimeError as _e:
    print('중지(자동 재시도 없음):', _e)
finally:
    _key = None
    del _key
_s = V_pilot2.report['pilot_summary']
print('pilot_summary', json.dumps(_s, ensure_ascii=False), 'report_sha256', V_pilot2.report.get('pilot_sha256'))
assert _s['paid_calls'] <= 40 and _s.get('select_calls', 0) <= 20 and _s.get('diag_calls', 0) <= 20, '호출 상한 위반'
assert _s.get('select_truncated', 0) <= 3, '잘림 한도 위반'
assert _s.get('pilot_spent_upper_usd') is None or Decimal(_s['pilot_spent_upper_usd']) <= Decimal('0.45'), '비용 상한 위반'
"""


def pilot_diag_only_cell(support_name: str, support_sha: str) -> str:
    """Close selection after 16 calls and run only the 20-image diagnostic pilot."""
    return f"""# 진단만 실행 — 선별 재개가 16번째 호출의 결과 불확실로 멈춘 런타임에서 실행합니다.
# 사용자가 진단 이미지의 외부 API 전송과 기존 비용을 포함한 US$0.45 상한을 승인한 뒤 키를 직접 입력합니다.
# 선별 시험은 16회로 종결(남은 4장 호출 0, 종결 기록을 선별 원장 폴더에 새 파일로 남김) → 진단 20 만 실행.
# 진단 정지: 불확실 · 예약 초과 · 모델 변경 · 사용량 상한 초과. validation_failed · incomplete(출력 잘림) 는 기록 후 계속.
import getpass, hashlib, io, json, sys, uuid, warnings, zipfile
from decimal import Decimal
from pathlib import Path
assert 'V_pilot2' in globals() and V_pilot2.ran and V_pilot2._key is None, '선별 재개가 멈춘 런타임에서 실행하세요.'
assert V_pilot2.report['phases']['select_smoke']['status'] == 'error' and 'diag_pilot' not in V_pilot2.report['phases']
assert Path('/content/V_pilot_report_r2.json').exists() and not Path('/content/V_pilot_report_r3.json').exists(), '선별 재개 기록이 없거나 진단 결과가 이미 있습니다.'
_s0 = V_pilot2.report['pilot_summary']
assert _s0['paid_calls'] == 16 and _s0['select_calls'] == 16 and _s0['diag_calls'] == 0 and _s0['pending_reservations'] == 0
assert _s0['select_status'] == {{'judged': 14, 'incomplete_no_retry': 1, 'uncertain_no_retry': 1}}
assert _s0['pilot_spent_upper_usd'] == '0.0414666' and _s0['accounted_upper_usd'] == '12.1300497'
{_support_loader(support_name, support_sha, 'VB3_')}from vlm import pilot as V_pilot_mod3
assert V_pilot_mod3.__file__.startswith(str(_r)), '새 지원 코드가 로드되지 않음'
assert V_pilot_mod3.CAPS == {PILOT_CAPS_LITERAL}, '상한 변경 — 중지'
assert Decimal(_s0['pilot_spent_upper_usd']) + 20 * V_pilot_mod3.DIAG_RESERVE <= Decimal('0.45')
V_pilot2.modules['deepseek_visual_mixed_7000'].validate_policy(V_pilot2.policies['scratch'])  # 24 h 신선도(키 입력 전)
print('freshness_checked_at', V_pilot2.policies['scratch']['price_evidence']['checked_at'],
      V_pilot2.policies['scratch']['model_evidence']['checked_at'], '(+24 h 기한)')
with warnings.catch_warnings():
    warnings.simplefilter('error', getpass.GetPassWarning)
    _key = getpass.getpass('DeepSeek API 키 (저장 · 출력하지 않음): ')
V_pilot3 = V_pilot_mod3.PilotRun(_pilot_session, PILOT_PARAMS, report_name='V_pilot_report_r3.json')
try:
    print(V_pilot3.diag_only_pilot(V_pilot2, _key))
except RuntimeError as _e:
    print('중지(자동 재시도 없음):', _e)
finally:
    _key = None
    del _key
_s = V_pilot3.report['pilot_summary']
print('pilot_summary', json.dumps(_s, ensure_ascii=False), 'report_sha256', V_pilot3.report.get('pilot_sha256'))
print('select_closed', json.dumps(V_pilot3.report.get('select_closed', {{}}).get('receipt'), ensure_ascii=False))
assert _s['select_calls'] == 16 and _s['paid_calls'] <= 36 and _s.get('diag_calls', 0) <= 20, '호출 상한 위반'
assert _s.get('pilot_spent_upper_usd') is None or Decimal(_s['pilot_spent_upper_usd']) <= Decimal('0.45'), '비용 상한 위반'
"""


def build_pilot(out: Path, folder: str, resume: bool = False, cont: bool = False, diag_only: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    zbody = support_zip()
    zsha = sha(zbody)
    support_name = f"V_support_{zsha[:16]}.zip"
    (out / support_name).write_bytes(zbody)
    result = {"support": {"name": support_name, "sha256": zsha, "bytes": len(zbody)}}
    stamp = folder.removeprefix("V-")
    if diag_only:
        cells = (("diag_only", f"V_pilot_B3_진단전용셀_{stamp}.py", pilot_diag_only_cell(support_name, zsha)),)
    elif cont:
        cells = (("truncation", f"V_pilot_D3_잘림통계셀_{stamp}.py", pilot_truncation_cell(support_name, zsha)),
                 ("continue", f"V_pilot_B2_이어실행셀_{stamp}_r2.py", pilot_continue_cell(support_name, zsha)))
    else:
        cells = ((("diag", f"V_pilot_D_진단셀_{stamp}.py", pilot_diag_cell()),
                  ("resume", f"V_pilot_A2_이어받기셀_{stamp}.py", pilot_resume_cell(support_name, zsha)))
                 if resume else
                 (("prep", f"V_pilot_A_준비셀_{stamp}.py", pilot_prep_cell(support_name, zsha)),
                  ("paid", f"V_pilot_B_유료셀_{stamp}.py", pilot_paid_cell())))
    for key, name, body in cells:
        data = body.encode()
        compile(data, name, "exec")
        (out / name).write_bytes(data)
        result[key] = {"name": name, "sha256": sha(data), "bytes": len(data)}
    return result


B4_EXPECTED_LITERAL = ("{'lists_sha256_prefix': '10802ec13c8f09b5', 'old_snapshot_sha256_prefix': 'ee7efdc3ad1a9ba1', "
                       "'legacy_upper_usd': '12.0885831', 'select_events': 33, 'select_reserved': 16, "
                       "'select_status': {'judged': 14, 'incomplete_no_retry': 1, 'uncertain_no_retry': 1}, "
                       "'select_upper_usd': '0.0414666', 'diag_events': 1, 'accounted_upper_usd': '12.1300497'}")


def b4_notebook(params: dict, support_name: str, support_sha: str, folder: str) -> dict:
    """Prepare in a fresh CPU runtime and rebuild the state from the Drive ledger.
    Check current pricing and model details before running the 20-image diagnostic pilot."""
    p = pprint.pformat(dict(sorted(params.items())), width=100, sort_dicts=True)
    ast.literal_eval(p)
    cells = [
        _cell(f"""# 새 CPU 런타임에서 DeepSeek 진단 재개

**새 CPU 런타임**에서 셀 1 → 2 → 3 순서로 실행합니다. E01 런타임 · 탭은 쓰지 않습니다.

- 셀 3(준비, 키 0 · 결제 0 · Drive 쓰기 0): 고정 코드 · 과거 원장 복원 · 범위 · 엔진 SHA · 목록을 다시 만들고(약 45~60분),
  Drive의 선별 원장(`072d-select` 33건)과 진단 원장(`072c-diag` 1건)에서 상태를 복원합니다. 복원한 호출 수·비용·지문을 `vlm/pilot.py`의 `B4_EXPECTED`와 대조하고 공식 가격 페이지를 키 없이 확인합니다. 복원 성공은 `recover: OK`로 표시됩니다.
- 셀 4(유료): 셀 3의 원장 복원 결과를 확인합니다. 사용자가 진단 이미지 최대 20장의 외부 API 전송과 기존 파일럿 호출을 포함한 비용 상한 US$0.45를 승인한 뒤 키를 직접 입력합니다.
  `/models`로 모델을 확인하고 선별 종료와 갱신된 정책을 새 원장 파일에 기록한 뒤 진단을 실행합니다.
  `vlm/pilot.py`의 `_diag_pilot`은 예약할 비용이 부족하거나 호출 결과가 불확실하거나 예약·모델·사용량 제한을 어기면 멈춥니다. 출력이 잘리거나 응답 형식 검증에 실패하면 결과를 기록하고 이어갑니다. 자동 재시도는 없습니다. 결과 표는 Drive의 새 파일과 화면에서 확인합니다.
- 연결이 끊기면 **셀 5(다시 보기)만** 실행하세요. 셀 3 · 4 를 다시 실행하지 마세요.
- 지원 코드: `{folder}/{support_name}` (sha256 `{support_sha}`)
""", "markdown"),
        _cell(f"""# 1. 고정값 — 수정하지 마세요.
import os
if globals().get('_v_b4_attempted') or os.path.exists('/content/V_pilot_prep_b4.json'):
    raise RuntimeError('이미 실행한 런타임입니다. 셀 5 로 결과만 다시 보세요.')
_v_b4_attempted = True
PARAMS = {p}
SUPPORT = {{'path': PARAMS['colab_vlm_dir'] + '/{support_name}', 'sha256': '{support_sha}'}}
"""),
        _cell(f"""# 2. Drive 연결 · 지원 코드 해시 확인 (키 0)
import hashlib, io, json, sys, uuid, zipfile
from decimal import Decimal
from pathlib import Path
if not os.environ.get('COLAB_RELEASE_TAG') or Path('/dev/nvidia0').exists():
    raise RuntimeError('Colab CPU 런타임에서 실행하세요.')
from google.colab import drive, auth
drive.mount('/content/drive')
auth.authenticate_user()
import google.auth
_credentials, _ = google.auth.default()
_body = Path(SUPPORT['path']).read_bytes()
if hashlib.sha256(_body).hexdigest() != SUPPORT['sha256']:
    raise RuntimeError('지원 코드 ZIP 해시 불일치 — 중지')
_root = Path('/content') / ('VB4_' + uuid.uuid4().hex)
_root.mkdir()
with zipfile.ZipFile(io.BytesIO(_body)) as _z:
    _manifest = json.loads(_z.read('MANIFEST.json'))
    if set(_z.namelist()) != set(_manifest) | {{'MANIFEST.json'}}:
        raise RuntimeError('지원 코드 구성 불일치')
    for _name, _digest in _manifest.items():
        _data = _z.read(_name)
        if hashlib.sha256(_data).hexdigest() != _digest:
            raise RuntimeError('지원 코드 내부 해시 불일치')
        (_root / _name).parent.mkdir(parents=True, exist_ok=True)
        with (_root / _name).open('xb') as _f: _f.write(_data)
sys.path.insert(0, str(_root))
from vlm import pilot as V_pilot_mod
assert V_pilot_mod.__file__.startswith(str(_root)), '지원 코드가 로드되지 않음'
assert V_pilot_mod.CAPS == {PILOT_CAPS_LITERAL}, '상한 변경 — 중지'
assert V_pilot_mod.DIAG_RESERVE == Decimal('0.0122880') and V_pilot_mod.SELECT_RESERVE == Decimal('0.0098304')
assert V_pilot_mod.B4_EXPECTED == {B4_EXPECTED_LITERAL}, '기록값 변경 — 중지'
print('support ok', SUPPORT['sha256'][:16])
"""),
        _cell(f"""# 3. 준비 — 키 0 · 결제 0 · Drive 쓰기 0 (약 45~60분, 1분마다 watchdog 줄)
from google.auth.transport.requests import AuthorizedSession
_project = PARAMS['colab_vlm_dir'].rsplit('/nova508_work/', 1)[0]
PILOT_PARAMS = dict(PARAMS, annotations_path=_project + '/{ANNOTATIONS["relative"]}',
                    annotations_sha256='{ANNOTATIONS["sha256"]}')
_pilot_session = AuthorizedSession(_credentials)
V_b4 = V_pilot_mod.PilotRun(_pilot_session, PILOT_PARAMS, prep_name='V_pilot_prep_b4.json',
                            report_name='V_pilot_report_b4.json')
print(V_b4.prepare())
print(V_b4.recover_ledger())
"""),
        _cell(f"""# 4. 유료 — 원장 복원 완료, 이미지 전송과 비용에 대한 사용자 승인을 확인합니다. 키는 직접 입력하고 실행 뒤 지웁니다.
import getpass, warnings
assert globals().get('V_b4') is not None and V_b4.prepared and getattr(V_b4, 'recovered', False), '셀 3에서 준비와 원장 복원을 마친 뒤 실행하세요.'
assert not V_b4.ran and not Path('/content/V_pilot_report_b4.json').exists(), '이미 실행함 — 다시 돌리지 말 것'
assert V_pilot_mod.CAPS == {PILOT_CAPS_LITERAL}, '상한 변경 — 중지'
_rec = V_b4.report['ledger_recovered']
assert Decimal(_rec['accounted_upper_usd']) == Decimal('12.1300497') and _rec['select_reserved'] == 16
assert _rec['diag_events'] == 1 and _rec['not_called_select'] == 4
assert len(V_b4.diag_rows) == 20 and V_b4.state['diag_calls'] == 0
assert Decimal(_rec['accounted_upper_usd']) - V_b4.legacy_upper + 20 * V_pilot_mod.DIAG_RESERVE <= Decimal('0.45')
with warnings.catch_warnings():
    warnings.simplefilter('error', getpass.GetPassWarning)
    _key = getpass.getpass('DeepSeek API 키 (저장 · 출력하지 않음): ')
try:
    print(V_b4.run_diag_b4(_key))
except RuntimeError as _e:
    print('중지(자동 재시도 없음):', _e)
finally:
    _key = None
    del _key
_s = V_b4.report['pilot_summary']
print('pilot_summary', json.dumps(_s, ensure_ascii=False), 'report_sha256', V_b4.report.get('pilot_sha256'))
print('policy_refresh', json.dumps(V_b4.report.get('policy_refresh'), ensure_ascii=False))
print('diag_table', json.dumps({{k: v for k, v in V_b4.report.get('diag_table', {{}}).items() if k != 'summary'}}))
_t = Path('/content/V_pilot_table_b4.md')
print(_t.read_text() if _t.exists() else '결과 표 없음')
assert _s['select_calls'] == 16 and _s['paid_calls'] <= 36 and _s.get('diag_calls', 0) <= 20, '호출 상한 위반'
assert _s.get('pilot_spent_upper_usd') is None or Decimal(_s['pilot_spent_upper_usd']) <= Decimal('0.45'), '비용 상한 위반'
"""),
        _cell("""# 5. 다시 보기 — 연결이 끊겼을 때 이 셀만 실행 (키 0 · 쓰기 0)
import json, hashlib
from pathlib import Path
for _n in ('V_pilot_report_b4.json', 'V_pilot_recover_b4.json', 'V_pilot_prep_b4.json'):
    _p = Path('/content') / _n
    if _p.exists():
        _b = _p.read_bytes(); _r = json.loads(_b)
        print(_n, hashlib.sha256(_b).hexdigest(), json.dumps(_r.get('pilot_summary') or _r.get('ledger_recovered')
                                                                or _r.get('phases'), ensure_ascii=False)[:3000])
        break
_t = Path('/content/V_pilot_table_b4.md')
print(_t.read_text() if _t.exists() else '결과 표 없음')
_e = Path('/content/V_pilot_events.jsonl')
print(''.join(_e.read_text().splitlines(keepends=True)[-15:]) if _e.exists() else '기록 없음')
"""),
    ]
    return {"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"name": "python3",
            "display_name": "Python 3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}


def build_b4(out: Path, folder: str, local_config: Path = ROOT / "configs/local/vlm.yaml") -> dict:
    local = yaml.safe_load(Path(local_config).read_text())
    legacy = json.loads(Path(local["legacy_params_json"]).read_text())
    out.mkdir(parents=True, exist_ok=True)
    zbody = support_zip()
    zsha = sha(zbody)
    support_name = f"V_support_{zsha[:16]}.zip"
    (out / support_name).write_bytes(zbody)
    notebook = b4_notebook(c4_params(local, legacy, folder), support_name, zsha, folder)
    compile_cells(notebook)
    body = (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode()
    name = "V_pilot_B4_진단재개_20261111.ipynb"
    (out / name).write_bytes(body)
    return {"support": {"name": support_name, "sha256": zsha, "bytes": len(zbody)},
            "notebook": {"name": name, "sha256": sha(body), "bytes": len(body)}, "local": local}


def compile_cells(notebook: dict) -> int:
    """Every code cell must be valid Python (no shell magics are used)."""
    count = 0
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"<cell {index}>", "exec")
            count += 1
    return count


def c4_params(local: dict, legacy: dict, folder: str) -> dict:
    params = {k: legacy[k] for k in LEGACY_KEYS}
    params.update(PINNED_CONSTANTS)
    project = local["colab_drive_project"].rstrip("/")
    params.update(
        a_checkpoint_id=local["a_checkpoint_id"],
        colab_vlm_dir=f"{project}/nova508_work/vlm/{folder}",
        folder_072b=f"{project}/nova508_work/vlm/reference-ledger-run",
        legacy_support_zip=f"{project}/nova508_work/vlm/{local['legacy_support_zip_name']}",
        scope_dry_run=True, watchdog_seconds=60)
    return params


def build(out: Path, folder: str, local_config: Path = ROOT / "configs/local/vlm.yaml", suffix: str = "") -> dict:
    local = yaml.safe_load(Path(local_config).read_text())
    legacy = json.loads(Path(local["legacy_params_json"]).read_text())
    out.mkdir(parents=True, exist_ok=True)
    zbody = support_zip()
    zsha = sha(zbody)
    support_name = f"V_support_{zsha[:16]}.zip"
    nb = c4_notebook(c4_params(local, legacy, folder), support_name, zsha, folder)
    nbody = (json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode()
    (out / support_name).write_bytes(zbody)
    nb_name = f"V_C4_읽기전용진단_{folder.removeprefix('V-')}{suffix}.ipynb"
    compile_cells(nb)
    (out / nb_name).write_bytes(nbody)
    rev = suffix.removeprefix("_") or "r3"
    maker = {"r3": scratch_cell_r3, "r4": scratch_cell_r4}.get(rev, scratch_cell_r3)
    scratch = maker(support_name, zsha).encode()
    compile(scratch, f"<scratch {rev}>", "exec")
    scratch_name = f"V_C4_{rev}_스크래치셀_{folder.removeprefix('V-')}.py"
    (out / scratch_name).write_bytes(scratch)
    return {"support": {"name": support_name, "sha256": zsha, "bytes": len(zbody)},
            "notebook": {"name": nb_name, "sha256": sha(nbody), "bytes": len(nbody)},
            "scratch": {"name": scratch_name, "sha256": sha(scratch), "bytes": len(scratch)}, "local": local}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folder", default="V-20261108")
    parser.add_argument("--suffix", default="", help="new file name suffix, e.g. _r2 (never overwrite)")
    parser.add_argument("--publish", action="store_true", help="create-only copy into the Drive desktop mount")
    parser.add_argument("--scratch-only", action="store_true", help="Build the support ZIP and restore retry cell")
    parser.add_argument("--pilot", action="store_true", help="Build the read-only preparation and first paid validation cells")
    parser.add_argument("--pilot-resume", action="store_true", help="Build cells to inspect a preparation failure and resume after the engine digest check")
    parser.add_argument("--pilot-continue", action="store_true", help="Build the truncation check and selection continuation cells")
    parser.add_argument("--pilot-diag-only", action="store_true", help="Build the cell that closes selection after 16 calls and runs diagnostics only")
    parser.add_argument("--b4", action="store_true", help="Build the notebook that restores the ledger in a fresh CPU runtime before paid diagnostic calls")
    args = parser.parse_args(argv)
    if args.b4:
        result = build_b4(args.out, args.folder)
        local = result.pop("local")
        kinds = ("support", "notebook")
    elif args.pilot or args.pilot_resume or args.pilot_continue or args.pilot_diag_only:
        result = build_pilot(args.out, args.folder, resume=args.pilot_resume, cont=args.pilot_continue,
                             diag_only=args.pilot_diag_only)
        local = yaml.safe_load((ROOT / "configs/local/vlm.yaml").read_text())
        kinds = (("support", "diag_only") if args.pilot_diag_only else
                 ("support", "truncation", "continue") if args.pilot_continue else
                 ("support", "diag", "resume") if args.pilot_resume else ("support", "prep", "paid"))
    else:
        result = build(args.out, args.folder, suffix=args.suffix)
        local = result.pop("local")
        kinds = ("support", "scratch") if args.scratch_only else ("support", "notebook", "scratch")
    if args.publish:
        from vlm.drive_copy import copy_new
        dest = Path(local["mac_drive_project"]) / "nova508_work" / "vlm" / args.folder
        result["published"] = []
        for k in kinds:
            existing = dest / result[k]["name"]
            if k == "support" and existing.exists():
                # Same content-addressed name: reuse only when the bytes are identical; never overwrite.
                if sha(existing.read_bytes()) != result[k]["sha256"]:
                    raise RuntimeError("Existing support ZIP differs; refusing to continue")
                result["published"].append({"name": existing.name, "sha256": result[k]["sha256"],
                                            "existing_verified": True})
                continue
            result["published"].append(copy_new(args.out / result[k]["name"], dest, create_dir=True))
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
