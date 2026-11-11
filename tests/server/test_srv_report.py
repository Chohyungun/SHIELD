"""보고서 v1 고정 템플릿 · 지식표 · 판 · 검토 상태 · 복구 스캐너(검증 항목)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from sqlalchemy import func, select
from srv_helpers import AUTH, post_event

from server import db
from server.app import create_app
from server.classmap import load_class_map
from server.config import SYNTH_CMAP_PATH, ConfigError
from server.report.knowledge import load_knowledge
from server.report.template_v1 import SECTION_KEYS, build_facts, generate, render_document
from server.tools.synth_events import make_event

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden"
FIXTURES = HERE / "fixtures"
VECTORS = HERE.parents[1] / "server/schemas/vectors/hash_vectors_v0.json"
BANNED = ("mm", "합격", "불합격")


def _report(client, event_id):
    r = client.get(f"/api/v1/events/{event_id}/report")
    assert r.status_code == 200, r.text
    return r.json()


def _draft_for(event: dict, knowledge_path=None):
    from server.canonical import body_digest
    from server.config import DEFAULT_KNOWLEDGE_PATH
    from server.schemas.event_v0 import parse_event

    norm, sha = body_digest(parse_event(json.dumps(event).encode()))
    cmap = load_class_map(SYNTH_CMAP_PATH)
    kn = load_knowledge(knowledge_path or DEFAULT_KNOWLEDGE_PATH)
    offset = 540
    facts = build_facts(norm, body_sha256=sha, tz_offset_min=offset, class_map=cmap, knowledge=kn)
    return generate(facts)


# ---- 생성 · 골든 ---------------------------------------------------------------

def test_created_event_gets_draft_report(client):
    ev = make_event(seed=70, policy="metadata", n_det=2).event
    assert post_event(client, ev).status_code == 201
    rep = _report(client, ev["event_id"])
    assert rep["status"] == "draft" and rep["head_revision"] == 1
    rev = rep["revision"]
    assert rev["generator"] == "template_v1" and rev["author"] == "system:template_v1"
    assert set(rev["sections"]) == set(SECTION_KEYS)
    assert rev["template_version"] == "report_template/v1"
    assert len(rev["knowledge_sha256"]) == 64 and len(rev["class_map_digest"]) == 64


def _golden_cases():
    base = json.loads(VECTORS.read_text(encoding="utf-8"))["base"]
    normal = make_event(seed=71, policy="full", n_det=0).event
    hold = make_event(seed=72, policy="roi", n_det=1, hold=True).event
    return {"defect_metadata": base, "normal_full": normal, "hold_roi": hold}


@pytest.mark.parametrize("name", sorted(_golden_cases()))
def test_golden_reports(name):
    draft = _draft_for(_golden_cases()[name])
    text = render_document(draft.header_md, draft.sections)
    expected = (GOLDEN / f"report_v1_{name}.md").read_text(encoding="utf-8")
    assert text == expected


def test_generation_is_deterministic():
    ev = _golden_cases()["defect_metadata"]
    a, b = _draft_for(ev), _draft_for(ev)
    assert (a.header_md, a.sections) == (b.header_md, b.sections)


def test_hold_replaces_sections_2_to_4():
    draft = _draft_for(_golden_cases()["hold_roi"])
    assert "판독 보류" in draft.sections["observations"]
    assert "흐림" in draft.sections["observations"]
    for k in ("causes", "checks", "actions"):
        assert draft.sections[k].strip() == "- 판독 보류 — 재촬영 · 육안 확인 뒤 작성"


def test_empty_knowledge_gives_unknown_and_withheld():
    draft = _draft_for(_golden_cases()["defect_metadata"])
    assert "미상" in draft.sections["causes"]
    assert "확인되지 않은 맥락: 도료 종류 · 도막 두께 · 습도 · 표면 처리" in draft.sections["causes"]
    assert "보류 — 출처가 확인된 조치 후보 없음" in draft.sections["actions"]


def test_knowledge_candidates_carry_source():
    draft = _draft_for(_golden_cases()["defect_metadata"], FIXTURES / "knowledge_synth.yaml")
    assert "후보" in draft.sections["causes"] and "SYN-01" in draft.sections["causes"]
    assert "SYN-02" in draft.sections["actions"] and "적용 범위" in draft.sections["actions"]
    assert "[합성 항목]" in draft.sections["actions"]
    # 지식표에 없는 클래스(9005) 는 여전히 미상
    assert "합성결함5: 미상" in draft.sections["causes"]


def test_policy_changes_only_scope_and_image_check():
    """검출이 같으면 관찰 · 원인 · 조치 절은 정책과 상관없이 같다(§4)."""
    base = _golden_cases()["defect_metadata"]
    full = copy.deepcopy(base)
    full["transfer"] = {"policy": "full", "uploads": [
        {"role": "full", "sha256": base["image"]["sha256"], "bytes": base["image"]["bytes"]}]}
    a, b = _draft_for(base), _draft_for(full)
    for k in ("observations", "causes", "actions"):
        assert a.sections[k] == b.sections[k]
    assert "원본 이미지 확인 필요" in a.sections["checks"]
    assert "원본 이미지 확인 필요" not in b.sections["checks"]
    assert "이미지 미전송: 구조화 결과만으로 작성" in a.header_md
    assert "이미지 미전송" not in b.header_md


@pytest.mark.parametrize("policy", ["full", "roi", "metadata"])
@pytest.mark.parametrize("seed", range(5))
def test_no_banned_terms(policy, seed):
    ev = make_event(seed=80 + seed, policy=policy, n_det=seed % 4, hold=(seed == 3)).event
    draft = _draft_for(ev, FIXTURES / "knowledge_synth.yaml")
    text = render_document(draft.header_md, draft.sections)
    for word in BANNED:
        assert word not in text


def test_normal_report_says_not_a_defect_free_judgement():
    draft = _draft_for(_golden_cases()["normal_full"])
    assert "검출 없음" in draft.sections["observations"]
    assert "결함이 없다는 판정이 아니다" in draft.sections["observations"]


# ---- 지식표 fail-closed --------------------------------------------------------

@pytest.mark.parametrize("missing", ["source", "reviewed_by", "reviewed_at", "scope"])
def test_knowledge_without_required_field_refuses_startup(make_config, tmp_path, missing):
    entry = {"category_id": 9003, "kind": "cause", "text": "합성 원인",
             "source": {"doc_id": "SYN-01", "page": "3"}, "scope": "합성",
             "reviewed_by": "tester", "reviewed_at": "2026-10-24", "synthetic": True}
    del entry[missing]
    p = tmp_path / "kn.yaml"
    p.write_text(json.dumps({"knowledge_version": "t", "entries": [entry]}), encoding="utf-8")
    with pytest.raises(ConfigError):
        create_app(make_config(knowledge_path=p))


# ---- 판 · 검토 -----------------------------------------------------------------

def _post_and_report(client, seed=90, **kw):
    ev = make_event(seed=seed, policy="metadata", n_det=1, **kw).event
    post_event(client, ev)
    return ev, _report(client, ev["event_id"])


def _edit(client, report_id, base, sections, editor="검토자A", note="문구 보완"):
    return client.post(f"/api/v1/reports/{report_id}/revisions", headers=AUTH,
                       json={"base_revision": base, "sections": sections,
                             "editor": editor, "note": note})


def _review(client, report_id, action, reviewer="검토자A", note="확인", revision=None, **extra):
    if revision is None:  # 기본: 지금 최신판을 보고 검토한다
        revision = client.get(f"/api/v1/reports/{report_id}/revisions").json()["head_revision"]
    return client.post(f"/api/v1/reports/{report_id}/review", headers=AUTH,
                       json={"action": action, "reviewer": reviewer, "note": note,
                             "revision": revision, **extra})


def test_edit_creates_revision_and_history(client):
    ev, rep = _post_and_report(client)
    rid = rep["report_id"]
    r = _edit(client, rid, 1, {"checks": "- 검사자 육안 확인 완료"})
    assert r.status_code == 201 and r.json()["revision"] == 2
    rep2 = _report(client, ev["event_id"])
    assert rep2["head_revision"] == 2
    assert rep2["revision"]["sections"]["checks"] == "- 검사자 육안 확인 완료"
    assert rep2["revision"]["sections"]["observations"] == rep["revision"]["sections"]["observations"]
    assert rep2["revision"]["generator"] == "human" and rep2["revision"]["author"] == "검토자A"
    hist = client.get(f"/api/v1/reports/{rid}/revisions").json()["revisions"]
    assert [h["revision"] for h in hist] == [1, 2]
    assert hist[1]["note"] == "문구 보완"


def test_stale_base_revision_409(client):
    _, rep = _post_and_report(client, seed=91)
    rid = rep["report_id"]
    assert _edit(client, rid, 1, {"checks": "a"}).status_code == 201
    r = _edit(client, rid, 1, {"checks": "b"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "stale_revision"


@pytest.mark.parametrize("payload", [
    {"sections": {"checks": "x"}, "editor": "", "note": "n"},
    {"sections": {"checks": "x"}, "editor": "e", "note": " "},
    {"sections": {"unknown": "x"}, "editor": "e", "note": "n"},
    {"sections": {}, "editor": "e", "note": "n"},
])
def test_edit_validation_422(client, payload):
    _, rep = _post_and_report(client, seed=92)
    r = client.post(f"/api/v1/reports/{rep['report_id']}/revisions", headers=AUTH,
                    json={"base_revision": 1, **payload})
    assert r.status_code == 422


def test_review_state_machine(client):
    _, rep = _post_and_report(client, seed=93)
    rid = rep["report_id"]
    r = _review(client, rid, "approve", review_duration_ms=4200)
    assert r.status_code == 200 and r.json()["status"] == "approved"
    assert _edit(client, rid, 1, {"checks": "x"}).json()["error"]["code"] == "status_not_editable"
    r = _review(client, rid, "approve")
    assert r.status_code == 409 and r.json()["error"]["code"] == "invalid_transition"
    assert _review(client, rid, "reopen", note="재검토").json()["status"] == "draft"
    assert _review(client, rid, "retake", note="흐림 재촬영").json()["status"] == "retake_requested"
    assert _review(client, rid, "reopen", note="재촬영 반영").json()["status"] == "draft"
    assert _review(client, rid, "reject", note="오검출").json()["status"] == "rejected"
    engine = client.app.state.services.engine
    with engine.connect() as conn:
        acts = conn.execute(select(db.review_actions).order_by(db.review_actions.c.id)).all()
    assert [a.to_status for a in acts] == ["approved", "draft", "retake_requested", "draft",
                                           "rejected"]
    assert acts[0].review_duration_ms == 4200


@pytest.mark.parametrize("payload", [
    {"action": "approve", "reviewer": "", "note": "n", "revision": 1},
    {"action": "approve", "reviewer": "r", "note": "", "revision": 1},
    {"action": "delete", "reviewer": "r", "note": "n", "revision": 1},
    {"action": "approve", "reviewer": "r", "note": "n"},  # 검토한 판 번호 없음(1024d I1)
])
def test_review_validation_422(client, payload):
    _, rep = _post_and_report(client, seed=94)
    r = client.post(f"/api/v1/reports/{rep['report_id']}/review", headers=AUTH, json=payload)
    assert r.status_code == 422


def test_report_write_api_needs_token(client):
    _, rep = _post_and_report(client, seed=95)
    rid = rep["report_id"]
    r = client.post(f"/api/v1/reports/{rid}/review",
                    json={"action": "approve", "reviewer": "r", "note": "n", "revision": 1})
    assert r.status_code == 401


def test_review_of_unseen_revision_409(client):
    """1024d I1: 1판을 보고 낸 승인은 그 사이 2판이 저장됐으면 409(새 판 있음)."""
    _, rep = _post_and_report(client, seed=96)
    rid = rep["report_id"]
    assert _edit(client, rid, 1, {"actions": "다른 검토자가 새로 쓴 조치"}).status_code == 201
    r = _review(client, rid, "approve", revision=1)
    assert r.status_code == 409 and r.json()["error"]["code"] == "stale_revision"
    assert "새 판" in r.json()["error"]["message"]
    hist = client.get(f"/api/v1/reports/{rid}/revisions").json()
    assert hist["status"] == "draft" and hist["review_actions"] == []
    r = _review(client, rid, "approve", revision=2)
    assert r.status_code == 200 and r.json()["status"] == "approved"
    acts = client.get(f"/api/v1/reports/{rid}/revisions").json()["review_actions"]
    assert [a["revision"] for a in acts] == [2]


def test_report_404(client):
    assert client.get("/api/v1/events/00000000-0000-4000-8000-000000000000/report").status_code == 404
    assert client.get("/api/v1/reports/999/revisions").status_code == 404


# ---- 실패 · 복구 (검증 항목) ----------------------------------------------------

class SimulatedCrash(Exception):
    """커밋 뒤 · 보고서 생성 전 프로세스 종료를 흉내 낸다."""


def _report_rows(engine):
    with engine.connect() as conn:
        reps = conn.execute(select(db.reports)).all()
        revs = conn.execute(select(func.count()).select_from(db.report_revisions)).scalar_one()
    return reps, revs


def test_crash_window_recovered_on_restart(make_config, make_client):
    cfg = make_config()
    c1 = make_client(config=cfg)
    ev = make_event(seed=100, policy="metadata", n_det=1).event

    def crash(event_id):
        raise SimulatedCrash(event_id)

    c1.app.state.services.ingest.on_stored = crash
    with pytest.raises(SimulatedCrash):
        post_event(c1, ev)
    reps, revs = _report_rows(c1.app.state.services.engine)
    assert [r.status for r in reps] == ["pending"] and revs == 0

    c2 = make_client(config=cfg)  # 같은 state_dir 로 재기동 → 기동 복구 스캐너
    rep = _report(c2, ev["event_id"])
    assert rep["status"] == "draft" and rep["head_revision"] == 1
    r = post_event(c2, ev)  # 폰 큐가 ack 를 못 받아 다시 보낸 경우
    assert r.status_code == 200
    reps, revs = _report_rows(c2.app.state.services.engine)
    assert len(reps) == 1 and revs == 1


def test_crash_then_resend_generates_once(make_config, make_client):
    cfg = make_config()
    c1 = make_client(config=cfg)
    ev = make_event(seed=101, policy="metadata", n_det=1).event
    real = c1.app.state.services.ingest.on_stored

    def crash(event_id):
        raise SimulatedCrash(event_id)

    c1.app.state.services.ingest.on_stored = crash
    with pytest.raises(SimulatedCrash):
        post_event(c1, ev)
    c1.app.state.services.ingest.on_stored = real
    assert post_event(c1, ev).status_code == 200  # duplicate 인데 보고서가 pending → 그 자리에서 생성
    assert _report(c1, ev["event_id"])["status"] == "draft"
    reps, revs = _report_rows(c1.app.state.services.engine)
    assert len(reps) == 1 and revs == 1
    c2 = make_client(config=cfg)
    assert c2.app.state.services.reports.recover_pending() == 0


def test_generation_failure_marks_failed_and_regenerate(client, monkeypatch):
    import server.report.service as svc_mod

    def boom(*a, **k):
        raise RuntimeError("injected template failure")

    monkeypatch.setattr(svc_mod, "generate", boom)
    ev = make_event(seed=102, policy="metadata", n_det=1).event
    assert post_event(client, ev).status_code == 201  # 이벤트는 남는다
    rep = _report(client, ev["event_id"])
    assert rep["status"] == "failed" and "injected" in rep["last_error"]
    monkeypatch.undo()
    r = client.post(f"/api/v1/reports/{rep['report_id']}/regenerate", headers=AUTH)
    assert r.status_code == 200 and r.json()["status"] == "draft"
    r = client.post(f"/api/v1/reports/{rep['report_id']}/regenerate", headers=AUTH)
    assert r.status_code == 409


def test_scanner_leaves_failed_alone(make_config, make_client, monkeypatch):
    import server.report.service as svc_mod

    cfg = make_config()
    c1 = make_client(config=cfg)
    monkeypatch.setattr(svc_mod, "generate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    ev = make_event(seed=103, policy="metadata", n_det=1).event
    post_event(c1, ev)
    monkeypatch.undo()
    c2 = make_client(config=cfg)
    assert _report(c2, ev["event_id"])["status"] == "failed"


def test_default_knowledge_file_is_empty_and_valid():
    from server.config import DEFAULT_KNOWLEDGE_PATH

    kn = load_knowledge(DEFAULT_KNOWLEDGE_PATH)
    assert kn.entries == () and len(kn.sha256) == 64


def test_config_knowledge_path_is_used(make_client):
    c = make_client(knowledge_path=FIXTURES / "knowledge_synth.yaml")
    ev = copy.deepcopy(json.loads(VECTORS.read_text(encoding="utf-8"))["base"])
    assert post_event(c, ev).status_code == 201
    rep = _report(c, ev["event_id"])
    assert "SYN-01" in rep["revision"]["sections"]["causes"]
    assert rep["revision"]["knowledge_sha256"] == load_knowledge(
        FIXTURES / "knowledge_synth.yaml").sha256
