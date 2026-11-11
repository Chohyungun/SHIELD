"""웹 화면(D-5) — 화면 × 상태(data-state), 폼 검토 흐름, 같은 출처 확인, 이스케이프, 외부 URL 0."""

from __future__ import annotations

import copy
import re
from pathlib import Path

import pytest
from sqlalchemy.exc import OperationalError
from srv_helpers import AUTH, ORIGIN, post_event, put_blob

from server.tools.synth_events import SYNTH_MODEL, make_event

WEBAPP = Path(__file__).resolve().parents[2] / "webapp"


def _state(html: str) -> str:
    m = re.search(r'<main[^>]*data-state="([a-z-]+)"', html)
    assert m, "main 요소에 data-state 가 없다"
    return m.group(1)


def _register_and_deploy(client, model=SYNTH_MODEL):
    client.post("/api/v1/models", headers=AUTH, json={
        "model_id": model["model_id"], "model_version": model["model_version"],
        "artifact_sha256": model["artifact_sha256"],
        "class_map_version": model["class_map_version"]})
    client.put("/api/v1/models/current", headers=AUTH, json={
        "model_id": model["model_id"], "model_version": model["model_version"],
        "artifact_sha256": model["artifact_sha256"], "set_by": "운영자"})


# ---- 목록 ----------------------------------------------------------------------

def test_list_empty_state(client):
    r = client.get("/")
    assert r.status_code == 200
    assert _state(r.text) == "empty"
    assert "수신된 검사 이벤트 없음" in r.text
    assert "server.tools.synth_events" in r.text  # 합성 이벤트 생성 명령 안내
    assert "합성 데이터" in r.text and "단일 서버 모사" in r.text
    assert "배포 모델 미지정" in r.text


def test_list_ready_and_filtered_empty(client):
    for i in range(3):
        post_event(client, make_event(seed=200, index=i, policy="metadata", n_det=i,
                                      hold=(i == 2)).event)
    r = client.get("/")
    assert _state(r.text) == "ready"
    assert r.text.count('class="event-row"') == 3
    assert "가상" in r.text and "보류" in r.text and "합성결함" in r.text
    r = client.get("/", params={"site_id": "silo-9"})
    assert _state(r.text) == "filtered-empty" and "필터 해제" in r.text


def test_list_pagination_link(client):
    for i in range(3):
        post_event(client, make_event(seed=201, index=i, policy="metadata", n_det=0).event)
    r = client.get("/", params={"limit": 2})
    assert r.text.count('class="event-row"') == 2
    assert "cursor=2" in r.text


def test_fragment_and_refresh_setting(make_client):
    c = make_client(list_refresh_seconds=0)
    post_event(c, make_event(seed=202, policy="metadata", n_det=1).event)
    r = c.get("/")
    assert 'data-refresh-seconds="0"' in r.text
    assert 'data-refresh-state="idle"' in r.text
    f = c.get("/fragments/events-table")
    assert f.status_code == 200 and 'id="events-table"' in f.text and "<html" not in f.text
    assert 'data-refresh-seconds="5"' in make_client().get("/").text


def test_header_shows_current_model_and_stale_badge(client):
    _register_and_deploy(client)
    post_event(client, make_event(seed=203, policy="metadata", n_det=1).event)
    r = client.get("/")
    assert "현재 배포 모델" in r.text and "0.0.0-rand" in r.text
    assert "현재 모델" in r.text
    newer = {**SYNTH_MODEL, "model_version": "0.0.1",
             "artifact_sha256": "a" * 64}
    _register_and_deploy(client, newer)
    r = client.get("/")
    assert "이전 모델" in r.text and "0.0.1" in r.text


def test_db_error_page_503(client, monkeypatch):
    from webapp import pages

    def broken(*a, **k):
        raise OperationalError("SELECT", {}, Exception("database is locked"))

    monkeypatch.setattr(pages.queries, "list_events", broken)
    r = client.get("/")
    assert r.status_code == 503 and _state(r.text) == "error"
    assert "Traceback" not in r.text and "database is locked" not in r.text


# ---- 상세 ----------------------------------------------------------------------

def test_detail_metadata_not_sent(client):
    ev = make_event(seed=210, policy="metadata", n_det=2).event
    post_event(client, ev)
    r = client.get(f"/events/{ev['event_id']}")
    assert r.status_code == 200 and _state(r.text) == "ready"
    assert 'data-image-state="not-sent"' in r.text and "이미지 미전송" in r.text
    assert "촬영(폰 시계)" in r.text and "수신(서버 시계, UTC)" in r.text
    assert r.text.count('class="det-row"') == 2


def test_detail_full_pending_then_svg(client):
    se = make_event(seed=211, policy="full", n_det=2)
    post_event(client, se.event)
    r = client.get(f"/events/{se.event['event_id']}")
    assert 'data-image-state="pending"' in r.text and "이미지 수신 대기" in r.text
    for sha, (data, ctype) in se.blobs.items():
        put_blob(client, sha, data, content_type=ctype)
    r = client.get(f"/events/{se.event['event_id']}")
    assert 'data-image-state="full"' in r.text
    assert f"/api/v1/blobs/{se.event['image']['sha256']}" in r.text
    assert r.text.count('class="bbox"') == 2


def test_detail_roi_thumbnails(client):
    se = make_event(seed=212, policy="roi", n_det=2)
    post_event(client, se.event)
    first = next(iter(se.blobs.items()))
    put_blob(client, first[0], first[1][0], content_type=first[1][1])
    r = client.get(f"/events/{se.event['event_id']}")
    assert 'data-image-state="roi"' in r.text
    assert r.text.count('class="roi-thumb"') == 1 and r.text.count('class="roi-pending"') == 1


def test_detail_404(client):
    r = client.get("/events/00000000-0000-4000-8000-000000000000")
    assert r.status_code == 404 and _state(r.text) == "error"


def test_detail_escapes_text(client):
    ev = copy.deepcopy(make_event(seed=213, policy="metadata", n_det=0).event)
    ev["model"]["model_version"] = "<script>alert(1)</script>"
    assert post_event(client, ev).status_code == 201
    r = client.get(f"/events/{ev['event_id']}")
    assert "<script>alert(1)</script>" not in r.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in r.text
    r = client.get("/")
    assert "<script>alert(1)</script>" not in r.text


# ---- 보고서 검토 · 이력 ---------------------------------------------------------

def _posted(client, seed=220, **kw):
    ev = make_event(seed=seed, policy="metadata", n_det=1, **kw).event
    post_event(client, ev)
    return ev


def test_report_page_ready_with_forms(client):
    ev = _posted(client)
    r = client.get(f"/events/{ev['event_id']}/report")
    assert r.status_code == 200 and _state(r.text) == "ready"
    for title in ("1. 관찰 결과", "2. 가능한 원인", "3. 추가 확인", "4. 근거 있는 조치 후보"):
        assert title in r.text
    assert 'href="?mode=edit"' in r.text
    assert 'name="base_revision" value="1"' in client.get(f"/events/{ev['event_id']}/report?mode=edit").text
    assert "초안" in r.text and 'href="?mode=review"' in r.text
    review = client.get(f"/events/{ev['event_id']}/report?mode=review").text
    assert "승인" in review and "재촬영 요청" in review


def test_report_page_pending_is_loading(client):
    client.app.state.services.ingest.on_stored = lambda event_id: None
    ev = _posted(client, seed=221)
    r = client.get(f"/events/{ev['event_id']}/report")
    assert _state(r.text) == "loading" and "생성 대기" in r.text


def test_report_page_failed_offers_regenerate(client, monkeypatch):
    import server.report.service as svc_mod

    monkeypatch.setattr(svc_mod, "generate", lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("injected")))
    ev = _posted(client, seed=222)
    monkeypatch.undo()
    r = client.get(f"/events/{ev['event_id']}/report")
    assert _state(r.text) == "error" and "다시 생성" in r.text
    rid = client.get(f"/api/v1/events/{ev['event_id']}/report").json()["report_id"]
    r = client.post(f"/events/{ev['event_id']}/report/regenerate", headers=ORIGIN,
                    follow_redirects=False)
    assert r.status_code == 303
    assert client.get(f"/api/v1/reports/{rid}/revisions").json()["head_revision"] == 1


def _form_edit(client, ev, **fields):
    rep = client.get(f"/api/v1/events/{ev['event_id']}/report").json()
    data = {"base_revision": str(rep["head_revision"]), "editor": "검토자B", "note": "보완",
            **{f"section_{k}": v for k, v in rep["revision"]["sections"].items()}}
    data.update(fields)
    return client.post(f"/events/{ev['event_id']}/report/edit", data=data, headers=ORIGIN,
                       follow_redirects=False)


def test_form_edit_review_and_history(client):
    ev = _posted(client, seed=223)
    r = _form_edit(client, ev, section_checks="- 검사자 육안 확인 완료(현장)")
    assert r.status_code == 303 and r.headers["location"].endswith("/report")
    page = client.get(f"/events/{ev['event_id']}/report").text
    assert "검사자 육안 확인 완료(현장)" in page and "판 2" in page
    rid = client.get(f"/api/v1/events/{ev['event_id']}/report").json()["report_id"]
    hist = client.get(f"/reports/{rid}/history")
    assert _state(hist.text) == "ready"
    assert 'class="diff-add"' in hist.text and "검사자 육안 확인 완료(현장)" in hist.text
    r = client.post(f"/events/{ev['event_id']}/report/review", headers=ORIGIN,
                    data={"action": "approve", "reviewer": "검토자B", "note": "확인 완료",
                          "revision": "2", "review_duration_ms": "3100"},
                    follow_redirects=False)
    assert r.status_code == 303
    page = client.get(f"/events/{ev['event_id']}/report").text
    assert "승인됨" in page and 'name="section_checks"' not in page  # 승인 뒤 수정 폼 없음
    hist = client.get(f"/reports/{rid}/history").text
    assert "approve" in hist and "3100" in hist


def test_form_edit_errors(client):
    ev = _posted(client, seed=224)
    r = _form_edit(client, ev)  # 바뀐 절 없음
    assert r.status_code == 422 and "바뀐 절이 없다" in r.text
    r = _form_edit(client, ev, section_checks="x", note=" ")
    assert r.status_code == 422
    assert _form_edit(client, ev, section_checks="a").status_code == 303
    r = _form_edit(client, ev, section_checks="b", base_revision="1")
    assert r.status_code == 409 and "최신판" in r.text


def test_form_post_requires_same_origin(client):
    ev = _posted(client, seed=225)
    r = client.post(f"/events/{ev['event_id']}/report/review",
                    data={"action": "approve", "reviewer": "r", "note": "n", "revision": "1"},
                    follow_redirects=False)
    assert r.status_code == 403
    r = client.post(f"/events/{ev['event_id']}/report/review",
                    headers={"Origin": "http://evil.example"},
                    data={"action": "approve", "reviewer": "r", "note": "n", "revision": "1"},
                    follow_redirects=False)
    assert r.status_code == 403


def test_form_review_of_unseen_revision_409(client):
    """1024d I1: 1판 화면의 승인 폼은 그 사이 2판이 생기면 409 + "새 판 있음" 안내."""
    ev = _posted(client, seed=227)
    page = client.get(f"/events/{ev['event_id']}/report?mode=review").text
    assert 'name="revision" value="1"' in page
    rid = client.get(f"/api/v1/events/{ev['event_id']}/report").json()["report_id"]
    client.post(f"/api/v1/reports/{rid}/revisions", headers=AUTH, json={
        "base_revision": 1, "sections": {"actions": "다른 검토자"}, "editor": "B", "note": "2판"})
    r = client.post(f"/events/{ev['event_id']}/report/review", headers=ORIGIN,
                    data={"action": "approve", "reviewer": "A", "note": "1판 보고 승인",
                          "revision": "1"}, follow_redirects=False)
    assert r.status_code == 409 and "새 판" in r.text
    assert client.get(f"/api/v1/reports/{rid}/revisions").json()["status"] == "draft"
    r = client.post(f"/events/{ev['event_id']}/report/review", headers=ORIGIN,
                    data={"action": "approve", "reviewer": "A", "note": "n"},
                    follow_redirects=False)
    assert r.status_code == 422  # 판 번호 없는 폼은 받지 않는다


def test_history_empty_state(client):
    ev = _posted(client, seed=226)
    rid = client.get(f"/api/v1/events/{ev['event_id']}/report").json()["report_id"]
    r = client.get(f"/reports/{rid}/history")
    assert _state(r.text) == "empty" and "수정 이력 없음 — 자동 생성 1판" in r.text
    assert client.get("/reports/9999/history").status_code == 404


def test_report_404(client):
    r = client.get("/events/00000000-0000-4000-8000-000000000000/report")
    assert r.status_code == 404 and _state(r.text) == "error"


# ---- 모델 · 운영 ----------------------------------------------------------------

def test_models_page_states(client):
    r = client.get("/models")
    assert _state(r.text) == "empty" and "등록 모델 없음" in r.text
    _register_and_deploy(client)
    r = client.get("/models")
    assert _state(r.text) == "ready" and "운영자" in r.text and "0.0.0-rand" in r.text


def test_ops_page_lists_conflicts(client):
    ev = make_event(seed=230, policy="metadata", n_det=1).event
    post_event(client, ev)
    changed = copy.deepcopy(ev)
    changed["capture"]["zone_id"] = "B99-Z99"
    assert post_event(client, changed).status_code == 409
    r = client.get("/ops")
    assert r.status_code == 200 and _state(r.text) == "ready"
    assert ev["event_id"] in r.text and "동기화 충돌" in r.text
    assert "sync_conflict" in r.text  # D-3: 충돌 알림(dry-run)


# ---- 공통 ----------------------------------------------------------------------

def test_static_assets_and_security_headers(client):
    assert client.get("/static/app.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    r = client.get("/")
    csp = r.headers.get("content-security-policy", "")
    assert "default-src 'self'" in csp and "script-src 'self'" in csp
    assert r.headers.get("x-content-type-options") == "nosniff"
    assert '<html lang="ko">' in r.text


@pytest.mark.parametrize("path", sorted(p for p in WEBAPP.rglob("*") if p.is_file()
                                        and p.suffix in {".html", ".css", ".js"}))
def test_no_external_urls_in_webapp(path):
    """CDN · 외부 폰트 등 외부 호출 0(1단계 규칙)."""
    text = path.read_text(encoding="utf-8")
    assert not re.search(r"https?://", text), path


def test_refresh_target_exists_in_empty_states(client):
    """1024d I2: 빈 목록 · 필터 결과 없음에도 갱신 대상(#events-table) 이 있어야 새 이벤트가 보인다."""
    r = client.get("/")
    assert _state(r.text) == "empty"
    assert 'id="events-table"' in r.text and 'data-list-state="empty"' in r.text
    f = client.get("/fragments/events-table")
    assert 'id="events-table"' in f.text and 'data-list-state="empty"' in f.text
    post_event(client, make_event(seed=240, policy="metadata", n_det=1).event)
    f = client.get("/fragments/events-table")  # 다음 자동 갱신 · 지금 갱신이 받는 조각
    assert 'data-list-state="ready"' in f.text and f.text.count('class="event-row"') == 1
    r = client.get("/", params={"site_id": "silo-9"})
    assert _state(r.text) == "filtered-empty" and 'id="events-table"' in r.text
    f = client.get("/fragments/events-table", params={"site_id": "silo-9"})
    assert 'data-list-state="filtered-empty"' in f.text


def test_refresh_js_run_condition():
    """JS 실행 조건(브라우저 없이 정적 확인): 갱신은 #events-table 이 있으면 요청을 보내고,
    받은 조각의 data-list-state 로 main 의 data-state 를 바꾼다."""
    js = (WEBAPP / "static" / "app.js").read_text(encoding="utf-8")
    assert 'getElementById("events-table")' in js
    assert 'getAttribute("data-list-state")' in js and 'setAttribute("data-state"' in js


def test_report_readable_view_preserves_stored_revision(client):
    ev = _posted(client, seed=241)
    url = f"/api/v1/events/{ev['event_id']}/report"
    original = client.get(url).json()
    page = client.get(f"/events/{ev['event_id']}/report").text
    assert "원인 미확인(근거 자료 없음)" in page
    assert 'href="?mode=edit"' in page and "원문·검증 정보" in page
    assert client.get(url).json() == original


def test_report_markdown_content_cannot_create_active_html(client):
    ev = _posted(client, seed=242)
    attack = '<img src="https://example.org/private" onerror="alert(1)">'
    content = f"| 확인 항목 | 기록 |\n|---|---|\n| 촬영 | {attack} |\n\n[외부 링크](https://example.org/private)"
    assert _form_edit(client, ev, section_checks=content).status_code == 303
    page = client.get(f"/events/{ev['event_id']}/report").text
    assert attack not in page and "&lt;img" in page
    assert 'href="https://example.org/private"' not in page
    assert client.get(f"/api/v1/events/{ev['event_id']}/report").json()["revision"]["sections"]["checks"].strip() == content


def test_report_task_modes_keep_reading_and_submission_separate(client):
    ev = _posted(client, seed=243)
    path = f"/events/{ev['event_id']}/report"
    read = client.get(path).text
    assert 'name="reviewer"' not in read and 'name="section_checks"' not in read
    edit = client.get(path + '?mode=edit').text
    assert 'contenteditable="true"' in edit and 'name="base_revision" value="1"' in edit
    assert 'name="reviewer"' not in edit
    review = client.get(path + '?mode=review').text
    assert 'type="radio" name="action" value="approve"' in review
    assert 'name="revision" value="1"' in review and 'name="section_checks"' not in review
    evidence = client.get(path + '?mode=evidence').text
    assert 'data-image-state="not-sent"' in evidence and 'name="action"' not in evidence
    assert client.get(path + '?mode=invalid').status_code == 200


def test_editing_checks_keeps_model_observations_readable(client):
    ev = _posted(client, seed=244)
    assert _form_edit(client, ev, section_checks='- 촬영 원본 대조(검토 메모)').status_code == 303
    page = client.get(f"/events/{ev['event_id']}/report").text
    assert '사진·개별 검출 위치 보기' in page
    assert '원인 미확인(근거 자료 없음)' in page
    assert '촬영 원본 대조(검토 메모)' in page
    assert _form_edit(client, ev, section_observations='수동 검토: 검출 내용을 직접 수정함').status_code == 303
    page = client.get(f"/events/{ev['event_id']}/report").text
    assert '수동 검토: 검출 내용을 직접 수정함' in page


def test_report_keeps_manual_changes_inside_class_name(client):
    ev = _posted(client, seed=245)
    before = client.get(f"/api/v1/events/{ev['event_id']}/report").json()["revision"]["sections"]["observations"]
    edited = before.replace('합성결함', '합성 결함')
    assert _form_edit(client, ev, section_observations=edited).status_code == 303
    page = client.get(f"/events/{ev['event_id']}/report").text
    main_document = page.split('aria-label="검사 보고서 본문"', 1)[1].split('</article>', 1)[0]
    assert '합성 결함' in main_document
    assert '사진·개별 검출 위치 보기' not in main_document


def test_report_keeps_pipe_inside_table_cell(client):
    ev = _posted(client, seed=246)
    content = '| 항목 | 기록 |\n|---|---|\n| 구역 | A\\|B |'
    assert _form_edit(client, ev, section_checks=content).status_code == 303
    page = client.get(f"/events/{ev['event_id']}/report").text
    assert '<td>A|B</td>' in page


def test_report_display_preserves_cited_source_text():
    from webapp.report_view import polish

    text = '- 후보: 같은 구역을 다른 각도에서 다시 촬영할지 검토 (출처 SYN-01 p.3 · 적용 범위 합성)'
    assert polish(text) == text


def test_report_evidence_pairs_detections_with_original_boxes(client):
    sample = make_event(seed=250, policy="full", n_det=3)
    post_event(client, sample.event)
    for sha, (data, kind) in sample.blobs.items():
        put_blob(client, sha, data, content_type=kind)
    path = f"/events/{sample.event['event_id']}/report"
    before = client.get(f"/api/v1/events/{sample.event['event_id']}/report").json()
    page = client.get(path + "?mode=evidence").text
    for i in range(3):
        assert f'data-detection-index="{i}"' in page
        assert page.count(f'data-bbox-index="{i}"') == 2
    assert 'data-reset-image' in page and 'data-image-view="original"' in page
    assert 'data-gradcam-panel hidden' in page and "Grad-CAM 자료 없음" in page
    assert client.get(f"/api/v1/events/{sample.event['event_id']}/report").json() == before


def test_report_analysis_uses_saved_facts_and_keeps_sources_after_kb_change(make_client):
    from dataclasses import replace

    c = make_client(knowledge_path=Path(__file__).parent / 'fixtures/knowledge_synth.yaml')
    ev = make_event(seed=251, policy='metadata', n_det=2).event
    for d in ev['detections']:
        d.update(class_index=3, category_id=9003)
    post_event(c, ev)
    path = f"/events/{ev['event_id']}/report?mode=analysis"
    # Current knowledge can change after creation. The report must show the frozen evidence.
    c.app.state.services.knowledge = replace(c.app.state.services.knowledge, entries=())
    assert _form_edit(c, ev, section_causes='작성자 검토: 원인 추가 확인 필요').status_code == 303
    page = c.get(path).text
    assert '합성결함3 2건.' in page
    assert 'SYN-01 p.3' in page and 'SYN-02 p.7' in page
    assert '합성 참고 항목' in page and '현재 판의 작성자 검토 내용 보기' in page
    assert '기준 0.250' in page
    for d in ev['detections']:
        assert f"{d['score']:.3f}" in page
    assert c.get(f"/events/{ev['event_id']}/report").status_code == 200


def test_edit_validation_retains_input_and_stale_revision(client):
    ev = _posted(client, seed=252)
    content = '<script>alert("preserved")</script>\n- 육안 대조 기록'
    response = _form_edit(client, ev, section_checks=content, note='')
    assert response.status_code == 422 and 'mode-edit' in response.text
    assert '&lt;script&gt;' in response.text and '<script>alert(' not in response.text
    assert '육안 대조 기록' in response.text and 'value="검토자B"' in response.text
    assert _form_edit(client, ev, section_checks='다른 사람이 먼저 저장').status_code == 303
    response = _form_edit(client, ev, section_checks='내 수정 내용', base_revision='1')
    assert response.status_code == 409 and '내 수정 내용' in response.text
    assert 'name="base_revision" value="1"' in response.text  # no silent rebase
    assert '최신 보고서 확인' in response.text


def test_review_validation_retains_decision_without_approving_latest_revision(client):
    ev = _posted(client, seed=253)
    assert _form_edit(client, ev, section_checks='2판').status_code == 303
    response = client.post(f"/events/{ev['event_id']}/report/review", headers=ORIGIN,
                           data={'action':'approve', 'reviewer':'확인자', 'note':'1판 검토 메모',
                                 'revision':'1'}, follow_redirects=False)
    assert response.status_code == 409 and 'mode-review' in response.text
    assert 'name="revision" value="1"' in response.text
    assert 'value="확인자"' in response.text and '1판 검토 메모' in response.text
    assert 'value="approve" required checked' in response.text
    assert client.get(f"/api/v1/events/{ev['event_id']}/report").json()['status'] == 'draft'


@pytest.mark.parametrize('hold', [False, True])
def test_analysis_with_no_detections_does_not_imply_safe_condition(client, hold):
    ev = make_event(seed=254, policy='metadata', n_det=0, hold=hold).event
    post_event(client, ev)
    page = client.get(f"/events/{ev['event_id']}/report?mode=analysis")
    assert page.status_code == 200
    assert '검출이 없어 분포를 표시하지 않습니다.' in page.text
    assert '안전 판정' not in page.text and '정상 판정' not in page.text
