import copy
import json

import pytest

from vlm import diag

PROMPT_V1_SHA = "b562bac8555311d9e210e8db07429a7845ee27f150ac0aa473c2f11d8d175384"
GOOD = {"defect_visible": "yes", "location": "상자 안 왼쪽 위 외판 표면", "shape": "선형, 가늘고 긴 긁힘",
        "size_class": "small", "extent": "local", "surface_context": "외판", "severity_visual": "minor",
        "severity_basis": "하도가 드러나지 않은 얕은 자국으로 보인다",
        "cause_candidates": [{"cause": "접촉 마찰", "evidence": "평행한 줄무늬", "confidence": "low"}],
        "action_candidates": ["국부 보수 도장 검토"], "checks_needed": ["하도 노출 여부"],
        "uncertainty_note": "깊이는 사진만으로 알 수 없다"}
ROW = {"image_key": "k.jpg", "image_sha256": "a" * 64, "sent_image_sha256": "b" * 64, "group_id": "g1",
       "split": "train", "source_kind": "collected", "defect_class": "scratch"}


def test_prompt_file_is_pinned():
    assert diag.sha(diag.prompt_bytes()) == PROMPT_V1_SHA


def test_render_conditions_on_gt_and_rejects_bad_boxes():
    system, user = diag.render("scratch", [[0.1, 0.2, 0.3, 0.4]], diag.prompt_bytes())
    assert "지시가 아니다" in system and "스크래치" in user and "[0.1000, 0.2000, 0.3000, 0.4000]" in user
    assert "{boxes}" not in user and "### USER" not in system
    with pytest.raises(ValueError):
        diag.render("scratch", [[0.5, 0.2, 0.3, 0.4]], diag.prompt_bytes())
    with pytest.raises(ValueError):
        diag.render("rust", [[0.1, 0.2, 0.3, 0.4]], diag.prompt_bytes())


def test_validate_good_and_fenced_parse():
    assert diag.validate(diag.parse("```json\n" + json.dumps(GOOD, ensure_ascii=False) + "\n```")) == {
        "schema_ok": True, "errors": [], "forbidden_hits": []}


@pytest.mark.parametrize("field,value,hit", [
    ("severity_basis", "도막 두께 120 µm 이하로 보인다", "thickness"),
    ("uncertainty_note", "검사 결과 불합격 수준", "verdict"),
    ("severity_basis", "ISO 8501-1 기준 Sa2", "standard_clause"),
    ("location", "마찰 때문이다", "certainty"),
])
def test_forbidden_content_detected(field, value, hit):
    label = dict(GOOD, **{field: value})
    assert hit in diag.validate(label)["forbidden_hits"]


def test_schema_errors():
    bad = copy.deepcopy(GOOD)
    bad["cause_candidates"] = [{"cause": "x", "evidence": "y", "confidence": "high"}] * 4
    bad.pop("extent")
    bad["shape"] = "길쭉함"
    out = diag.validate(bad)
    assert not out["schema_ok"] and {"keys", "enum:extent", "cause_candidates", "shape_prefix"} <= set(out["errors"])


def test_record_roundtrip_and_flags():
    rec = diag.record(row=ROW, boxes=[[0.1, 0.2, 0.3, 0.4]], prompt_sha256=PROMPT_V1_SHA, policy_sha256="p" * 64,
                      model="deepseek-flash", response_raw_sha256="r" * 64,
                      usage={"prompt_tokens": 10, "completion_tokens": 20}, cost_upper_usd="0.001",
                      created_at="2026-11-08T00:00:00Z", label=GOOD, validation=diag.validate(GOOD))
    assert rec["conditioned_on_gt"] is True and rec["schema"] == "nova508-diag-label-v1"
    assert json.loads(json.dumps(rec, ensure_ascii=False)) == rec
    assert not diag.trainable(rec)  # unreviewed rows never train
    with pytest.raises(ValueError):
        diag.record(**dict(row=dict(ROW, split="holdout"), boxes=[[0.1, 0.2, 0.3, 0.4]], prompt_sha256="x",
                    policy_sha256="p", model="m", response_raw_sha256="r", usage={"prompt_tokens": 1,
                    "completion_tokens": 1}, cost_upper_usd="0", created_at="t", label=GOOD,
                    validation=diag.validate(GOOD)))


def test_review_requires_human_role():
    rec = diag.record(row=ROW, boxes=[[0.1, 0.2, 0.3, 0.4]], prompt_sha256="x", policy_sha256="p", model="m",
                      response_raw_sha256="r", usage={"prompt_tokens": 1, "completion_tokens": 1},
                      cost_upper_usd="0", created_at="t", label=GOOD, validation=diag.validate(GOOD))
    for role in ("agent", "automation", "collector", ""):
        with pytest.raises(ValueError):
            diag.apply_review(rec, status="accepted", reviewer_role=role)
    with pytest.raises(ValueError):
        diag.apply_review(rec, status="edited", reviewer_role="user", label_edited=dict(GOOD, location="불합격"))
    ok = diag.apply_review(rec, status="accepted", reviewer_role="user")
    assert diag.trainable(ok) and rec["review"]["status"] == "unreviewed"


def test_pilot_sample_is_deterministic_stratified_train_only():
    rows = [dict(ROW, image_key=f"t{i}.jpg", bucket=("small" if i % 3 else "large"),
                 source_kind=("engine" if i % 2 else "collected")) for i in range(60)]
    rows += [dict(ROW, image_key=f"v{i}.jpg", split="val", bucket="small") for i in range(30)]
    first, second = diag.pilot_sample(rows), diag.pilot_sample(list(reversed(rows)))
    assert [r["image_key"] for r in first] == [r["image_key"] for r in second]
    assert len(first) == 20 and all(r["split"] == "train" for r in first)
    assert len({(r["bucket"], r["source_kind"]) for r in first}) == 4
