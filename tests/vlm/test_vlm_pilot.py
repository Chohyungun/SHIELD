"""V pilot (072d selection smoke 20 + 072c diagnostic pilot 20): zero-cost tests.

No network, no key, no real data. Pinned legacy modules are replaced by small fakes here;
``test_pilot_policies_with_pinned_code`` exercises the real pinned policy code in a subprocess
when the untracked local config is present.
"""
import ast
import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from vlm import diag, notebook_build, pilot
from vlm.ledger import Budget, Chain, replay

ROOT = Path(__file__).resolve().parents[2]
KEY = "sk-TESTKEY-0123456789abcdef"
SHA = lambda i: f"{i:064x}"


# ---------------------------------------------------------------- caps and cells
def test_caps_literal_matches_module_and_covers_reservations():
    assert ast.literal_eval(notebook_build.PILOT_CAPS_LITERAL) == pilot.CAPS
    caps = pilot.caps()
    assert 20 * pilot.SELECT_RESERVE + 20 * pilot.DIAG_RESERVE == Decimal("0.442368") <= Decimal(caps["pilot_usd"])
    assert pilot.SELECT_RESERVE == (8192 * Decimal("0.30") + 6144 * Decimal("1.20")) / 1_000_000
    assert pilot.DIAG_RESERVE == (8192 * Decimal("0.30") + 8192 * Decimal("1.20")) / 1_000_000


def test_pilot_cells_compile_and_keep_the_key_out(tmp_path):
    result = notebook_build.build_pilot(tmp_path, "V-20261108")
    prep = (tmp_path / result["prep"]["name"]).read_text()
    paid = (tmp_path / result["paid"]["name"]).read_text()
    for body in (prep, paid):
        compile(body, "cell", "exec")
        assert notebook_build.PILOT_CAPS_LITERAL in body
        for banned in ("sk-", "rclone", "files().create", "upload/drive", ".post(", "requests.post"):
            assert banned not in body
    assert "getpass" not in prep and "run_pilot" not in prep and "prepare()" in prep
    assert "getpass.getpass(" in paid and "GetPassWarning" in paid and "del _key" in paid
    assert "prepare()" not in paid and "print(_key" not in paid
    assert "'paid_calls'] <= 40" in paid and "<= Decimal('0.45')" in paid
    assert notebook_build.ANNOTATIONS["sha256"] in prep
    with __import__("zipfile").ZipFile(tmp_path / result["support"]["name"]) as z:
        assert "vlm/pilot.py" in z.namelist()
    assert notebook_build.build_pilot(tmp_path / "again", "V-20261108") == result  # deterministic


# ---------------------------------------------------------------- mount writer
def test_mount_folder_is_create_only(tmp_path):
    folder = pilot.MountFolder.new(tmp_path, "072c-diag-x")
    with pytest.raises(FileExistsError):
        pilot.MountFolder.new(tmp_path, "072c-diag-x")
    receipt = folder.create("a.json", b"{}")
    assert receipt["bytes"] == 2
    with pytest.raises(FileExistsError):
        folder.create("a.json", b"[]")
    assert (folder.path / "a.json").read_bytes() == b"{}"
    with pytest.raises(RuntimeError):
        folder.create("../escape.json", b"{}")


# ---------------------------------------------------------------- ledger accounting
def _budget(legacy="12.0885831", stop="12.5385831"):
    events = []
    chain = Chain("diag", "072c", pilot.DIAG_RESERVE, lambda name, body: events.append(name))
    return Budget(legacy_upper=Decimal(legacy), stop=Decimal(stop), ceiling=Decimal(50), chains={"diag": chain}), chain


def test_ledger_releases_known_cost_and_adds_excess_over_reservation():
    budget, chain = _budget()
    r1 = budget.reserve("diag", SHA(1))
    budget.settle("diag", r1, {"status": "incomplete", "observed_cost_upper_usd": "0.004"})
    r2 = budget.reserve("diag", SHA(2))
    budget.settle("diag", r2, {"status": "over_reservation_halt", "observed_cost_upper_usd": "0.02"})
    r3 = budget.reserve("diag", SHA(3))
    budget.settle("diag", r3, {"status": "uncertain_no_retry"})
    assert chain.state().upper == Decimal("0.004") + Decimal("0.02") + pilot.DIAG_RESERVE
    with pytest.raises(RuntimeError):
        r4 = budget.reserve("diag", SHA(4))
        budget.settle("diag", r4, {"status": "over_reservation_halt", "observed_cost_upper_usd": "0.001"})


def test_budget_stop_blocks_reservation_beyond_pilot_cap():
    budget, _chain = _budget(stop=str(Decimal("12.0885831") + 2 * pilot.DIAG_RESERVE))
    assert budget.reserve("diag", SHA(1)) is not None
    assert budget.reserve("diag", SHA(2)) is not None
    assert budget.reserve("diag", SHA(3)) is None and budget.stopped


# ---------------------------------------------------------------- diag helpers
def test_boxes_from_annotations_normalizes_label_frame():
    boxes = diag.boxes_from_annotations([{"bbox_xywh": [302.4, 403.2, 604.8, 806.4]}], 3024, 4032)
    assert boxes == [pytest.approx([0.1, 0.1, 0.3, 0.3])]
    with pytest.raises(ValueError):
        diag.boxes_from_annotations([{"bbox_xywh": [0, 0, 4032, 100]}], 3024, 4032)  # rotated frame
    with pytest.raises(ValueError):
        diag.boxes_from_annotations([], 3024, 4032)


def _label(**override):
    label = {"defect_visible": "yes", "location": "중앙 하단", "shape": "선형 긁힘", "size_class": "medium",
             "extent": "local", "surface_context": "평판 도장면", "severity_visual": "moderate",
             "severity_basis": "길이가 길고 바탕이 드러남", "cause_candidates": [], "action_candidates": [],
             "checks_needed": [], "uncertainty_note": "조명 반사"}
    label.update(override)
    return label


def _policy():
    return {"sha256": "p" * 64, "input_cap": 8192, "output_cap": 8192, "input_price_per_million": "0.30",
            "output_price_per_million": "1.20", "reserve_usd": str(pilot.DIAG_RESERVE),
            "response_models": pilot.RESPONSE_MODELS}


def _response(content, prompt=3000, completion=2000, finish="stop", model="deepseek-flash"):
    return {"model": model, "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
            "choices": [{"finish_reason": finish, "message": {"content": content}}]}


def test_diag_outcome_statuses():
    ok_label = _label()
    assert diag.validate(ok_label)["schema_ok"], diag.validate(ok_label)
    out = lambda r: diag.diag_outcome(r, image_sha256=SHA(1), sent_image_sha256=SHA(2), policy=_policy())
    good = out(_response(json.dumps(ok_label, ensure_ascii=False)))
    assert good["status"] == "labeled" and good["observed_cost_upper_usd"] == str(
        (3000 * Decimal("0.30") + 2000 * Decimal("1.20")) / 1_000_000)
    assert out(_response("not json"))["status"] == "validation_failed"
    cut = out(_response("{", finish="length"))
    assert cut["status"] == "incomplete" and cut["error_category"] == "output_truncated"
    over = out(_response("{}", prompt=9000, completion=9000))
    assert over["status"] == "over_reservation_halt" and over["halt_campaign"]
    assert Decimal(over["observed_cost_upper_usd"]) > pilot.DIAG_RESERVE
    assert out(_response("{}", completion=0))["status"] == "uncertain_no_retry"
    assert out(_response("{}", model="other"))["halt_campaign"]
    missing = out({"choices": []})
    assert missing["status"] == "uncertain_no_retry" and "observed_cost_upper_usd" not in missing


def test_diag_payload_swaps_only_prompt_model_and_cap():
    base = {"model": "x", "reasoning_effort": "max", "response_format": {"type": "json_object"}, "max_tokens": 6144,
            "messages": [{"role": "system", "content": "OLD"},
                         {"role": "user", "content": [{"type": "text", "text": "OLDQ"},
                                                      {"type": "image_url", "image_url": {"url": "data:..."}}]}]}
    payload = diag.diag_payload(base, "SYS", "USER", "deepseek-flash")
    assert payload["messages"][0]["content"] == "SYS" and payload["messages"][1]["content"][0]["text"] == "USER"
    assert payload["messages"][1]["content"][1] == base["messages"][1]["content"][1]
    assert payload["max_tokens"] == 8192 and base["max_tokens"] == 6144


# ---------------------------------------------------------------- end-to-end with fakes
class FakeMixed:
    class resume:
        @staticmethod
        def digest(value):
            return "d" * 64

    @staticmethod
    def validate_policy(policy):
        assert policy["sha256"]

    @staticmethod
    def _payload(policy, jpeg):
        return {"model": "deepseek-flash", "reasoning_effort": "max", "response_format": {"type": "json_object"},
                "max_tokens": 6144, "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": [
                    {"type": "text", "text": "Q"}, {"type": "image_url", "image_url": {"url": "data:" + jpeg.hex()}}]}]}

    @staticmethod
    def _outcome(response, intent):
        result = {"image_sha256": intent["image_sha256"], "status": "uncertain_no_retry"}
        if response and response.get("finish_reason") == "length":
            usage = response["usage"]
            cost = (Decimal(usage["prompt_tokens"]) * Decimal("0.30")
                    + Decimal(usage["completion_tokens"]) * Decimal("1.20")) / 1_000_000
            result.update(status="incomplete_no_retry", error_category="output_truncated", usage=dict(usage),
                          observed_cost_upper_usd=str(cost), finish_reason="length")
        elif response:
            usage = response["usage"]
            cost = (Decimal(usage["prompt_tokens"]) * Decimal("0.30")
                    + Decimal(usage["completion_tokens"]) * Decimal("1.20")) / 1_000_000
            result.update(status="judged", usage=dict(usage), observed_cost_upper_usd=str(cost),
                          decision={"decision": "accept"})
        return result


class FakeRunner:
    @staticmethod
    def verify_sealed(document):
        assert document["sha256"]
        return document

    @staticmethod
    def prepare_jpeg(original, digest):
        return b"JPEG" + original

    @staticmethod
    def cost(policy, prompt_tokens, completion_tokens):
        return (Decimal(prompt_tokens) * Decimal("0.30") + Decimal(completion_tokens) * Decimal("1.20")) / 1_000_000


class FakeRestore:
    snapshot = {"files": 1421}

    @classmethod
    def _snapshot(cls, session):
        return dict(cls.snapshot)


def _prepared(tmp_path, transport, n_select=20, n_diag=20, frame=(4, 2)):
    out_parent = tmp_path / "V-20261108"
    out_parent.mkdir()
    lines = []
    run = pilot.PilotRun(None, {"colab_vlm_dir": str(out_parent)}, workdir=tmp_path, transport=transport,
                         echo=lambda line: lines.append(line), watchdog_seconds=3600,
                         modules={"deepseek_visual_mixed_7000": FakeMixed, "deepseek_visual_resume_runner": FakeRunner,
                                  "cold_restore_visual": FakeRestore})
    rows = [{"image_key": f"302_12_{i:04d}.jpg", "image_sha256": SHA(100 + i), "split": "train", "group_id": f"g{i}",
             "source_kind": "collected", "defect_class": "scratch", "bucket": "s1"} for i in range(max(n_select, n_diag))]
    run.select_rows = rows[:n_select]
    run.diag_rows = [dict(r, boxes=[[0.1, 0.1, 0.3, 0.3]], label_width=frame[0], label_height=frame[1])
                     for r in rows[:n_diag]]
    run.prior_reserved = {SHA(1)}
    run.legacy_upper = Decimal("12.0885831")
    run.old_snapshot = FakeRestore._snapshot(None)
    run.report.update(prep_sha256="e" * 64, pilot_lists={"fixture": 1, "sha256": pilot.sha(pilot.enc({"fixture": 1}))},
                      postcheck={"old_snapshot_sha256": "a" * 64})
    run.load_original = lambda row: row["image_sha256"].encode()
    run.prepared = run.dedup_done = True
    return run, lines, out_parent


def _evidence(when):
    return {"price_evidence": {"url": pilot.PRICE_URL, "checked_at": when, "input_price_per_million": "0.30",
                               "output_price_per_million": "1.20", "reservation_basis": "peak_no_cache_discount",
                               "page_sha256": "p" + when},
            "model_evidence": {"model": pilot.MODEL, "checked_at": when, "available": True, "sha256": "m" + when,
                               "image_input_confirmed": True, "max_effort_confirmed": True}}


def _policies(when="2026-11-08T23:22:00+00:00", tag="s"):
    scratch = {"sha256": tag * 64, "run_id": "NOVA508-072d-scratch-" + when[:10], "model": pilot.MODEL,
               "output_cap": 6144, "input_cap": 8192, **_evidence(when)}
    return {"scratch": scratch, "diag": dict(_policy(), sha256=("q" if tag == "s" else "r") * 64,
                                             run_id="NOVA508-072c-diag-" + when[:10],
                                             prompt_sha256=diag.sha(diag.prompt_bytes()), **_evidence(when))}


@pytest.fixture
def tiny_jpeg(monkeypatch):
    """Frame check uses PIL on the prepared JPEG; give it a real 4x2 image."""
    import io

    from PIL import Image
    buffer = io.BytesIO()
    Image.new("RGB", (4, 2)).save(buffer, format="JPEG")
    monkeypatch.setattr(FakeRunner, "prepare_jpeg", staticmethod(lambda original, digest: buffer.getvalue()))


def _all_text(tmp_path, lines):
    blobs = [p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()]
    return b"\n".join(blobs).decode("utf-8", "replace") + "\n".join(lines)


def test_end_to_end_pilot_40_calls_caps_ledger_and_no_key(tmp_path, tiny_jpeg):
    calls = []

    def transport(key, payload):
        assert key == KEY
        calls.append(payload)
        if len(calls) <= 20:
            return {"model": "deepseek-flash", "usage": {"prompt_tokens": 3000, "completion_tokens": 1500}}
        return _response(json.dumps(_label(), ensure_ascii=False), completion=2500)

    run, lines, out_parent = _prepared(tmp_path, transport)
    summary = run.run_pilot(KEY, policy_fetcher=_policies)
    assert len(calls) == 40 and run.report["paid_calls"] == 40 and run._key is None
    s = run.report["pilot_summary"]
    assert s["select_calls"] == 20 and s["diag_calls"] == 20 and s["diag_status"] == {"labeled": 20}
    assert s["pending_reservations"] == 0 and Decimal(s["pilot_spent_upper_usd"]) <= Decimal("0.45")
    assert calls[20]["max_tokens"] == 8192 and "{boxes}" not in calls[20]["messages"][1]["content"][0]["text"]
    folders = sorted(p.name for p in out_parent.iterdir())
    assert folders[0].startswith("072c-diag-") and folders[1].startswith("072d-select-")
    diag_dir = out_parent / folders[0]
    records = [json.loads(x) for x in (diag_dir / "diag-pilot-v1.jsonl").read_text().splitlines()]
    assert len(records) == 20 and all(r["conditioned_on_gt"] and r["review"]["status"] == "unreviewed"
                                      for r in records)
    assert len(list(diag_dir.glob("response-*.json"))) == 20
    events = [json.loads(p.read_bytes()) for p in sorted((out_parent / folders[1]).glob("ledger-*"))]
    assert len(events) == 41 and replay(events, chain="select", campaign="072d", reserve=pilot.SELECT_RESERVE)
    assert KEY not in _all_text(tmp_path, lines) and KEY not in summary
    assert any('"event": "watchdog"' in line or '"event": "call"' in line for line in lines)
    with pytest.raises(RuntimeError, match="already ran"):
        run.run_pilot(KEY, policy_fetcher=_policies)


def test_transport_error_with_key_stops_without_retry_or_leak(tmp_path, tiny_jpeg):
    calls = []

    def transport(key, payload):
        calls.append(1)
        raise ConnectionError("failed for Authorization: Bearer " + key)

    run, lines, _out_parent = _prepared(tmp_path, transport)
    with pytest.raises(RuntimeError, match="select_smoke"):
        run.run_pilot(KEY, policy_fetcher=_policies)
    assert len(calls) == 1
    s = run.report["pilot_summary"]
    assert s["select_status"] == {"uncertain_no_retry": 1}
    assert Decimal(s["pilot_spent_upper_usd"]) == pilot.SELECT_RESERVE  # full reservation retained
    assert run.report["phases"]["select_smoke"]["status"] == "error"
    assert KEY not in _all_text(tmp_path, lines)


def test_call_caps_and_preconditions(tmp_path, tiny_jpeg):
    run, _lines, _out = _prepared(tmp_path, lambda k, p: {"model": "deepseek-flash",
                                                           "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
                                  n_select=21)
    with pytest.raises(RuntimeError, match="select_smoke"):
        run.run_pilot(KEY, policy_fetcher=_policies)
    assert run.report["paid_calls"] == 20
    fresh = pilot.PilotRun(None, {}, workdir=tmp_path, echo=lambda line: None)
    with pytest.raises(RuntimeError, match="prepare"):
        fresh.run_pilot(KEY)


def test_old_ledger_change_stops_before_any_call(tmp_path, tiny_jpeg, monkeypatch):
    run, _lines, out_parent = _prepared(tmp_path, lambda k, p: pytest.fail("no call expected"))
    monkeypatch.setattr(FakeRestore, "snapshot", {"files": 1422})
    with pytest.raises(RuntimeError, match="old_snapshot"):
        run.run_pilot(KEY, policy_fetcher=_policies)
    assert run.report["paid_calls"] == 0 and list(out_parent.iterdir()) == []


def test_frame_mismatch_is_skipped_without_a_call(tmp_path, tiny_jpeg):
    calls = []

    def transport(key, payload):
        calls.append(1)
        return {"model": "deepseek-flash", "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    run, _lines, _out = _prepared(tmp_path, transport, frame=(2, 4))
    run.run_pilot(KEY, policy_fetcher=_policies)
    assert len(calls) == 20 and run.report["pilot_summary"]["diag_calls"] == 0


def test_diag_over_reservation_halts_and_accounts_excess(tmp_path, tiny_jpeg):
    def transport(key, payload):
        if payload["max_tokens"] == 6144:
            return {"model": "deepseek-flash", "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        return _response("{}", prompt=9000, completion=9000)

    run, _lines, _out = _prepared(tmp_path, transport)
    with pytest.raises(RuntimeError, match="diag_pilot"):
        run.run_pilot(KEY, policy_fetcher=_policies)
    s = run.report["pilot_summary"]
    assert s["diag_calls"] == 1 and s["diag_status"] == {"over_reservation_halt": 1}
    excess = (9000 * Decimal("0.30") + 9000 * Decimal("1.20")) / 1_000_000
    assert Decimal(s["pilot_spent_upper_usd"]) == 20 * (Decimal("0.0000015")) + excess


# ---------------------------------------------------------------- prepare pieces
def test_dedup_and_lists_skip_prior_reservations_and_protected_annotations(tmp_path):
    run = pilot.PilotRun(None, {}, workdir=tmp_path, echo=lambda line: None)
    priority = [{"image_key": f"302_12_{i:04d}.jpg", "image_sha256": SHA(i), "split": "train" if i < 40 else "val",
                 "group_id": f"g{i}", "source_kind": "engine" if i % 2 else "collected", "defect_class": "scratch",
                 "bucket": "s1" if i % 3 else "s2"} for i in range(45)]
    run.priority, run.secondary = priority, [{"image_sha256": ""}, {"image_sha256": SHA(3)}]
    run.prior_reserved = {SHA(0), SHA(3), SHA(41)}
    run.allowed = {pilot.norm(r["image_key"]) for r in priority}
    run.selection = [{"image_key": r["image_key"], "width": "3024", "height": "4032"} for r in priority]
    annotations = [{"image_key": r["image_key"], "bbox_xywh": [10, 10, 100, 100]} for r in priority]
    annotations.append({"image_key": "302_19_protected.jpg", "bbox_xywh": [1, 1, 1, 1]})
    path = tmp_path / "annotations.jsonl"
    path.write_text("\n".join(json.dumps(a) for a in annotations))
    run.p = {"annotations_path": str(path), "annotations_sha256": diag.sha(path.read_bytes())}
    run._dedup()
    d = run.report["ledger_dedup"]
    assert d["priority_already_reserved"] == 3 and d["priority_unreserved"] == 42
    assert d["secondary_already_reserved"] == 1 and d["secondary_sha_unknown"] == 1
    run._pilot_lists()
    assert len(run.select_rows) == 20 and not {r["image_sha256"] for r in run.select_rows} & run.prior_reserved
    assert len(run.diag_rows) == 20 and all(r["split"] == "train" for r in run.diag_rows)
    assert "302_19_protected.jpg" not in run._annotations()
    run.p["annotations_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="Annotations"):
        run._annotations()


def test_scope_refuses_changed_protection_or_exclusion(tmp_path, monkeypatch):
    run = pilot.PilotRun(None, {"selection_id": "s", "selection_sha256": "x", "holdout_id": "h", "holdout_sha256": "y",
                                "legacy_support_zip": "z", "support_sha256": "a", "population_sha256": "b"},
                         workdir=tmp_path, echo=lambda line: None)
    run.runtime, run.modules = {}, {}
    monkeypatch.setattr(pilot, "read_pinned", lambda *a, **k: b"image_key,split\n" if a[1] == "s" else b"{}")
    monkeypatch.setattr(pilot, "legacy_population", lambda *a, **k: [])
    summary = {"priority_total": 1850, "priority_after_protection": 1849, "excluded": dict(pilot.EXPECTED_EXCLUDED),
               "priority_content_duplicates_excluded": [{"image_key": "other.jpg", "protected": []}]}
    monkeypatch.setattr(pilot, "build_scope_dry", lambda **k: ([], [], summary, {}))
    with pytest.raises(RuntimeError, match="Protected set or recorded exclusion changed"):
        run._scope()


def test_load_original_refuses_keys_outside_priority(tmp_path):
    run = pilot.PilotRun(None, {}, workdir=tmp_path, echo=lambda line: None)
    run.allowed = {"302_12_a.jpg"}
    with pytest.raises(RuntimeError, match="outside allowed scope"):
        run.load_original({"image_key": "302_19_SYN-protected-overlap.jpg"})


# ---------------------------------------------------------------- pinned code (subprocess, optional)
PINNED = r'''
import json, sys, zipfile
from datetime import UTC, datetime
cold, root = sys.argv[1], sys.argv[2]
sys.path.insert(0, cold)
import deepseek_visual_mixed_7000 as mixed, deepseek_visual_resume_runner as runner
sys.path.append(root)
from vlm import pilot, diag
run = pilot.PilotRun.__new__(pilot.PilotRun)
run.modules = {"deepseek_visual_mixed_7000": mixed, "deepseek_visual_resume_runner": runner}
policies = run.make_policies(b"<html/>", b'{"data": []}', datetime.now(UTC))
mixed.validate_policy(policies["scratch"])
runner.verify_sealed(policies["diag"])
base = mixed._payload(policies["scratch"], b"\xff\xd8jpeg")
payload = diag.diag_payload(base, "S", "U", "deepseek-flash")
print(json.dumps({"select_reserve": str(runner.cost(policies["scratch"], 8192, 6144)),
                  "diag_reserve": str(runner.cost(policies["diag"], 8192, 8192)),
                  "base_max_tokens": base["max_tokens"], "diag_max_tokens": payload["max_tokens"],
                  "effort": payload["reasoning_effort"], "image": payload["messages"][1]["content"][1]["type"]}))
'''


def test_pilot_policies_with_pinned_code(tmp_path):
    local_path = ROOT / "configs/local/vlm.yaml"
    if not local_path.exists():
        pytest.skip("configs/local/vlm.yaml absent")
    cold = Path(yaml.safe_load(local_path.read_text())["cold_zip_local"])
    if not cold.exists():
        pytest.skip("pinned code ZIP absent")
    out = subprocess.run([sys.executable, "-I", "-c", PINNED, str(cold), str(ROOT)], capture_output=True,
                         text=True, timeout=120, cwd=tmp_path, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result == {"select_reserve": "0.0098304", "diag_reserve": "0.012288", "base_max_tokens": 6144,
                      "diag_max_tokens": 8192, "effort": "max", "image": "image_url"}


# ---------------------------------------------------------------- cell A failure (1109): internal duplicates + resume
def _prow(i, split="train", source="engine", group=None, digest=None):
    return {"image_key": f"302_19_{i:04d}.jpg", "split": split, "group_id": group or f"g{i}", "source_kind": source,
            "image_sha256": digest or SHA(1000 + i), "defect_class": "scratch", "bucket": "s1", "crc32": "beae048c"}


def test_priority_internal_duplicates_keep_one_and_flag_train_val():
    same_val = [_prow(1, "val", group="g_5f30"), _prow(2, "val", group="g_5f30", digest=SHA(1001))]
    kept, excluded = pilot.priority_internal_duplicates(same_val + [_prow(3)])
    assert [r["image_key"] for r in kept] == ["302_19_0001.jpg", "302_19_0003.jpg"]
    assert excluded == [dict(excluded[0], image_key="302_19_0002.jpg", kept_image_key="302_19_0001.jpg",
                             same_group=True, train_val_cross=False)]
    cross = [_prow(5, "val"), _prow(6, "train", digest=SHA(1005))]
    kept, excluded = pilot.priority_internal_duplicates(cross)
    assert [r["split"] for r in kept] == ["train"] and excluded[0]["train_val_cross"] and not excluded[0]["same_group"]
    mixed = [_prow(7, source="engine"), _prow(8, source="collected", digest=SHA(1007))]
    kept, _ = pilot.priority_internal_duplicates(mixed)
    assert kept[0]["source_kind"] == "collected"
    unique = [_prow(9), _prow(10)]
    assert pilot.priority_internal_duplicates(unique) == (unique, [])


def test_engine_sha_reuses_hashed_rows_and_blocks_protected(tmp_path):
    run = pilot.PilotRun(None, {}, workdir=tmp_path, echo=lambda line: None)
    run.priority = [_prow(1), dict(_prow(2), image_sha256="")]
    run.blocked_sha = set()
    loaded = []
    run.load_original = lambda row: loaded.append(row["image_key"]) or b"bytes"
    run._engine_sha()
    assert loaded == ["302_19_0002.jpg"] and run.report["engine_sha"]["reused"] == 1
    run.blocked_sha = {run.priority[0]["image_sha256"]}
    with pytest.raises(RuntimeError, match="Protected content"):
        run._engine_sha()


class _Old:
    """Shape of the cell-A object that failed at engine_sha (restore/postcheck/scope ok)."""

    def __init__(self, tmp_path):
        self.prepared = self.ran = False
        self._key = None
        self.modules = {"cold_restore_visual": FakeRestore, "cfi": object()}
        self.runtime = {}
        self.legacy_upper = Decimal("12.0885831")
        self.prior_reserved = {SHA(1000)}
        self.old_snapshot = FakeRestore._snapshot(None)
        rows = [_prow(i, "train" if i < 1500 else "val", source="collected" if i < 1202 else "engine")
                for i in range(pilot.EXPECTED_PRIORITY - 1)]
        rows.append(_prow(9999, "val", source="engine", group=rows[-1]["group_id"], digest=rows[-1]["image_sha256"]))
        self.priority, self.secondary = rows, []
        self.selection = [{"image_key": r["image_key"], "split": r["split"], "width": "3024", "height": "4032"}
                          for r in rows] + [{"image_key": "302_19_protected.jpg", "split": "test", "width": "3024", "height": "4032"}]
        self.blocked_sha = {SHA(7)}
        self.engine_info = {"id": "e", "size": "22"}
        self.engine_members = {}
        ok = {"status": "ok", "seconds": 1.0}
        self.report = {
            "prep_sha256": "c" * 64,
            "phases": {"restore_visual": ok, "postcheck": ok, "scope": ok,
                       "engine_sha": {"status": "error", "error_message": "Duplicate priority content"}},
            "restore": dict(pilot.BASELINE), "postcheck": {"history_judged": 4372,
                                                           "old_snapshot_sha256": diag.sha(
                                                               pilot.enc(FakeRestore._snapshot(None)))},
            "scope": {"priority_total": 1850, "priority_after_protection": 1849,
                      "excluded": dict(pilot.EXPECTED_EXCLUDED),
                      "priority_content_duplicates_excluded": [
                          {"image_key": k, "protected": [{"image_key": v[0]}]}
                          for k, v in pilot.EXPECTED_CONTENT_EXCLUSION.items()]},
            "folder_072b": {"unchanged": True, "ledger_files": 0}}
        path = tmp_path / "annotations.jsonl"
        path.write_text("\n".join(json.dumps({"image_key": r["image_key"], "bbox_xywh": [10, 10, 100, 100]})
                                  for r in rows))
        self.p = {"cold_id": "c", "cold_sha256": "x", "restorer_sha256": "y", "folder_072b": "f", "engine_zip_id": "e",
                  "annotations_path": str(path), "annotations_sha256": diag.sha(path.read_bytes())}


@pytest.fixture
def resume_env(tmp_path, monkeypatch):
    import io
    import zipfile as zf
    old = _Old(tmp_path)
    empty = io.BytesIO()
    zf.ZipFile(empty, "w").close()
    monkeypatch.setattr(pilot, "read_pinned", lambda *a, **k: b"cold")
    monkeypatch.setattr(pilot, "verify_code_zip", lambda *a, **k: [])
    monkeypatch.setattr(pilot, "reuse_pinned", lambda *a, **k: dict(old.modules))
    monkeypatch.setattr(pilot, "check_072b_folder", lambda path: {"unchanged": True, "ledger_files": 0})
    monkeypatch.setattr(pilot, "_meta", lambda session, identifier: dict(old.engine_info))
    monkeypatch.setattr(pilot, "ExactRange", lambda session, meta: io.BytesIO(empty.getvalue()))
    lines = []
    new = pilot.PilotRun(None, old.p, workdir=tmp_path, echo=lines.append, prep_name="V_pilot_prep_r2.json")
    return old, new, lines


def test_resume_prepare_adopts_state_without_restore_and_drops_internal_duplicate(resume_env, tmp_path):
    old, new, _lines = resume_env
    summary = new.resume_prepare(old)
    assert new.prepared and new.dedup_done and "restore_visual" not in new.report["phases"]
    assert new.report["priority_after_internal_dedup"] == 1848
    [dup] = new.report["priority_internal_duplicates_excluded"]
    assert dup["image_key"] == "302_19_9999.jpg" and dup["same_group"] and not dup["train_val_cross"]
    assert len(new.select_rows) == 20 and len(new.diag_rows) == 20
    assert SHA(1000) not in {r["image_sha256"] for r in new.select_rows}
    assert new.report["ledger_dedup"]["priority_already_reserved"] == 1
    assert new.report["scope"]["priority_after_protection"] == 1849 and new.report["adopted"]["priority"] == 1849
    assert (tmp_path / "V_pilot_prep_r2.json").exists() and "priority_internal_dup" in summary
    assert old.priority[-1]["image_key"] == "302_19_9999.jpg"  # the failed object is not mutated
    with pytest.raises(RuntimeError, match="outside allowed scope"):
        new.load_original(old.priority[-1])


@pytest.mark.parametrize("breakage, phase", [
    (lambda old: FakeRestore.snapshot.update(files=1422), "old_snapshot"),
    (lambda old: old.report["scope"].update(priority_after_protection=1850), "adopt"),
    (lambda old: old.report["restore"].update(pending=1), "adopt"),
    (lambda old: old.priority.append(_prow(4242, digest=SHA(7))), "adopt"),
])
def test_resume_prepare_refuses_changed_state(resume_env, monkeypatch, breakage, phase):
    old, new, _lines = resume_env
    monkeypatch.setattr(FakeRestore, "snapshot", dict(FakeRestore.snapshot))
    breakage(old)
    with pytest.raises(RuntimeError, match=phase):
        new.resume_prepare(old)
    assert not new.prepared


def test_resume_refuses_finished_or_paid_objects(resume_env):
    old, new, _lines = resume_env
    old.ran = True
    with pytest.raises(RuntimeError, match="Resume state invalid"):
        new.resume_prepare(old)


def test_resume_cells_compile_and_stay_read_only(tmp_path):
    result = notebook_build.build_pilot(tmp_path, "V-20261108", resume=True)
    diag_cell = (tmp_path / result["diag"]["name"]).read_text()
    resume_cell = (tmp_path / result["resume"]["name"]).read_text()
    for body in (diag_cell, resume_cell):
        compile(body, "cell", "exec")
        for banned in ("getpass", "run_pilot", "rclone", ".post(", "upload/drive", "sk-"):
            assert banned not in body
    for banned in ("AuthorizedSession", "_session", "write", "import requests", ".ro"):
        assert banned not in diag_cell
    assert "resume_prepare(_pilot_a)" in resume_cell and "V_pilot_prep_r2.json" in resume_cell
    assert notebook_build.PILOT_CAPS_LITERAL in resume_cell


# ---------------------------------------------------------------- cell B stop (1109 08:36): truncation + B2
TRUNC = {"model": "deepseek-flash", "finish_reason": "length", "usage": {"prompt_tokens": 1523, "completion_tokens": 6144}}
JUDGED = {"model": "deepseek-flash", "usage": {"prompt_tokens": 1500, "completion_tokens": 900}}


def _scripted(select_plan):
    """select_plan: indices (1-based, selection calls only) that return a truncated output."""
    calls = []

    def transport(key, payload):
        calls.append(payload["max_tokens"])
        if payload["max_tokens"] == 6144:
            n = sum(1 for c in calls if c == 6144)
            return TRUNC if n in select_plan else JUDGED
        return _response(json.dumps(_label(), ensure_ascii=False), completion=2500)
    return transport, calls


def test_selection_truncation_is_recorded_up_to_the_fixed_limit(tmp_path, tiny_jpeg):
    transport, calls = _scripted({2, 5, 9})
    run, _lines, _out = _prepared(tmp_path, transport)
    run.run_pilot(KEY, policy_fetcher=_policies)
    s = run.report["pilot_summary"]
    assert s["select_calls"] == 20 and s["select_truncated"] == 3 and s["select_status"]["judged"] == 17
    assert s["diag_calls"] == 20 and len(calls) == 40
    # truncated rows keep the full reservation (conservative) and are never re-called
    assert Decimal(s["pilot_spent_upper_usd"]) <= Decimal("0.45")


def test_selection_truncation_over_limit_stops(tmp_path, tiny_jpeg):
    transport, calls = _scripted({1, 2, 3, 4})
    run, _lines, _out = _prepared(tmp_path, transport)
    with pytest.raises(RuntimeError, match="select_smoke"):
        run.run_pilot(KEY, policy_fetcher=_policies)
    assert len(calls) == 4 and run.report["pilot_summary"]["select_truncated"] == 4


def _stopped_cell_b(tmp_path, monkeypatch):
    """Reproduce the 08:25 state: old code stopped at the 9th selection call (truncated)."""
    transport, calls = _scripted({9})
    monkeypatch.setattr(pilot, "MAX_SELECT_TRUNCATED", 0)
    old, lines, out_parent = _prepared(tmp_path, transport)
    with pytest.raises(RuntimeError, match="select_smoke"):
        old.run_pilot(KEY, policy_fetcher=_policies)
    monkeypatch.setattr(pilot, "MAX_SELECT_TRUNCATED", 3)
    assert old.report["paid_calls"] == 9 and old.report["pilot_summary"]["pending_reservations"] == 0
    old.engine_info = {"id": "e", "size": "22"}
    old.engine_members = {}
    old.runtime, old.selection, old.secondary, old.blocked_sha = {"visual_journal": _Trap()}, [], [], set()
    old.priority = old.select_rows
    old.allowed = {pilot.norm(r["image_key"]) for r in old.select_rows}
    return old, transport, calls, lines, out_parent


def _continue_env(monkeypatch):
    import io
    import zipfile as zf
    empty = io.BytesIO()
    zf.ZipFile(empty, "w").close()
    monkeypatch.setattr(pilot, "_meta", lambda session, identifier: {"id": "e", "size": "22"})
    monkeypatch.setattr(pilot, "ExactRange", lambda session, meta: io.BytesIO(empty.getvalue()))


def test_continue_pilot_resumes_without_recalling_and_keeps_cumulative_caps(tmp_path, tiny_jpeg, monkeypatch):
    old, transport, calls, lines, out_parent = _stopped_cell_b(tmp_path, monkeypatch)
    _continue_env(monkeypatch)
    old.p["engine_zip_id"] = "e"
    new = pilot.PilotRun(None, old.p, workdir=tmp_path, transport=transport, echo=lines.append,
                         watchdog_seconds=3600, report_name="V_pilot_report_r2.json")
    new.load_original = old.load_original
    summary = new.continue_pilot(old, KEY)
    s = new.report["pilot_summary"]
    assert len(calls) == 40 and s["paid_calls"] == 40 and s["select_calls"] == 20 and s["diag_calls"] == 20
    assert s["select_truncated"] == 1 and s["select_status"] == {"judged": 19, "incomplete_no_retry": 1}
    assert s["pending_reservations"] == 0 and Decimal(s["pilot_spent_upper_usd"]) <= Decimal("0.45")
    assert new.report["adopted_paid"]["select_done"] == 9 and new.report["adopted_paid"]["truncated"] == 1
    select_dir = next(p for p in out_parent.iterdir() if p.name.startswith("072d-select-"))
    events = [json.loads(p.read_bytes()) for p in sorted(select_dir.glob("ledger-*"))]
    reserved = [e["image_sha256"] for e in events if e["kind"] == "reservation"]
    assert len(events) == 41 and len(reserved) == len(set(reserved)) == 20
    assert (tmp_path / "V_pilot_report_r2.json").exists() and (tmp_path / "V_pilot_report.json").exists()
    assert KEY not in _all_text(tmp_path, lines) and KEY not in summary and new._key is None


def test_continue_pilot_refuses_tampered_ledger_or_wrong_state(tmp_path, tiny_jpeg, monkeypatch):
    old, transport, calls, lines, out_parent = _stopped_cell_b(tmp_path, monkeypatch)
    _continue_env(monkeypatch)
    select_dir = next(p for p in out_parent.iterdir() if p.name.startswith("072d-select-"))
    last = max(select_dir.glob("ledger-*"))
    body = json.loads(last.read_bytes())
    body["outcome"]["status"] = "judged"
    tampered = select_dir / last.name.replace("ledger-", "ledger-x")
    tampered.write_text(json.dumps(body))
    new = pilot.PilotRun(None, old.p, workdir=tmp_path, transport=transport, echo=lines.append,
                         watchdog_seconds=3600, report_name="V_pilot_report_r2.json")
    with pytest.raises(RuntimeError, match="adopt_paid"):
        new.continue_pilot(old, KEY)
    assert len(calls) == 9 and new._key is None
    old.report["phases"]["diag_pilot"] = {"status": "ok"}
    with pytest.raises(RuntimeError, match="did not stop inside the selection smoke"):
        pilot.PilotRun(None, old.p, workdir=tmp_path, echo=lines.append).continue_pilot(old, KEY)


class _Journal:
    """Mimics the pinned DriveApiJournal thread rule: names()/read() only inside exclusive() on its thread."""

    def __init__(self, docs):
        self.docs, self._thread = docs, None

    def _active(self):
        import threading
        if self._thread != threading.get_ident():
            raise PermissionError("Journal operation requires the provider exclusive context")

    @__import__("contextlib").contextmanager
    def exclusive(self):
        import threading
        self._thread = threading.get_ident()
        try:
            yield self
        finally:
            self._thread = None

    def names(self, prefix):
        self._active()
        return sorted(n for n in self.docs if n.startswith(prefix))

    def read(self, name):
        self._active()
        return json.dumps(self.docs[name]).encode()


class _Trap:
    def __getattr__(self, name):
        raise AssertionError(f"visual_journal touched: {name}")


def test_legacy_truncation_stats_groups_by_policy_cap():
    def out(status, completion, category=None, finish="stop"):
        row = {"status": status, "usage": {"prompt_tokens": 1500, "completion_tokens": completion},
               "finish_reason": finish}
        if category:
            row["error_category"] = category
        return row
    checkpoint = {"sha256": "c" * 64, "policy": {"output_cap": 6144}, "rows": []}
    docs = {
        "checkpoint-" + "c" * 64 + ".json": checkpoint,
        "result-" + "1" * 64 + ".json": {"reservation_sha256": "c" * 64, "results": [
            out("judged", 1000), out("judged", 5600), out("incomplete_no_retry", 6144, "output_truncated", "length"),
            out("uncertain_no_retry", 0)]},
        "intent-" + "a" * 64 + ".json": {"policy": {"output_cap": 16384, "defect_class": "flaking"}},
        "result-" + "a" * 64 + ".json": dict(out("judged", 3000), image_sha256="a" * 64),
        "result-" + "b" * 64 + ".json": {"reservation_sha256": "missing", "results": [out("judged", 10)]},
    }
    proof = json.dumps({"results": [out("judged", 9000), out("incomplete_no_retry", 16384, None, "length")]}).encode()
    journal = _Journal(docs)
    with pytest.raises(PermissionError, match="exclusive context"):  # the D2 call shape
        journal.names("result-")
    stats = pilot.legacy_truncation_stats(journal, proof)
    assert journal._thread is None
    g = stats["groups"]
    assert g["6144:scratch"]["outcomes"] == 4 and g["6144:scratch"]["truncated"] == 1
    assert g["6144:scratch"]["truncated_rate"] == 0.25 and g["6144:scratch"]["judged_ge_90pct_cap"] == 1
    assert g["6144:scratch"]["judged_completion"]["max"] == 5600
    assert g["16384:flaking"]["outcomes"] == 1 and g["16384:legacy_visual100"]["truncated"] == 1
    assert stats["unknown"] == {"result_without_policy": 1}


def test_continue_cells_compile_and_keep_the_key_out(tmp_path):
    result = notebook_build.build_pilot(tmp_path, "V-20261108", cont=True)
    assert result["truncation"]["name"].startswith("V_pilot_D3_") and result["continue"]["name"].endswith("_r2.py")
    d2 = (tmp_path / result["truncation"]["name"]).read_text()
    b2 = (tmp_path / result["continue"]["name"]).read_text()
    for body in (d2, b2):
        compile(body, "cell", "exec")
        for banned in ("sk-", "rclone", ".post(", "upload/drive", "print(_key"):
            assert banned not in body
    assert "getpass" not in d2 and "continue_pilot" not in d2 and "legacy_truncation_stats" in d2
    assert "getpass.getpass(" in b2 and "GetPassWarning" in b2 and "del _key" in b2
    assert "continue_pilot(_pilot_b, _key)" in b2 and "V_pilot_report_r2.json" in b2
    assert notebook_build.PILOT_CAPS_LITERAL in b2 and "MAX_SELECT_TRUNCATED == 3" in b2
    assert "11 * V_pilot_mod2.SELECT_RESERVE + 20 * V_pilot_mod2.DIAG_RESERVE <= Decimal('0.45')" in b2


PINNED_JOURNAL = r'''
import json, sys, threading
cold, root = sys.argv[1], sys.argv[2]
sys.path.insert(0, cold)
import deepseek_drive_journal as ddj
sys.path.append(root)
from vlm import pilot
H = lambda c: c * 64
docs = {
    "checkpoint-" + H("c") + ".json": {"sha256": H("c"), "policy": {"output_cap": 6144}, "rows": []},
    "result-" + H("1") + ".json": {"reservation_sha256": H("c"), "results": [
        {"status": "judged", "usage": {"prompt_tokens": 1, "completion_tokens": 900}, "finish_reason": "stop"},
        {"status": "incomplete_no_retry", "error_category": "output_truncated", "finish_reason": "length",
         "usage": {"prompt_tokens": 1, "completion_tokens": 6144}}]},
}
J = ddj.DriveApiJournal.__new__(ddj.DriveApiJournal)
J.owner_id, J.provider_scope, J._accepted_uncertainty = "owner-0001", "test-scope-01", 0
J._thread, J._snapshot, J._pins, J._cache, J._cache_bytes = None, None, {}, {}, 0
J._lock, J.runtime_guard = threading.Lock(), lambda: None
owner = ddj.collector.encoded({"schema": "drive-journal-owner-v1", "owner_id": J.owner_id,
                               "provider_scope": J.provider_scope,
                               "coordination": "single_runtime_operator_owned_no_remote_cas"})
payloads = {ddj.OWNER_NAME: owner, **{n: json.dumps(d).encode() for n, d in docs.items()}}
J._inventory = lambda: {n: {"file_id": n} for n in payloads}
J._verify_history = lambda before, after: None
J._verified_bytes = lambda receipt: payloads[receipt["file_id"]]
out = {}
try:
    J.names("result-")
except PermissionError as error:
    out["d2_shape"] = str(error)
stats = pilot.legacy_truncation_stats(J, json.dumps({"results": []}).encode())
out["stats"] = stats["groups"]["6144:scratch"]["truncated"], stats["groups"]["6144:scratch"]["outcomes"]
seen = []
def _try(j):
    try:
        j.read("result-" + H("1") + ".json")
        return "read"
    except PermissionError:
        return "PermissionError"
with J.exclusive():  # a watchdog-like thread may not read even while the main thread holds the context
    t = threading.Thread(target=lambda: seen.append(_try(J)))
    t.start(); t.join()
out["other_thread_inside_context"] = seen[0]
out["lock_released"] = not J._lock.locked() and J._thread is None
print(json.dumps(out))
'''


def test_truncation_stats_against_pinned_journal_thread_rule(tmp_path):
    local_path = ROOT / "configs/local/vlm.yaml"
    if not local_path.exists():
        pytest.skip("configs/local/vlm.yaml absent")
    cold = Path(yaml.safe_load(local_path.read_text())["cold_zip_local"])
    if not cold.exists():
        pytest.skip("pinned code ZIP absent")
    out = subprocess.run([sys.executable, "-I", "-c", PINNED_JOURNAL, str(cold), str(ROOT)], capture_output=True,
                         text=True, timeout=120, cwd=tmp_path, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result == {"d2_shape": "Journal operation requires the provider exclusive context", "stats": [1, 2],
                      "other_thread_inside_context": "PermissionError", "lock_released": True}


# ---------------------------------------------------------------- B2 r2 stop (1109 09:33): selection closed, B3 diag only
def _stopped_b2(tmp_path, monkeypatch):
    """Cell B stops at selection 9 (truncated, old rule); B2 continues and stops at selection 16 (uncertain)."""
    old, _transport, _calls, lines, out_parent = _stopped_cell_b(tmp_path, monkeypatch)
    _continue_env(monkeypatch)
    old.p["engine_zip_id"] = "e"
    b2_calls = []

    def b2_transport(key, payload):
        b2_calls.append(payload["max_tokens"])
        return {} if len(b2_calls) == 7 else JUDGED  # 9 + 7 = 16th selection call: no usable response
    b2 = pilot.PilotRun(None, old.p, workdir=tmp_path, transport=b2_transport, echo=lines.append,
                        watchdog_seconds=3600, report_name="V_pilot_report_r2.json")
    b2.load_original = old.load_original
    with pytest.raises(RuntimeError, match="select_smoke"):
        b2.continue_pilot(old, KEY)
    s = b2.report["pilot_summary"]
    assert s["paid_calls"] == 16 and s["select_status"] == {"judged": 14, "incomplete_no_retry": 1,
                                                            "uncertain_no_retry": 1}
    assert s["pending_reservations"] == 0 and s["diag_calls"] == 0 and b2._key is None
    return b2, lines, out_parent


def _b3(tmp_path, b2, lines, transport):
    b3 = pilot.PilotRun(None, b2.p, workdir=tmp_path, transport=transport, echo=lines.append,
                        watchdog_seconds=3600, report_name="V_pilot_report_r3.json")
    b3.load_original = b2.load_original
    return b3


def test_diag_only_closes_selection_and_runs_20_diagnostic_calls(tmp_path, tiny_jpeg, monkeypatch):
    b2, lines, out_parent = _stopped_b2(tmp_path, monkeypatch)
    select_dir = next(p for p in out_parent.iterdir() if p.name.startswith("072d-select-"))
    diag_dir = next(p for p in out_parent.iterdir() if p.name.startswith("072c-diag-"))
    select_before = {p.name: p.read_bytes() for p in select_dir.iterdir()}
    calls = []

    def transport(key, payload):
        calls.append(payload["max_tokens"])
        n = len(calls)
        if n == 3:
            return _response("{", finish="length", completion=8192)  # incomplete: recorded, continue
        if n == 5:
            return _response("not json")  # validation_failed: recorded, continue
        return _response(json.dumps(_label(), ensure_ascii=False), completion=2500)
    b3 = _b3(tmp_path, b2, lines, transport)
    summary = b3.diag_only_pilot(b2, KEY)
    s = b3.report["pilot_summary"]
    assert calls == [8192] * 20  # no selection call at all
    assert s["paid_calls"] == 36 and s["select_calls"] == 16 and s["diag_calls"] == 20
    assert s["diag_status"] == {"labeled": 18, "incomplete": 1, "validation_failed": 1}
    assert s["pending_reservations"] == 0 and Decimal(s["pilot_spent_upper_usd"]) <= Decimal("0.45")
    # selection ledger untouched; only the closure record was added (create-only)
    after = {p.name: p.read_bytes() for p in select_dir.iterdir()}
    assert {k: v for k, v in after.items() if k != "closure-select-v1.json"} == select_before
    closure = json.loads(after["closure-select-v1.json"])
    reserved = {json.loads(v)["image_sha256"] for k, v in after.items()
                if k.startswith("ledger-") and json.loads(v)["kind"] == "reservation"}
    assert closure["select_calls"] == 16 and len(closure["not_called_image_sha256"]) == 4
    assert not reserved & set(closure["not_called_image_sha256"]) and len(reserved) == 16
    assert closure["select_ledger_events"] == 33 and "phases" not in closure
    assert list(b3.report["phases"])[:4] == ["adopt_paid", "old_snapshot", "engine_source", "select_closed"]
    assert len([p for p in diag_dir.glob("ledger-*")]) == 41
    assert len((diag_dir / "diag-pilot-v1.jsonl").read_text().splitlines()) == 20
    assert len(b3.report["continued_from"]["chain"]) == 2
    assert KEY not in _all_text(tmp_path, lines) and KEY not in summary and b3._key is None
    with pytest.raises(RuntimeError, match="did not stop inside the selection smoke"):
        pilot.PilotRun(None, b2.p, workdir=tmp_path, echo=lines.append).diag_only_pilot(b3, KEY)


@pytest.mark.parametrize(("bad", "kind"), [
    ({}, "uncertain"),
    (_response("{}", model="other-model"), "model_changed"),
    (_response("{}", prompt=9000, completion=9000), "over_reservation"),
])
def test_diag_only_stops_on_05_rules(tmp_path, tiny_jpeg, monkeypatch, bad, kind):
    b2, lines, _out = _stopped_b2(tmp_path, monkeypatch)
    calls = []

    def transport(key, payload):
        calls.append(1)
        return bad if len(calls) == 4 else _response(json.dumps(_label(), ensure_ascii=False))
    b3 = _b3(tmp_path, b2, lines, transport)
    with pytest.raises(RuntimeError, match="diag_pilot"):
        b3.diag_only_pilot(b2, KEY)
    s = b3.report["pilot_summary"]
    assert len(calls) == 4 and s["diag_calls"] == 4 and s["pending_reservations"] == 0 and b3._key is None
    assert Decimal(s["pilot_spent_upper_usd"]) <= Decimal("0.45")


def test_diag_only_stops_before_reserving_when_evidence_expires(tmp_path, tiny_jpeg, monkeypatch):
    b2, lines, _out = _stopped_b2(tmp_path, monkeypatch)
    calls, checks = [], []

    def validate(policy):
        checks.append(1)
        if len(checks) > 3:  # adopt + 2 diag calls, then the 24 h window closes
            raise ValueError("Stale price or model evidence")
    monkeypatch.setattr(FakeMixed, "validate_policy", staticmethod(validate))
    b3 = _b3(tmp_path, b2, lines, lambda key, payload: calls.append(1) or _response(json.dumps(_label())))
    with pytest.raises(RuntimeError, match="diag_pilot"):
        b3.diag_only_pilot(b2, KEY)
    s = b3.report["pilot_summary"]
    assert len(calls) == 2 and s["diag_calls"] == 2 and s["pending_reservations"] == 0


def test_diag_only_cell_compiles_and_keeps_the_key_out(tmp_path):
    result = notebook_build.build_pilot(tmp_path, "V-20261108", diag_only=True)
    assert set(result) == {"support", "diag_only"} and result["diag_only"]["name"].startswith("V_pilot_B3_")
    body = (tmp_path / result["diag_only"]["name"]).read_text()
    compile(body, "cell", "exec")
    for banned in ("sk-", "rclone", ".post(", "upload/drive", "print(_key", "continue_pilot", "run_pilot"):
        assert banned not in body
    assert "getpass.getpass(" in body and "GetPassWarning" in body and "del _key" in body
    assert "diag_only_pilot(V_pilot2, _key)" in body and "V_pilot_report_r3.json" in body
    assert notebook_build.PILOT_CAPS_LITERAL in body
    assert "20 * V_pilot_mod3.DIAG_RESERVE <= Decimal('0.45')" in body
    assert "validate_policy(V_pilot2.policies['scratch'])" in body
    assert body.index("validate_policy(") < body.index("getpass.getpass(")
    assert "'0.0414666'" in body and "'12.1300497'" in body


# ---------------------------------------------------------------- 검증 규칙: new runtime, ledger-only state
NEW_WHEN = "2026-11-11T05:30:00+00:00"


def _b4_world(tmp_path, monkeypatch):
    """1109 end state on the 'mount' (B stop + B2 r2 stop), then a fresh object that only shares what a
    re-run of prepare() reproduces (lists, snapshot, legacy upper) — never the prior objects' chains."""
    b2, lines, out_parent = _stopped_b2(tmp_path, monkeypatch)
    folders = {"select": next(p.name for p in out_parent.iterdir() if p.name.startswith("072d-select-")),
               "diag": next(p.name for p in out_parent.iterdir() if p.name.startswith("072c-diag-"))}
    sel = b2.budget.chains["select"].state()
    monkeypatch.setattr(pilot, "B4_FOLDERS", folders)
    monkeypatch.setattr(pilot, "B4_EXPECTED", dict(
        pilot.B4_EXPECTED, lists_sha256_prefix=b2.report["pilot_lists"]["sha256"][:16],
        old_snapshot_sha256_prefix="a" * 16, select_upper_usd=str(sel.upper),
        accounted_upper_usd=str(b2.budget.total_upper())))

    def fresh(transport):
        run = pilot.PilotRun(None, b2.p, workdir=tmp_path, transport=transport, echo=lines.append,
                             watchdog_seconds=3600, modules=b2.modules, prep_name="V_pilot_prep_b4.json",
                             report_name="V_pilot_report_b4.json")
        for name in ("select_rows", "diag_rows", "prior_reserved", "legacy_upper", "old_snapshot", "load_original"):
            setattr(run, name, getattr(b2, name))
        run.report.update(prep_sha256="f" * 64, pilot_lists=dict(b2.report["pilot_lists"]),
                          postcheck=dict(b2.report["postcheck"]))
        run.prepared = run.dedup_done = True
        return run
    return fresh, lines, out_parent, folders


def _label_response(**override):
    return _response(json.dumps(_label(**override), ensure_ascii=False), completion=2500)


def test_b4_rebuilds_state_from_the_ledger_and_runs_the_diag_pilot(tmp_path, tiny_jpeg, monkeypatch):
    fresh, lines, out_parent, folders = _b4_world(tmp_path, monkeypatch)
    calls = []

    def transport(key, payload):
        calls.append(payload["max_tokens"])
        if len(calls) == 2:
            return _label_response(severity_basis="두께 120 µm 로 보아 불합격")  # forbidden: recorded, continue
        if len(calls) == 6:
            return _response("not json 합격")  # parse failure, raw text still screened
        return _label_response()
    b4 = fresh(transport)
    text = b4.recover_ledger(price_check=lambda: b"price page")
    rec = b4.report["ledger_recovered"]
    assert "recover: OK" in text and rec["select_reserved"] == 16 and rec["not_called_select"] == 4
    assert rec["diag_events"] == 1 and b4.report["paid_calls"] == 16 and not calls
    summary = b4.run_diag_b4(KEY, policy_fetcher=lambda: _policies(NEW_WHEN, tag="t"))
    s = b4.report["pilot_summary"]
    assert calls == [8192] * 20 and s["paid_calls"] == 36 and s["select_calls"] == 16 and s["diag_calls"] == 20
    assert s["diag_status"] == {"labeled": 18, "validation_failed": 2} and s["pending_reservations"] == 0
    assert Decimal(s["pilot_spent_upper_usd"]) <= Decimal("0.45")
    sel_dir, diag_dir = out_parent / folders["select"], out_parent / folders["diag"]
    sel_events = [json.loads(p.read_bytes()) for p in sorted(sel_dir.glob("ledger-*"))]
    assert len(sel_events) == 34 and sel_events[-1]["kind"] == "closure"
    assert len(sel_events[-1]["not_called_image_sha256"]) == 4
    diag_events = [json.loads(p.read_bytes()) for p in sorted(diag_dir.glob("ledger-*"))]
    assert len(diag_events) == 42 and diag_events[1]["kind"] == "policy_refresh"
    assert diag_events[1]["superseded_policy_sha256"] == "q" * 64 and diag_events[1]["policy"]["sha256"] == "r" * 64
    assert {e["policy_sha256"] for e in diag_events if e["kind"] == "reservation"} == {"r" * 64}
    replay(diag_events, chain="diag", campaign="072c", reserve=pilot.DIAG_RESERVE)
    table = json.loads((diag_dir / "diag-pilot-table-v1.json").read_bytes())
    rows = table["rows"]
    assert len(rows) == 20 and [r["n"] for r in rows] == list(range(1, 21))
    assert rows[1]["forbidden"] == {"verdict": True, "thickness": True, "certainty": False, "standard_clause": False}
    assert rows[1]["label"]["severity_basis"].startswith("두께")  # values shown even when the schema check fails
    assert rows[5]["parse"] == "json_parse_failed" and rows[5]["forbidden"]["verdict"] and rows[5]["label"] is None
    assert rows[0]["gt"] == {"frame_wh": [4, 2], "box_count": 1, "boxes_xyxy_px": [[0.4, 0.2, 1.2, 0.6]],
                             "boxes_xyxy_norm": [[0.1, 0.1, 0.3, 0.3]], "box_area_ratio": [0.04],
                             "box_area_ratio_sum": 0.04, "box_area_ratio_union": 0.04}
    assert rows[0]["response_raw_sha256"] and rows[0]["image_key"] == b4.diag_rows[0]["image_key"]
    assert table["summary"]["forbidden_rows"] == 2 and table["summary"]["schema_ok"] == 19
    assert table["summary"]["auto_criteria"] == {"schema_ok_ge_18": True, "forbidden_eq_0": False,
                                                 "cost_le_reserve": True}
    md = (diag_dir / "diag-pilot-table-v1.md").read_text()
    assert md == (tmp_path / "V_pilot_table_b4.md").read_text() and b4.diag_rows[19]["image_key"] in md
    assert len((diag_dir / "diag-pilot-v1.jsonl").read_text().splitlines()) == 20
    assert b4.report["policy_refresh"]["evidence_checked_at"] == NEW_WHEN
    assert KEY not in _all_text(tmp_path, lines) and KEY not in summary and b4._key is None


@pytest.mark.parametrize("damage", ["extra_file", "tampered_event", "lists_changed", "snapshot_changed"])
def test_b4_recover_refuses_any_difference_before_a_key(tmp_path, tiny_jpeg, monkeypatch, damage):
    fresh, _lines, out_parent, folders = _b4_world(tmp_path, monkeypatch)
    b4 = fresh(lambda key, payload: pytest.fail("no call expected"))
    sel_dir = out_parent / folders["select"]
    if damage == "extra_file":
        (sel_dir / "closure-select-v1.json").write_text("{}")
    elif damage == "tampered_event":
        last = max(sel_dir.glob("ledger-*"))
        body = json.loads(last.read_bytes())
        body["outcome"]["status"] = "judged"
        last.write_text(json.dumps(body))
    elif damage == "lists_changed":
        b4.report["pilot_lists"]["sha256"] = "0" * 64
    else:
        b4.report["postcheck"]["old_snapshot_sha256"] = "b" * 64
    with pytest.raises(RuntimeError, match="ledger_recover"):
        b4.recover_ledger(price_check=lambda: b"price page")
    assert b4.budget is None and not getattr(b4, "recovered", False)
    with pytest.raises(RuntimeError, match="recover_ledger"):
        b4.run_diag_b4(KEY)


@pytest.mark.parametrize("drift", ["output_cap", "price", "stale", "prompt"])
def test_b4_refuses_policy_drift_with_no_ledger_write_and_no_call(tmp_path, tiny_jpeg, monkeypatch, drift):
    fresh, _lines, out_parent, folders = _b4_world(tmp_path, monkeypatch)
    calls = []
    b4 = fresh(lambda key, payload: calls.append(1) or _label_response())
    b4.recover_ledger(price_check=lambda: b"price page")
    before = {p.name for d in folders.values() for p in (out_parent / d).iterdir()}
    policies = _policies(NEW_WHEN, tag="t")
    if drift == "output_cap":
        policies["diag"]["output_cap"] = 16384
    elif drift == "price":
        policies["scratch"]["price_evidence"]["output_price_per_million"] = "2.40"
    elif drift == "stale":
        policies = _policies("2026-11-08T23:22:00+00:00", tag="t")
    else:
        policies["diag"]["prompt_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="policy_identity"):
        b4.run_diag_b4(KEY, policy_fetcher=lambda: policies)
    after = {p.name for d in folders.values() for p in (out_parent / d).iterdir()}
    assert not calls and after == before and b4._key is None and b4.report["pilot_summary"]["diag_calls"] == 0


def test_b4_stop_rule_keeps_the_partial_table(tmp_path, tiny_jpeg, monkeypatch):
    fresh, _lines, out_parent, folders = _b4_world(tmp_path, monkeypatch)
    calls = []
    b4 = fresh(lambda key, payload: calls.append(1) or ({} if len(calls) == 4 else _label_response()))
    b4.recover_ledger(price_check=lambda: b"price page")
    with pytest.raises(RuntimeError, match="diag_pilot"):
        b4.run_diag_b4(KEY, policy_fetcher=lambda: _policies(NEW_WHEN, tag="t"))
    table = json.loads((out_parent / folders["diag"] / "diag-pilot-table-v1.json").read_bytes())
    assert len(calls) == 4 and len(table["rows"]) == 4 and table["rows"][3]["status"] == "uncertain_no_retry"
    assert table["rows"][3]["parse"] == "no_content" and b4.report["pilot_summary"]["pending_reservations"] == 0


def test_diag_table_union_and_skipped_row():
    from vlm import diag_table
    assert diag_table.union_area([[0, 0, 0.5, 0.5], [0.25, 0.25, 0.75, 0.75]]) == pytest.approx(0.4375)
    assert diag_table.union_area([[0, 0, 0.2, 0.2], [0.5, 0.5, 0.6, 0.6]]) == pytest.approx(0.05)
    row = {"image_key": "k.jpg", "split": "train", "group_id": "g", "source_kind": "engine", "image_sha256": "0" * 64,
           "boxes": [[0.0, 0.0, 0.5, 1.0]], "label_width": 3024, "label_height": 4032}
    skipped = diag_table.table_row(1, row, None, None)
    assert skipped["status"] == "skipped_no_call" and skipped["gt"]["boxes_xyxy_px"] == [[0.0, 0.0, 1512.0, 4032.0]]
    doc = diag_table.document([skipped], meta={}, reserve=pilot.DIAG_RESERVE, planned=20)
    assert doc["summary"]["called"] == 0 and "k.jpg" in diag_table.markdown(doc)
