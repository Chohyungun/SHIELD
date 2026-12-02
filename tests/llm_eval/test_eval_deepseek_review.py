import csv
import io
import json

import pytest
from jsonschema import Draft202012Validator

from llm_eval import deepseek_colab_cell as colab
from llm_eval import deepseek_review as review
from llm_eval import score


def result(verdict="pass", scope="ok"):
    return {
        "verdict": verdict,
        "reasons": ["적용 범위 점검"],
        "category_check": "ok",
        "scope_check": scope,
        "confidence": 0.9,
    }


def knowledge(n=1, **overrides):
    return {
        "chunk_id": str(n),
        "source_id": "G01",
        "pdf_page": "3",
        "substrate": "선박 강재",
        "source_excerpt": f"문헌 발췌 {n}",
        "possible_causes": "부착 불량 후보",
        "reviewer1": "Private Name",
        "url": "https://hidden.invalid/file",
        "file": "/Users/private/file",
        **overrides,
    }


def validator():
    definitions = {
        "candidate": {
            "type": "object",
            "required": ["text", "entry_id"],
            "properties": {"text": {"type": "string"}, "entry_id": {"type": "string"}},
        }
    }
    return Draft202012Validator(
        {
            "$defs": definitions,
            "properties": {
                "text_summary": {"type": "string"},
                "text_rationale": {"type": "string"},
                **{
                    k: {"type": "array", "items": {"$ref": "#/$defs/candidate"}}
                    for k in ("causes", "actions")
                },
            },
        }
    )


def example_pair():
    identifier = "a" * 64
    return {
        "qa_id": "opaque",
        "question": "관찰을 정리해 주세요.",
        "bundle": {
            score.MAXIMUM: {"302": 2, "303": 0},
            score.CUMULATIVE: {"302": 3, "303": 0},
            score.FRAMES: 2,
            "bundle_id": "private",
        },
        "retrieval": [
            {
                "entry_id": identifier,
                "doc_id": "G01",
                "page": "3",
                "kind": "cause",
                "text": "표면 오염을 확인합니다.",
                "section": None,
            }
        ],
        "answer": {
            "text_summary": "스크래치 한 화면 최대 2개.",
            "text_rationale": "스크래치 누적 관측 3회. 검출 프레임 2장. "
            "표면 오염을 확인합니다 [G01 p.3].",
            "causes": [{"entry_id": identifier, "text": "표면 오염을 확인합니다."}],
            "actions": [],
        },
    }


def test_privacy_scope_and_metadata():
    jobs = review.jobs_for(
        [
            knowledge(),
            knowledge(2, substrate="concrete floor"),
            knowledge(3, source_excerpt="/Users/name/private.pdf"),
            knowledge(4, source_excerpt="person@example.invalid"),
            knowledge(5, source_id="G06"),
            knowledge(
                6,
                source_excerpt="A known owner Alice",
            ),
        ],
        "knowledge",
        deny=("alice",),
        blocked=["G06"],
    )
    assert jobs[0].local is None
    serialized = review.encode(review.payload("knowledge", jobs[0].outbound))
    for hidden in ("Private Name", "hidden.invalid", "/Users", "chunk_id", "reviewer1"):
        assert hidden not in serialized
    assert [j.local["verdict"] for j in jobs[1:]] == ["drop", "fix", "fix", "drop", "fix"]


@pytest.mark.parametrize(
    ("field", "old", "new", "reason"),
    [
        ("text_summary", "최대 2개", "최대 3개", "count_mismatch"),
        ("text_rationale", "프레임 2장", "프레임 8장", "count_mismatch"),
        ("text_rationale", "확인합니다", "확인합니다. 안전합니다", "safety_claim"),
        ("text_rationale", "p.3", "p.99", "citation_not_retrieved"),
        ("text_summary", "최대 2개.", "최대 2개. 위치 99개.", "unverified_number"),
    ],
)
def test_prefilters_sft_before_api(field, old, new, reason):
    row = example_pair()
    row["answer"][field] = row["answer"][field].replace(old, new)
    job = review.jobs_for([row], "sft", validator())[0]
    assert job.local["verdict"] == "fix" and reason in job.local["reasons"]


def test_sft_projection_alias_format_and_sealed_block():
    row = example_pair()
    job = review.jobs_for([row], "sft", validator())[0]
    assert job.local is None
    assert "a" * 64 not in review.encode(job.outbound)
    assert "private" not in review.encode(job.outbound)
    assert job.links == (("G01", "3"),)
    assert job.outbound["answer"]["causes"][0]["ref"] == "R1"
    row["answer"].pop("causes")
    assert review.jobs_for([row], "sft", validator())[0].local["reasons"] == ["output_schema"]
    with pytest.raises(ValueError, match="Sealed"):
        review.jobs_for([row | {"split": "sealed"}], "sft", validator())


def test_retry_only_transient_and_normalization():
    delays = []
    values = iter([review.RequestFailed(429, 3), result("pass", "out_of_scope")])

    def call(_):
        value = next(values)
        if isinstance(value, Exception):
            raise value
        return value

    out = review.request_review(call, {}, (), 0.5, wait=delays.append)
    assert out["verdict"] == "drop" and delays == [0.5, 3]
    with pytest.raises(review.RequestFailed, match="401"):
        review.request_review(
            lambda _: (_ for _ in ()).throw(review.RequestFailed(401)),
            {},
            (),
            0.5,
            wait=lambda _: None,
        )


def test_resume_commits_each_completed_result(tmp_path, monkeypatch):
    monkeypatch.setattr(review.time, "sleep", lambda *args: None)
    cache = tmp_path / "cache.sqlite3"
    jobs = review.jobs_for(
        [knowledge(), knowledge(2), knowledge(3, substrate="concrete")], "knowledge"
    )
    inputs = iter([result(), None])

    def first(_):
        value = next(inputs)
        if value is None:
            raise review.RequestFailed(401)
        return value

    with pytest.raises(review.RequestFailed):
        review.run(jobs, "knowledge", cache, first, rps=1e12)
    calls = []
    rows = review.run(
        jobs, "knowledge", cache, lambda body: calls.append(body) or result(), rps=1e12
    )
    assert len(calls) == 1 and [origin for _, origin, _ in rows] == ["cache", "api", "local"]
    assert review.plan(jobs, "knowledge", cache)["api_calls_estimate"] == 0


def test_queue_filters_disagreement_and_fixed_pass_sample():
    jobs = review.jobs_for([knowledge(n) for n in range(1, 13)], "knowledge")
    rows = [(job, "api", result()) for job in jobs]
    rows[-1] = (jobs[-1], "api", result("fix"))
    historical = {"1": "drop"}
    source = {"G01": "/path with space/original.pdf"}
    queue = review.queue(rows, historical, source, seed=4)
    assert queue == review.queue(rows, historical, source, seed=4)
    assert sum("sampled_pass" in r["queue_reason"] for r in queue) == 2
    assert "K_disagreement" in next(r for r in queue if r["row_id"] == "1")["queue_reason"]
    assert next(r for r in queue if r["row_id"] == "12")["human_O_X"] == ""
    assert queue[0]["source_link"] == "file:///path%20with%20space/original.pdf#page=3"
    stream = io.StringIO()
    review.write_queue(stream, [queue[0] | {"fixed_text": "=danger"}])
    assert next(csv.DictReader(io.StringIO(stream.getvalue())))["fixed_text"] == "'=danger"


def test_cli_with_fake_api_and_without_key(tmp_path, monkeypatch, capsys):
    path = tmp_path / "input.jsonl"
    path.write_text(json.dumps(knowledge()) + "\n")
    output = tmp_path / "out"
    argv = [str(path), "--out", str(output)]
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert review.main(argv) == 0 and not output.exists()
    with pytest.raises(SystemExit):
        review.main([*argv, "--send"])
    assert "DEEPSEEK_API_KEY is required" in capsys.readouterr().err
    monkeypatch.setattr(review, "client", lambda key: lambda body: result("fix"))
    monkeypatch.setattr(review, "request_review", lambda call, body, *args: call(body))
    assert review.main([*argv, "--send"], api_key="synthetic-secret") == 0
    assert (output / "review_queue.csv").exists()
    assert all(b"synthetic-secret" not in f.read_bytes() for f in output.iterdir())
    with pytest.raises(SystemExit):
        review.main([*argv, "--send"], api_key="synthetic-secret")


def test_colab_key_is_scoped_and_not_put_in_environment(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(colab, "INPUT", "input.csv")
    monkeypatch.setattr(colab, "OUTPUT", "private")
    monkeypatch.setattr(colab, "SEND", True)
    monkeypatch.setattr(colab, "getpass", lambda _: "fake")
    calls = []
    monkeypatch.setattr(colab, "main", lambda argv, **kwargs: calls.append((argv, kwargs)))
    colab.run_cell()
    assert calls[0][0][-1] == "--send" and calls[0][1] == {"api_key": "fake"}
    assert "DEEPSEEK_API_KEY" not in review.os.environ


def test_http_client_sends_only_selected_payload(monkeypatch):
    calls = []

    class FakeOpener:
        def open(self, request, timeout):
            calls.append((request, timeout))
            body = {
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(result())}}]
            }
            return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(review, "build_opener", lambda handler: FakeOpener())
    job = review.jobs_for([knowledge()], "knowledge")[0]
    body = review.payload("knowledge", job.outbound)
    assert review.client("fake-key")(body) == result()
    request, timeout = calls[0]
    assert request.full_url == review.URL and timeout == 45
    assert request.get_header("Authorization") == "Bearer fake-key"
    assert json.loads(request.data) == body and b"fake-key" not in request.data


def test_sft_excluded_document_stays_local():
    row = example_pair()
    row["retrieval"][0]["doc_id"] = "G06"
    row["answer"]["text_rationale"] = row["answer"]["text_rationale"].replace("G01", "G06")
    job = review.jobs_for([row], "sft", validator(), blocked=["G06"])[0]
    assert job.local["reasons"] == ["source_excluded_from_external_review"]
