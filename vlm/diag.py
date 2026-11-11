"""Diagnostic label (072c): fixed prompt rendering, response validation, JSONL records,
deterministic pilot sampling. Pure functions; no I/O except reading the prompt file."""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

PROMPT_PATH = Path(__file__).resolve().parent.parent / "configs" / "vlm" / "diag_prompt_v1.txt"
PROMPT_ID = "diag_v1"
RECORD_SCHEMA = "nova508-diag-label-v1"
DEFECT_KO = {"scratch": "스크래치(긁힘)", "flaking": "박리(flaking)"}
USE_RESTRICTION = "AI Hub 71447 내부 학습용, 재배포 · 공개 자료 · 슬라이드 사용 금지"

KEYS = ("defect_visible", "location", "shape", "size_class", "extent", "surface_context",
        "severity_visual", "severity_basis", "cause_candidates", "action_candidates",
        "checks_needed", "uncertainty_note")
ENUMS = {"defect_visible": {"yes", "uncertain"}, "size_class": {"small", "medium", "large"},
         "extent": {"local", "widespread"}, "severity_visual": {"minor", "moderate", "severe"}}
TEXT_KEYS = ("location", "shape", "surface_context", "severity_basis", "uncertainty_note")
SHAPE_PREFIXES = ("선형", "면형", "점형", "불규칙")
FORBIDDEN = {
    "verdict": re.compile(r"합격|불합격|부적합|적합\s*(?:판정|하다|함|입니다)|\bpass(?:ed)?\b|\bfail(?:ed|ure)?\b", re.IGNORECASE),
    "thickness": re.compile(r"µm|μm|㎛|micron|\bmils?\b|\d+(?:\.\d+)?\s*(?:um|mm)\b", re.IGNORECASE),
    "standard_clause": re.compile(r"\b(?:ISO|KS|ASTM|IMO|PSPC|NACE|SSPC|JIS|MSC)\b\s*[A-Z]?\s*[-.]?\s*\d", re.IGNORECASE),
    "certainty": re.compile(r"때문이다|확정"),
}
REVIEW_STATUSES = ("unreviewed", "accepted", "edited", "rejected")


def sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def prompt_bytes(path: Path = PROMPT_PATH) -> bytes:
    return Path(path).read_bytes()


def render(defect_class: str, boxes, template: bytes) -> tuple[str, str]:
    text = template.decode("utf-8")
    system, _, user = text.partition("### USER\n")
    system = system.removeprefix("### SYSTEM\n").strip()
    if not user or defect_class not in DEFECT_KO or not boxes:
        raise ValueError("Prompt template or conditioning invalid")
    for box in boxes:
        if len(box) != 4 or not all(0.0 <= float(v) <= 1.0 for v in box) or box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("Normalized box invalid")
    formatted = "; ".join("[" + ", ".join(f"{float(v):.4f}" for v in box) + "]" for box in boxes)
    user = user.replace("{defect_class_ko}", DEFECT_KO[defect_class]).replace("{boxes}", formatted).strip()
    return system, user


def parse(text: str):
    body = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, re.DOTALL)
    if fence:
        body = fence.group(1)
    value = json.loads(body)
    if not isinstance(value, dict):
        raise ValueError("Response is not a JSON object")
    return value


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def forbidden_hits(label: dict) -> list[str]:
    hits = []
    for text in _strings(label):
        for name, pattern in FORBIDDEN.items():
            if pattern.search(text):
                hits.append(name)
    return sorted(set(hits))


def validate(label) -> dict:
    errors = []
    if not isinstance(label, dict):
        return {"schema_ok": False, "errors": ["not_object"], "forbidden_hits": []}
    if set(label) != set(KEYS):
        errors.append("keys")
    for key, allowed in ENUMS.items():
        if label.get(key) not in allowed:
            errors.append("enum:" + key)
    for key in TEXT_KEYS:
        if not isinstance(label.get(key), str) or not label.get(key, "").strip():
            errors.append("text:" + key)
    if isinstance(label.get("shape"), str) and not label["shape"].startswith(SHAPE_PREFIXES):
        errors.append("shape_prefix")
    causes = label.get("cause_candidates")
    if not isinstance(causes, list) or len(causes) > 3 or not all(
            isinstance(c, dict) and set(c) == {"cause", "evidence", "confidence"}
            and c["confidence"] in ("low", "medium")
            and all(isinstance(c[k], str) and c[k].strip() for k in ("cause", "evidence")) for c in causes):
        errors.append("cause_candidates")
    for key in ("action_candidates", "checks_needed"):
        items = label.get(key)
        if not isinstance(items, list) or len(items) > 3 or not all(isinstance(i, str) and i.strip() for i in items):
            errors.append(key)
    hits = forbidden_hits(label)
    return {"schema_ok": not errors, "errors": errors, "forbidden_hits": hits}


def record(*, row: dict, boxes, prompt_sha256: str, policy_sha256: str, model: str,
           response_raw_sha256: str, usage: dict, cost_upper_usd: str, created_at: str,
           label, validation: dict, selection_decision: str = "none", selection_source: str = "") -> dict:
    if row["split"] not in ("train", "val", "unselected"):
        raise ValueError("Protected or unknown split cannot enter the dataset")
    return {
        "schema": RECORD_SCHEMA,
        "record_id": sha((row["image_sha256"] + prompt_sha256).encode()),
        "image_key": row["image_key"], "image_sha256": row["image_sha256"],
        "sent_image_sha256": row["sent_image_sha256"], "group_id": row["group_id"],
        "split": row["split"], "source_kind": row["source_kind"], "defect_class": row["defect_class"],
        "gt_boxes_norm": [[round(float(v), 6) for v in b] for b in boxes], "conditioned_on_gt": True,
        "prompt_id": PROMPT_ID, "prompt_sha256": prompt_sha256, "model": model,
        "policy_sha256": policy_sha256, "response_raw_sha256": response_raw_sha256,
        "usage": {"prompt_tokens": int(usage["prompt_tokens"]), "completion_tokens": int(usage["completion_tokens"])},
        "cost_upper_usd": str(cost_upper_usd), "created_at": created_at,
        "label": label if validation.get("schema_ok") else None,
        "validation": {"schema_ok": bool(validation["schema_ok"]), "errors": list(validation.get("errors", [])),
                       "forbidden_hits": list(validation["forbidden_hits"])},
        "review": {"status": "unreviewed", "reviewer_role": None, "label_edited": None, "note": ""},
        "selection_072": {"decision": selection_decision, "source": selection_source},
        "use_restriction": USE_RESTRICTION,
    }


def trainable(rec: dict) -> bool:
    """Only human-reviewed accepted/edited rows without forbidden content feed SFT/RAG."""
    return (rec["review"]["status"] in ("accepted", "edited") and rec["validation"]["schema_ok"]
            and not rec["validation"]["forbidden_hits"] and rec["split"] in ("train", "val", "unselected"))


def apply_review(rec: dict, *, status: str, reviewer_role: str, label_edited=None, note: str = "") -> dict:
    """Review decisions come from a human (reviewer_role is the person's role, never an agent)."""
    if status not in REVIEW_STATUSES[1:] or not reviewer_role or reviewer_role.lower() in ("agent", "automation", "collector", "llm"):
        raise ValueError("Review needs a human reviewer role and a final status")
    if status == "edited":
        check = validate(label_edited)
        if not check["schema_ok"] or check["forbidden_hits"]:
            raise ValueError("Edited label must pass schema and forbidden checks")
    out = json.loads(json.dumps(rec))
    out["review"] = {"status": status, "reviewer_role": reviewer_role,
                     "label_edited": label_edited if status == "edited" else None, "note": note}
    return out


def pilot_sample(rows, n: int = 20, salt: str = "v1108a-pilot") -> list[dict]:
    """Deterministic stratified sample from train rows by (bucket, source_kind), largest remainder."""
    train = [r for r in rows if r["split"] == "train"]
    if len(train) < n:
        raise ValueError("Not enough train rows for the pilot")
    strata = defaultdict(list)
    for r in train:
        strata[(r.get("bucket", ""), r["source_kind"])].append(r)
    keyf = lambda r: sha((salt + r["image_key"]).encode())
    for members in strata.values():
        members.sort(key=keyf)
    quotas = {k: n * len(v) / len(train) for k, v in strata.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    rest = n - sum(alloc.values())
    for k in sorted(quotas, key=lambda k: (-(quotas[k] - alloc[k]), str(k)))[:rest]:
        alloc[k] += 1
    picked = [r for k in sorted(strata, key=str) for r in strata[k][:alloc[k]]]
    return sorted(picked, key=keyf)


DIAG_INPUT_CAP = 8192
DIAG_OUTPUT_CAP = 8192


def boxes_from_annotations(annotations, width: int, height: int, tolerance: float = 0.01) -> list:
    """AI Hub ``bbox_xywh`` in the label frame (D19: label frame == EXIF-applied frame) ->
    normalized [x1, y1, x2, y2]. A box outside the frame beyond ``tolerance`` is a frame mismatch."""
    width, height = float(width), float(height)
    if width <= 0 or height <= 0 or not annotations:
        raise ValueError("Label frame or annotations missing")
    out = []
    for item in annotations:
        x, y, w, h = (float(v) for v in item["bbox_xywh"])
        if w <= 0 or h <= 0 or x < -tolerance * width or y < -tolerance * height \
                or x + w > width * (1 + tolerance) or y + h > height * (1 + tolerance):
            raise ValueError("Box outside the label frame")
        clip = lambda v: min(max(v, 0.0), 1.0)
        out.append([clip(x / width), clip(y / height), clip((x + w) / width), clip((y + h) / height)])
    return out


def diag_payload(base_payload: dict, system: str, user: str, model: str) -> dict:
    """Start from the pinned selection payload (image part, thinking/effort, JSON mode) and swap
    only the prompt text, model and output cap."""
    payload = json.loads(json.dumps(base_payload))
    payload["messages"][0]["content"] = system
    payload["messages"][1]["content"][0]["text"] = user
    payload.update(model=model, max_tokens=DIAG_OUTPUT_CAP)
    if payload.get("reasoning_effort") != "max" or payload.get("response_format") != {"type": "json_object"}:
        raise ValueError("Pinned payload contract changed")
    return payload


def diag_outcome(response, *, image_sha256: str, sent_image_sha256: str, policy: dict) -> dict:
    """Never raises. Cost-known statuses: labeled / validation_failed / incomplete;
    over_reservation_halt carries the excess; anything else keeps the full reservation."""
    from decimal import Decimal
    result = {"image_sha256": image_sha256, "sent_image_sha256": sent_image_sha256,
              "policy_sha256": policy["sha256"], "status": "uncertain_no_retry"}
    try:
        usage = response["usage"]
        prompt_tokens, completion_tokens = usage["prompt_tokens"], usage["completion_tokens"]
        if any(type(v) is not int or v <= 0 for v in (prompt_tokens, completion_tokens)):
            result["error_category"] = "invalid_usage"
            return result
        cost = (Decimal(prompt_tokens) * Decimal(policy["input_price_per_million"])
                + Decimal(completion_tokens) * Decimal(policy["output_price_per_million"])) / 1_000_000
        choice = response["choices"][0]
        result.update(usage={"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
                      observed_cost_upper_usd=str(cost), response_model=response.get("model"),
                      finish_reason=choice.get("finish_reason"))
        if prompt_tokens > policy["input_cap"] or completion_tokens > policy["output_cap"]:
            result.update(status="over_reservation_halt" if cost > Decimal(policy["reserve_usd"]) else "incomplete",
                          halt_campaign=True, error_category="usage_exceeded_cap")
            return result
        if response.get("model") not in policy["response_models"]:
            result.update(status="incomplete", halt_campaign=True, error_category="response_model_changed")
            return result
        if choice.get("finish_reason") != "stop":
            result.update(status="incomplete", error_category="output_truncated"
                          if choice.get("finish_reason") == "length" else "finish_" + str(choice.get("finish_reason")))
            return result
        try:
            label = parse(choice["message"]["content"])
        except (ValueError, TypeError) as error:
            result.update(status="validation_failed", error_category="json_parse", error_type=type(error).__name__,
                          validation={"schema_ok": False, "errors": ["json_parse"], "forbidden_hits": []})
            return result
        check = validate(label)
        result["validation"] = check
        result["label"] = label if check["schema_ok"] else None
        result["status"] = "labeled" if check["schema_ok"] and not check["forbidden_hits"] else "validation_failed"
        return result
    except (KeyError, TypeError, IndexError, ValueError, ArithmeticError) as error:
        result.update(error_type=type(error).__name__)
        result.pop("observed_cost_upper_usd", None)
        result["status"] = "uncertain_no_retry"
        return result
