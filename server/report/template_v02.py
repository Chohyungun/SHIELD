"""저장된 v0.2 정규 본문, 클래스 맵, 지식표로 검사 보고서를 만든다.

정규 입력과 본문 지문, 촬영 시각의 UTC 오프셋, 클래스 맵, 지식표가 같으면
보고서 바이트도 같다. 골든 시험으로 출력이 달라지지 않았는지 확인한다.

관찰 결과, 가능한 원인, 추가 확인, 조치 후보 순으로 쓴다. 검출이 있어도
근거가 부족하면 원인은 미상, 조치는 보류로 표시한다. 이미지와 ROI는 읽지 않는다.
박스 면적을 결함 면적으로 해석하거나 픽셀을 실제 치수로 환산하지 않는다.
규격 판단이나 RGB만으로 시공 원인을 확정하는 데 쓰지 않는다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from server.classmap import ClassMap
from server.queries import local_capture_time
from server.report.knowledge import Knowledge

TEMPLATE_VERSION = "report_template/v0.2"
GENERATOR = "template_v02"
AUTHOR = "system:template_v02"
SECTION_KEYS = ("observations", "causes", "checks", "actions")
SECTION_TITLES = {
    "observations": "1. 관찰 결과",
    "causes": "2. 가능한 원인",
    "checks": "3. 추가 확인",
    "actions": "4. 근거 있는 조치 후보",
}
HOLD_LINE = "- 판독 보류 — 재촬영 · 육안 확인 뒤 작성"
HOLD_REASON_KO = {
    "blur": "흐림", "occlusion": "가림", "low_light": "저조도",
    "overexposed": "과노출", "camera_error": "카메라 오류",
    "low_confidence": "낮은 신뢰도", "stream_lost": "입력 끊김", "other": "기타",
}
SOURCE_KO = {
    "phone_camera_airborne": "드론 탑재 폰 카메라(비행 중)",
    "phone_camera_handheld": "손에 든 폰 카메라(지상)",
    "file_replay": "파일 재생(측정 · 재현용)",
    "synthetic": "합성",
    "phone_camera": "폰 카메라(v0 호환 값)",
    "drone_stream": "드론 영상 수신(v0 호환 값)",
}
TIME_BASIS_KO = {
    "camera_frame_received": "프레임 수신 시각(폰 시계)",
    "replay_frame_read": "파일 프레임 읽기 시각(폰 시계)",
    "synthetic": "합성 프레임 기준 시각",
}
SCOPE_KO = {
    "full": "원본 이미지를 서버가 받는다",
    "roi": "검출 영역(ROI) 이미지만 서버가 받는다",
    "metadata": "이미지 미전송: 구조화 결과만으로 작성",
}
BASE_CHECKS = (
    "검사자 육안 확인",
    "같은 구역을 다른 각도에서 다시 촬영할지 검토",
    "도료 종류 · 도막 두께 · 환경(습도) 기록 확보",
)
METADATA_CHECK = "원본 이미지 확인 필요(서버에 이미지 없음)"

_env = Environment(
    loader=FileSystemLoader(Path(__file__).resolve().parent / "templates"),
    undefined=StrictUndefined,
    autoescape=False,  # 마크다운 원문을 만든다. 웹 화면이 출력할 때 이스케이프한다
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
)


@dataclass(frozen=True)
class ReportDraft:
    header_md: str
    sections: dict[str, str]
    facts: dict
    template_version: str
    knowledge_sha256: str
    class_map_digest: str


def _num(v: float) -> str:
    return f"{v:g}"


def _bbox(b) -> str:
    # 좌표는 정규화할 때 소수 3자리로 반올림한다. 화면에는 그대로 쓴다.
    return "[" + ", ".join(repr(float(v)) for v in b) + "]"


def build_facts(norm: dict, *, body_sha256: str, tz_offset_min: int, class_map: ClassMap,
                knowledge: Knowledge) -> dict:
    cap, model, pp = norm["capture"], norm["model"], norm["postprocess"]
    dets = norm["detections"]

    def label(ci: int, cat: int) -> str:
        return f"{class_map.name(ci)}(class_index {ci} · category {cat})"

    by_class: dict[int, dict] = {}
    for d in dets:
        c = by_class.setdefault(d["class_index"], {"category_id": d["category_id"], "count": 0,
                                                   "max_score": 0.0})
        c["count"] += 1
        c["max_score"] = max(c["max_score"], d["score"])
    classes = []
    for ci in sorted(by_class):
        cat = by_class[ci]["category_id"]
        classes.append({
            "name": class_map.name(ci),
            "causes": [_cand(e) for e in knowledge.find(cat, "cause")],
            "actions": [_cand(e) for e in knowledge.find(cat, "action")],
        })
    zone = cap["zone_id"]
    if cap.get("block_id"):
        zone += f" · 블록 {cap['block_id']}"
    if cap.get("project_id"):
        zone += f" · 프로젝트 {cap['project_id']}"
    policy = norm["transfer"]["policy"]
    checks = list(BASE_CHECKS) if dets else ["해당 없음(검출 없음)"]
    if dets and policy == "metadata":
        checks.append(METADATA_CHECK)
    w, h = model["input_size"]
    return {
        "template_version": TEMPLATE_VERSION,
        "event_id": norm["event_id"],
        "synthetic": norm["data_origin"] == "synthetic",
        "virtual_site": norm["site"]["kind"] == "virtual",
        "site_label": norm["site"]["site_id"]
        + (" (가상 사일로)" if norm["site"]["kind"] == "virtual" else ""),
        "zone_label": zone,
        "captured_local": local_capture_time(cap["captured_at"], tz_offset_min),
        "time_basis": cap["time_basis"],
        "event_time_label": TIME_BASIS_KO[cap["time_basis"]],
        "source_label": SOURCE_KO[cap["source"]],
        "model_label": (f"{model['model_id']} / {model['model_version']} · sha256 "
                        f"{model['artifact_sha256'][:12]} · {model['precision']} · "
                        f"{model['runtime']}/{model['delegate']} · 입력 {w}×{h} · 클래스 맵 "
                        f"{model['class_map_version']}"),
        "postprocess_label": (f"score ≥ {_num(pp['score_threshold'])} · NMS IoU "
                              f"{_num(pp['nms_iou'])} · 최대 {pp['max_det']}건"),
        "policy": policy,
        "scope_label": SCOPE_KO[policy],
        "fingerprints_label": (f"본문 sha256 {body_sha256[:12]} · 지식표 sha256 "
                               f"{knowledge.sha256[:12]} · 클래스 맵 digest "
                               f"{class_map.digest[:12]}"),
        "hold": norm["hold"]["flag"],
        "hold_reasons_label": ", ".join(f"{HOLD_REASON_KO[r]}({r})"
                                        for r in norm["hold"]["reasons"]),
        "hold_line": HOLD_LINE,
        "detections": [
            {"idx": i, "class_label": label(d["class_index"], d["category_id"]),
             "score": f"{d['score']:.3f}", "bbox": _bbox(d["bbox_xywh"])}
            for i, d in enumerate(dets)
        ],
        "by_class": [
            {"class_label": label(ci, by_class[ci]["category_id"]),
             "count": by_class[ci]["count"], "max_score": f"{by_class[ci]['max_score']:.3f}"}
            for ci in sorted(by_class)
        ],
        "no_detection_label": (f"검출 없음 — 모델 {model['model_id']} / {model['model_version']}, "
                               f"후처리 score ≥ {_num(pp['score_threshold'])} 기준. 이 조건에서 "
                               f"찾지 못했다는 뜻이며 결함이 없다는 판정이 아니다."),
        "classes": classes,
        "checks": checks,
        "knowledge_sha256": knowledge.sha256,
        "class_map_digest": class_map.digest,
    }


def _cand(e) -> str:
    return f"{e.text} ({e.citation()})" + (" [합성 항목]" if e.synthetic else "")


_BLANKS = re.compile(r"\n{3,}")


def _clean(text: str) -> str:
    lines = [ln.rstrip() for ln in text.split("\n")]
    return _BLANKS.sub("\n\n", "\n".join(lines)).strip("\n") + "\n"


def generate(facts: dict) -> ReportDraft:
    mod = _env.get_template("report_v02.md.j2").module
    sections = {k: _clean(str(getattr(mod, k)(facts))) for k in SECTION_KEYS}
    return ReportDraft(
        header_md=_clean(str(mod.header(facts))),
        sections=sections,
        facts=facts,
        template_version=TEMPLATE_VERSION,
        knowledge_sha256=facts["knowledge_sha256"],
        class_map_digest=facts["class_map_digest"],
    )


def render_document(header_md: str, sections: dict[str, str]) -> str:
    parts = [header_md.rstrip("\n")]
    for k in SECTION_KEYS:
        parts.append(f"## {SECTION_TITLES[k]}\n\n{sections[k].strip(chr(10))}")
    return "\n\n".join(parts) + "\n"
