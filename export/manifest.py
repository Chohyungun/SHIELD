"""export manifest · 산출물별 sidecar · 모델 식별 4요소.

- sidecar 는 산출물 파일마다 하나(`<stem>_<precision>.json`, 게이트 C2).
- 모델 식별 4요소 (model_id, model_version, artifact_sha256, class_map_version) 를 sidecar →
  측정 세션 header → D 이벤트 model 블록이 같은 값으로 나른다(게이트 X1). 앱(Kotlin) 도 같은 사상.
- manifest · sidecar 에는 파일명만 남기고 절대경로 · Drive ID 를 넣지 않는다.
- sidecar v2(검증 규칙): 사건 v0.2 를 만들 수 있는 판. `model_io: {version: v0.1, geometry_golden_sha256}`,
  `class_map_sha256`(E 등록 맵 파일), `classes: [{index, category_id, name_en}]`(E 맵 사본에서 읽음),
  `output.box_units ∈ {input_px, normalized_input}`, `input.frame: exif_applied`. `contract_version` 문자열은
  B 레코드 문자열(`nova508.model_io/v0`)을 그대로 둔다 — `nova508.model_io/v0.1` 이라는 문자열은 쓰지 않는다.
  v1 sidecar 는 측정에만 쓰고 사건을 만들지 않는다(앱).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import yaml

IDENTITY_KEYS = ("model_id", "model_version", "artifact_sha256", "class_map_version")
D_PRECISIONS = {"fp32", "fp16", "int8"}
D_DELEGATES = {"nnapi", "gpu", "cpu", "other"}

# 기하 골든 v0.1(91eadbd configs/train/geometry_golden_v01.json) — sidecar v2 model_io 블록이 가리키는 판
MODEL_IO_VERSION = "v0.1"
GEOMETRY_GOLDEN_SHA256 = "c803ae7bd8b01cde3a91338d7fa1d82a71de6a99825536138a454ef98ae554f1"
BOX_UNITS = {"input_px": "input_pixels", "normalized_input": "normalized"}  # v2 이름 → 후처리 coords
# E 등록 클래스 맵 사본(e93faa6 server/class_maps/, 바이트 그대로). 읽기 전에 sha256 을 대조한다.
CLASS_MAP_DIR = Path(__file__).resolve().parent / "class_maps"
CLASS_MAPS = {
    "e01-scratch-nc1-v1": ("e01-scratch-nc1-v1.yaml",
                           "a73af2e96717a807e01c57e9be5c9b00b60bd195a85c62e67bc36e3c3fa7765c"),
    "synth-cmap-0": ("synth-cmap-0.yaml",
                     "3a21313373446370ba3c5d6d84c7872bfedc8f4f87f2781fd23689bddef4bf63"),
}


class UnregisteredClassMap(ValueError):
    """E 에 등록되지 않은 클래스 맵(예: M507 m507-scratch-nc1) — sidecar v2 · 사건을 만들지 않는다."""


def load_class_map(version: str) -> dict:
    """E 맵 사본을 sha256 대조 뒤 읽는다 → {version, sha256, classes: [(det_index, aihub_id, name_en)]}."""
    if version not in CLASS_MAPS:
        raise UnregisteredClassMap(f"class map {version!r} is not registered by the server (E)")
    name, sha = CLASS_MAPS[version]
    data = (CLASS_MAP_DIR / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ArtifactMismatch(f"class map copy {name}: sha256 differs from the registered file")
    doc = yaml.safe_load(data.decode("utf-8"))
    if doc.get("class_map_version") != version:
        raise ValueError(f"{name}: class_map_version {doc.get('class_map_version')!r} != {version!r}")
    rows = sorted((int(c["det_index"]), int(c["aihub_id"]), str(c["name_en"])) for c in doc["classes"])
    if [r[0] for r in rows] != list(range(len(rows))):
        raise ValueError(f"{name}: det_index must be 0..nc-1")
    if "nc" in doc and int(doc["nc"]) != len(rows):
        raise ValueError(f"{name}: nc {doc['nc']} != {len(rows)} rows")
    return {"version": version, "sha256": sha, "classes": rows}


def sidecar_classes(version: str, nc: int) -> list[dict]:
    """sidecar v2 classes: E 등록 맵의 행 그대로(index = det_index, category_id = aihub_id)."""
    rows = load_class_map(version)["classes"]
    if len(rows) != nc:
        raise ValueError(f"class map {version}: {len(rows)} classes != model nc {nc}")
    return [{"index": i, "category_id": cid, "name_en": name} for i, cid, name in rows]


V1_COORDS = ("input_pixels", "normalized")


def output_coords(output: Mapping, sidecar_version: int) -> str:
    """sidecar output → 후처리 coords(input_pixels · normalized). 앱 `ModelSidecar.outputCoords` 와 같은 판정(검증 규칙):

    - 판 2: `box_units ∈ {input_px, normalized_input}` 이고 `coords` 가 없어야 한다.
    - 판 1: `coords ∈ {input_pixels, normalized}` 이고 `box_units` 가 없어야 한다(기본값 없음).
    - 그 밖(두 키 함께 · 둘 다 없음 · 모르는 값 · 모르는 판)은 거부. 두 언어의 대조 사례는
      `mobile/app/src/test/resources/sidecar_coords_cases.json`.
    """
    has_units, has_coords = "box_units" in output, "coords" in output
    if sidecar_version == 2:
        if has_coords or not has_units:
            raise ValueError("sidecar v2 output needs box_units and no coords")
        if output["box_units"] not in BOX_UNITS:
            raise ValueError(f"unsupported box_units: {output['box_units']!r}")
        return BOX_UNITS[output["box_units"]]
    if sidecar_version == 1:
        if has_units or not has_coords:
            raise ValueError("sidecar v1 output needs coords and no box_units")
        if output["coords"] not in V1_COORDS:
            raise ValueError(f"unsupported output coords: {output['coords']!r}")
        return output["coords"]
    raise ValueError(f"unsupported sidecar_version {sidecar_version!r}")


class ArtifactMismatch(ValueError):
    """sidecar 의 artifact_sha256 과 파일이 다르다."""


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: str | os.PathLike, obj: Mapping) -> str:
    """정렬 · UTF-8 로 쓰고 sha256 을 돌려준다."""
    data = (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def identity(block: Mapping) -> tuple[str, str, str, str]:
    return tuple(block[k] for k in IDENTITY_KEYS)  # type: ignore[return-value]


def d_precision(precision: str) -> str:
    """산출물 정밀도(fp32 · fp16 · int8 · int8io) → D 스키마 precision(fp32 · fp16 · int8)."""
    return "int8" if precision.startswith("int8") else precision


def build_sidecar(artifact: Path, *, family: str, model_version: str, class_map_version: str,
                  contract_version: str, precision: str, input_spec: Mapping,
                  output_spec: Mapping, classes: list, thresholds: Mapping,
                  sidecar_version: int = 1) -> dict:
    return sidecar_doc(artifact.name, sha256_file(artifact), artifact.stat().st_size, family=family,
                       model_version=model_version, class_map_version=class_map_version,
                       contract_version=contract_version, precision=precision, input_spec=input_spec,
                       output_spec=output_spec, classes=classes, thresholds=thresholds,
                       sidecar_version=sidecar_version)


def anchors(h: int, w: int) -> int:
    """raw 출력 앵커 수 A = (H/8)(W/8) + (H/16)(W/16) + (H/32)(W/32)(model_io v0.1 §6)."""
    return sum((h // s) * (w // s) for s in (8, 16, 32))


def sidecar_doc(artifact_file: str, artifact_sha256: str, artifact_bytes: int, *, family: str,
                model_version: str, class_map_version: str, contract_version: str, precision: str,
                input_spec: Mapping, output_spec: Mapping, classes: list, thresholds: Mapping,
                sidecar_version: int = 1) -> dict:
    """sidecar 사전(파일 없이). v2 는 앱이 거부하는 조건(box_units · frame · shape · classes)을 여기서 먼저 막는다."""
    doc = {
        "sidecar_version": sidecar_version,
        "model_id": f"{family}-{precision}",
        "model_version": model_version,
        "artifact_sha256": artifact_sha256,
        "class_map_version": class_map_version,
        "family": family,
        "artifact_file": artifact_file,
        "artifact_bytes": int(artifact_bytes),
        "contract_version": contract_version,
        "precision": precision,
        "input": dict(input_spec),
        "output": dict(output_spec),
        "classes": classes,
        "thresholds": dict(thresholds),
    }
    if sidecar_version == 1:
        return doc
    if sidecar_version != 2:
        raise ValueError(f"sidecar_version {sidecar_version}")
    out, inp = doc["output"], doc["input"]
    if out.get("kind") != "raw" or out.get("box_units") not in BOX_UNITS or "coords" in out:
        raise ValueError("sidecar v2 needs output.kind raw and output.box_units (input_px | normalized_input)")
    if inp.get("frame") != "exif_applied":
        raise ValueError("sidecar v2 needs input.frame exif_applied (D19)")
    nc = len(classes)
    if list(out.get("shape", [])) != [1, 4 + nc, anchors(inp["h"], inp["w"])]:
        raise ValueError(f"sidecar v2 output shape {out.get('shape')} != [1, {4 + nc}, A]")
    if classes != sidecar_classes(class_map_version, nc):
        raise ValueError("sidecar v2 classes must be the registered class map rows")
    doc["class_map_sha256"] = load_class_map(class_map_version)["sha256"]
    doc["model_io"] = {"version": MODEL_IO_VERSION, "geometry_golden_sha256": GEOMETRY_GOLDEN_SHA256}
    return doc


def verify_sidecar(artifact: str | os.PathLike, sidecar: str | os.PathLike) -> dict:
    side = json.loads(Path(sidecar).read_text(encoding="utf-8"))
    actual = sha256_file(artifact)
    if side["artifact_sha256"] != actual:
        raise ArtifactMismatch(f"{Path(artifact).name}: sidecar {side['artifact_sha256'][:12]}… "
                               f"!= file {actual[:12]}…")
    return side


def header_model_block(sidecar: Mapping, file_bytes: int) -> dict:
    """측정 세션 header 의 model 블록(앱 · Mac 도구 공통 사상)."""
    block = {k: sidecar[k] for k in IDENTITY_KEYS}
    block.update(file=sidecar["artifact_file"], bytes=int(file_bytes),
                 precision=sidecar["precision"], contract_version=sidecar["contract_version"],
                 input_hw=[sidecar["input"]["h"], sidecar["input"]["w"]],
                 output_kind=sidecar["output"]["kind"])
    return block


def event_model_block(header_model: Mapping, runtime: str, delegate: str) -> dict:
    """D 검사 이벤트 스키마 v0 의 model 블록. input_size 는 D 규약대로 [w, h]."""
    if delegate not in D_DELEGATES:
        raise ValueError(f"delegate {delegate!r} not in D schema v0 {sorted(D_DELEGATES)}")
    precision = d_precision(header_model["precision"])
    if precision not in D_PRECISIONS:
        raise ValueError(f"precision {precision!r} not in D schema v0")
    h, w = header_model["input_hw"]
    block = {k: header_model[k] for k in IDENTITY_KEYS}
    block.update(precision=precision, input_size=[w, h], runtime=runtime, delegate=delegate)
    return block


def check_no_abs_paths(obj) -> None:
    """manifest 류 객체 안에 절대경로 · 홈 경로 문자열이 없는지 확인한다."""
    home = str(Path.home())
    if isinstance(obj, str):
        if obj.startswith(("/", "~")) or home in obj:
            raise ValueError(f"absolute path in manifest: {obj[:80]!r}")
    elif isinstance(obj, Mapping):
        for v in obj.values():
            check_no_abs_paths(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            check_no_abs_paths(v)


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True, timeout=10).stdout
        return out.stdout.strip() + ("+dirty" if dirty.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def host_info() -> dict:
    return {"system": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "python": platform.python_version(),
            "host_kind": "colab" if "COLAB_RELEASE_TAG" in os.environ else "local"}


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
