"""export manifest · 산출물별 sidecar · 모델 식별 4요소.

- 모델 산출물마다 `<stem>_<precision>.json` sidecar 파일 하나를 쓴다.
- sidecar, 측정 세션 헤더와 이벤트 `model`은 같은 식별값을 쓴다. Kotlin 앱도
  `model_id`, `model_version`, `artifact_sha256`, `class_map_version`을 그대로 전달한다.
- manifest · sidecar 에는 파일명만 남기고 절대경로 · Drive ID 를 넣지 않는다.
- sidecar v2는 사건 v0.2를 만들 때 쓰는 판이다. `model_io: {version: v0.1, geometry_golden_sha256}`,
  `class_map_sha256`과 `classes: [{index, category_id, name_en}]`은 등록 클래스 맵에서 가져온다.
  `output.box_units`는 `input_px` 또는 `normalized_input`이고 `input.frame`은 `exif_applied`다.
  `contract_version`에는 학습 결과와 같은 `nova508.model_io/v0`을 쓴다.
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

# sidecar v2의 model_io는 configs/train/geometry_golden_v01.json의 고정 지문을 쓴다.
MODEL_IO_VERSION = "v0.1"
GEOMETRY_GOLDEN_SHA256 = "c803ae7bd8b01cde3a91338d7fa1d82a71de6a99825536138a454ef98ae554f1"
BOX_UNITS = {"input_px": "input_pixels", "normalized_input": "normalized"}  # v2 이름 → 후처리 coords
# server/class_maps/에 등록한 파일의 사본이다. 읽기 전에 원본의 SHA-256과 대조한다.
CLASS_MAP_DIR = Path(__file__).resolve().parent / "class_maps"
E02_PHONE_CLASS_MAP = "e02-scratch-flaking-nc2-v1"
PHONE_CLASS_MAPS = {
    E02_PHONE_CLASS_MAP: ("e02-scratch-flaking-v1.yaml",
                          "8705d93abbe211a0ffb2e3d08b7b5bfbd4ec7f3e5d592397e5fa2f56461e9376"),
}
CLASS_MAPS = {
    "e01-scratch-nc1-v1": ("e01-scratch-nc1-v1.yaml",
                           "a73af2e96717a807e01c57e9be5c9b00b60bd195a85c62e67bc36e3c3fa7765c"),
    "synth-cmap-0": ("synth-cmap-0.yaml",
                     "df33aca11aaa4a8ffa350ed300ee8f6a69119c5e3ddf90b7601717905222c0d2"),
}


class UnregisteredClassMap(ValueError):
    """서버 미등록 클래스 맵의 산출물은 측정용이며 sidecar v2와 검사 사건을 발행할 수 없다."""


def load_class_map(version: str) -> dict:
    """server/class_maps의 등록본과 지문이 같은 export/class_maps 사본을 읽는다."""
    maps = {**CLASS_MAPS, **PHONE_CLASS_MAPS}
    if version not in maps:
        # 중간 과제의 m507-scratch-nc1처럼 등록 목록에 없는 맵은 측정에만 쓴다.
        raise UnregisteredClassMap(f"class map {version!r} is not registered by the server (E)")
    name, sha = maps[version]
    data = (CLASS_MAP_DIR / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ArtifactMismatch(f"class map copy {name}: sha256 differs from the registered file")
    doc = yaml.safe_load(data.decode("utf-8"))
    source_version = "e02-scratch-flaking-v1" if version == E02_PHONE_CLASS_MAP else version
    if doc.get("class_map_version") != source_version:
        raise ValueError(f"{name}: class_map_version {doc.get('class_map_version')!r} != {version!r}")
    rows = sorted((int(c["det_index"]), int(c["aihub_id"]), str(c["name_en"])) for c in doc["classes"])
    if [r[0] for r in rows] != list(range(len(rows))):
        raise ValueError(f"{name}: det_index must be 0..nc-1")
    if "nc" in doc and int(doc["nc"]) != len(rows):
        raise ValueError(f"{name}: nc {doc['nc']} != {len(rows)} rows")
    return {"version": version, "sha256": sha, "classes": rows}


def sidecar_classes(version: str, nc: int) -> list[dict]:
    """서버 등록 맵의 det_index와 aihub_id를 sidecar v2의 index와 category_id에 넣는다."""
    rows = load_class_map(version)["classes"]
    if len(rows) != nc:
        raise ValueError(f"class map {version}: {len(rows)} classes != model nc {nc}")
    return [{"index": i, "category_id": cid, "name_en": name} for i, cid, name in rows]


V1_COORDS = ("input_pixels", "normalized")


def output_coords(output: Mapping, sidecar_version: int) -> str:
    """앱의 `ModelSidecar.outputCoords`와 같은 규칙으로 후처리 좌표 단위를 읽는다.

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
        # 기존 오류문의 D19는 모델 입출력 규약의 EXIF 적용 프레임을 가리킨다.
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
    """server/schemas/inspection_event.v0.schema.json의 model 필드를 만든다. input_size는 [너비, 높이]다."""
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
