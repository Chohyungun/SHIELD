#!/usr/bin/env bash
# Build a reviewed commit with precisely one verified model pair in its demo APK.
set -euo pipefail

live=""
if [[ ${1-} == --live-preview ]]; then
    live=${2-}
    [[ $live == plain || $live == 2of3 ]] || { echo "Invalid live preview" >&2; exit 2; }
    shift 2
fi

if [[ $# != 3 && $# != 4 && $# != 6 ]]; then
    echo "Usage: $0 [--live-preview plain|2of3] <app-commit> <conversion> <new-build-dir> [display-percent|auto [0.40|0.50|0.60|0.70 aware|agnostic]]" >&2
    exit 2
fi
threshold=${4-}
nms_iou=${5-}
nms_mode=${6-}
if [[ $# == 6 ]]; then
    [[ $nms_iou =~ ^0\.[4567]0$ && $nms_mode =~ ^(aware|agnostic)$ ]] || { echo "Invalid NMS policy" >&2; exit 2; }
    if [[ $threshold == auto ]]; then threshold=""; elif [[ ! $threshold =~ ^(5|[1-4][05]|50|70)$ ]]; then
        echo "Invalid profile display percent" >&2; exit 2
    fi
elif [[ $# == 4 && ! $threshold =~ ^(25|50|70)$ ]]; then
    echo "Default display threshold must be 25, 50 or 70" >&2; exit 2
fi

repo_dir="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
app_commit="$(git -C "$repo_dir" rev-parse --verify "$1^{commit}")"
python_bin="${NOVA508_PYTHON:-python3}"
conversion_dir="$2"
build_dir="$("$python_bin" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$3")"

"$python_bin" - "$conversion_dir" "$build_dir" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import sys

source = Path(sys.argv[1]).resolve()
target = Path(sys.argv[2]).resolve()
approved = Path.home().joinpath("nova508_data", "builds").resolve()
if target == approved or not target.is_relative_to(approved):
    raise SystemExit("output must be a new directory below ~/nova508_data/builds/")
sidecars = list((source / "embed").glob("*.json"))
if len(sidecars) != 1:
    raise SystemExit("conversion output must have one embed sidecar")
sidecar = sidecars[0]
model = sidecar.with_suffix(".tflite")
sidecar_bytes = sidecar.read_bytes()
doc = json.loads(sidecar_bytes)
manifest_bytes = (source / "export_manifest.json").read_bytes()
report = json.loads(manifest_bytes)
comparisons = source / "comparisons.json"
if hashlib.sha256(comparisons.read_bytes()).hexdigest() != report["comparison_sha256"]:
    raise SystemExit("comparison report does not match the conversion manifest")
verdicts = json.loads(comparisons.read_text())
if not verdicts or not all(entry["verdict"]["pass"] is True for entry in verdicts.values()):
    raise SystemExit("conversion numeric gate did not pass")
model_source = report["source"]
kind = model_source["kind"]
if kind not in {"trained", "random_smoke", "e02v2_raw"}:
    raise SystemExit("unknown conversion source kind")
if kind == "random_smoke" and "smoke" not in target.name:
    raise SystemExit("random smoke builds need smoke in the output directory name")
if kind == "e02v2_raw":
    seal = json.loads((source / "COMPLETE.json").read_bytes())
    if (seal.get("manifest_sha256") != hashlib.sha256(manifest_bytes).hexdigest()
            or report.get("sidecar_sha256") != hashlib.sha256(sidecar_bytes).hexdigest()
            or set(verdicts) != {"export_bridge", "onnx_fp32", "tflite_fp16"}
            or model_source.get("class_map_version") != doc.get("class_map_version")
            or model_source.get("class_map_sha256") != doc.get("class_map_sha256")):
        raise SystemExit("sealed E02v2 conversion does not match the embedded model")
with model.open("rb") as stream:
    model_sha = hashlib.file_digest(stream, "sha256").hexdigest()
size = doc["input"]["h"]
anchors = sum((size // stride) ** 2 for stride in (8, 16, 32))
if (doc["artifact_file"] != model.name or doc["sidecar_version"] != 2
        or doc["artifact_sha256"] != model_sha or report["model_sha256"] != model_sha
        or report["model_id"] != doc["model_id"] or report["sidecar"] != sidecar.name
        or doc["precision"] != "fp16" or size not in (640, 960, 1280) or doc["input"]["w"] != size
        or doc["output"]["shape"] != [1, 6, anchors]):
    raise SystemExit("model, sidecar and conversion manifest differ")
target.mkdir(parents=True, exist_ok=False)
embed = target / "embed"
embed.mkdir()
shutil.copyfile(model, embed / model.name)
(embed / sidecar.name).write_bytes(sidecar_bytes)
print(f"Model {doc['model_id']}  {model_sha}")
PY

mkdir "$build_dir/source"
git -C "$repo_dir" archive "$app_commit" export mobile tests | tar -x -C "$build_dir/source"
(
    cd "$build_dir/source"
    "$python_bin" -m export.demo_bundle build --out mobile/app/build/demoBundle
    "$python_bin" -m export.demo_bundle verify --out mobile/app/build/demoBundle
    cd mobile
    set -- "-Pnova508.embedModelDir=$build_dir/embed"
    if [[ -n ${NOVA508_REPORT6_DIR:-} || -n ${NOVA508_REPORT6_PINS:-} ]]; then
        : "${NOVA508_REPORT6_DIR:?Report6 package directory required}" "${NOVA508_REPORT6_PINS:?Report6 pins SHA required}"
        set -- "$@" "-Pnova508.report6Dir=$NOVA508_REPORT6_DIR" "-Pnova508.report6Pins=$NOVA508_REPORT6_PINS"
    fi
    if [[ -n ${NOVA508_DEMO_VERSION_CODE:-} ]]; then
        set -- "$@" "-Pnova508DemoVersionCode=$NOVA508_DEMO_VERSION_CODE"
    fi
    if [[ -n "$live" ]]; then set -- "$@" "-Pnova508DemoLivePreview=$live"; fi
    if [[ -n "$threshold" ]]; then
        set -- "$@" "-Pnova508DemoDefaultThreshold=$threshold"
    fi
    if [[ -n "$nms_mode" ]]; then
        set -- "$@" "-Pnova508DemoNmsIou=$nms_iou" "-Pnova508DemoNmsMode=$nms_mode"
    fi
    NOVA508_GIT_COMMIT="$app_commit" ./gradlew --offline --no-daemon "$@" testDemoUnitTest assembleDemo
)
apk="$build_dir/source/mobile/app/build/outputs/apk/demo/app-demo.apk"
test -f "$apk"
shasum -a 256 "$apk"
