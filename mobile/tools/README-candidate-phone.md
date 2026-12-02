# Candidate measurement on Galaxy S22+

Run these commands from a checkout containing `export/demo_interim.py` in its pinned
export environment. Convert the three random, two-class FP16 models in a Colab
runtime. Each command writes a model, its sidecar and a numeric comparison.
Keep candidate models separate from the field demo package.

```bash
for candidate in 11s-960 11m-960 11m-1280; do
    python -m export.demo_interim --random --candidate "$candidate" --out "$VM_OUT/$candidate"
done
```

The measurement build is `org.nova508.ondevice`. Keep the same S22+, build,
FP16 artifact and synthetic input for each candidate's three repetitions. Set the
input clip to at least 130 frames, with enough duration for warmup. Start each
repetition only after the device reports thermal status 0. Keep camera overlay
off for this file-input model timing. The operator controls installation and
phone access.

```bash
python -m mobile.tools.phone_session run --serial "$S22" --preserve-logcat \
  --model "$MODEL" --input "$SYNTH_CLIP" --out "$NEW_RUN_OUT" \
  --extra mode=measure --extra input=file_video --extra "input_path=$(basename "$SYNTH_CLIP")" \
  --extra "model=$(basename "$MODEL")" --extra accel=gpu --extra data_origin=synthetic \
  --extra warmup_frames=10 --extra warmup_min_s=0 --extra measure_frames=100 --extra overlay=false

python -m mobile.tools.phone_candidates --candidate 11s-960 --artifact-sha256 "$MODEL_SHA" \
  --session "$SESSION1" --session "$SESSION2" --session "$SESSION3" --tiles 1
```

The summary reads model time only from measured frames, requires 100 or more
per session, and checks the device, artifact, input size, initial thermal status,
normal completion, and GPU evidence. It uses the median of the three session
p50s. For tiled inference pass the tile count to multiply the model time. The
gate passes at 200 ms or below. The tile result is a model-time estimate and
does not include frame subdivision or merging.

Use the same single-model command with `--candidate 11s-640` or
`--candidate 11s-960` for the interim models. Supply the SHA of the exact
FP16 artifact being timed. Keep each candidate's model/sidecar and clip
filenames unique on the phone. The preserve-logcat option reads the new app
process's logs from the run start and leaves the device log intact.

For the three-candidate gate, measure the reference frame **before letterboxing**
in the field path. CameraSource requests 1920×1080, allows CameraX fallback,
and rotates the bitmap. Use an actual frame's `frames.jsonl.src.h` and `src.w`
in that order. For 1080p landscape video the demo decodes a 960×540 frame
for 640/960 models and a 1280×720 frame for a 1280 model. Source resolution
and rotation can change those sizes. Use the same agreed camera
reference size across the three candidates.

```bash
python -m mobile.tools.phone_gate --reference-image-size "$HEIGHT" "$WIDTH" \
  --run 11s-960 "$S960_SHA" "$S960_1" "$S960_2" "$S960_3" \
  --run 11m-960 "$M960_SHA" "$M960_1" "$M960_2" "$M960_3" \
  --run 11m-1280 "$M1280_SHA" "$M1280_1" "$M1280_2" "$M1280_3" \
  --output "phone_gate_${DATE}.json"
```

The tool writes a new local file for the operator to review and publish
under `e02v2/status/`. It reads all nine source sessions and calculates tile
counts at 25% overlap, including the edge tiles. A 1080×1920 reference gives
6 tiles at 960 and 2 at 1280. Over-limit measurements remain in the JSON
so the selection step can apply its whole-image and tiled rules.

If the approved candidate plan contains `include_11s_640: true`, also convert
`--random --candidate 11s-640` and collect its three sessions on the same phone.
Pass `--approval "$APPROVAL"` to `phone_gate` and add
`--run 11s-640 "$S640_SHA" "$S640_1" "$S640_2" "$S640_3"` alongside the other
three groups. The four-candidate report lists 11s-640, 11s-960, 11m-960 and
11m-1280 in selection order. At 1080×1920 the 640 model uses eight tiles, so a
25 ms median meets the 200 ms tiled limit. An omitted or false approval key
retains the three-candidate report format.

For a host comparison, give `rehearse_video --models` two local model files.
For a device comparison, pass two local APKs via `--apks`.

The publication watcher converts from this checkout by default. Use `--converter`
to select another checkout. To build an APK, pass `--reference` with a local copy
of the authorized reference publication and `--app-revision` with a Git revision
that resolves in the app checkout. Supply the publication and model artifacts
separately. See [the Android demo guide](../DEMO.md) for the synthetic build.
