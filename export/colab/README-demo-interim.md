# Interim YOLO11s 640 phone export

Use the E01 conversion environment in `requirements-e01.txt` and choose a
new output directory. The random smoke run needs no trained weights. For a
trained run, use the approved checkpoint and its SHA-256 from the sealed
`val_report.json`. The checkpoint holds the raw EMA state dict at the top
level. Keep it in the runtime or an approved read-only location. Neither run
downloads model weights.

```bash
python -m export.demo_interim --random --out "$VM_OUT/random-smoke"
python -m export.demo_interim --checkpoint "$EMA" --checkpoint-sha256 "$EMA_SHA" \
  --reference "$SEALED_VAL50" \
  --approval "$APPROVED_ROOTS" --out "$VM_OUT/trained"
```

`APPROVED_ROOTS` is an untracked YAML with the applicable approval record and
`approved_roots` containing only the authorized checkpoint and sealed phone
reference locations. The pinned val50 publication is
`exports/e01_phone/phone-ref-e01-20261127b`. The export verifies the seal and
recomputes its FP16 reference using the same 50 original image bytes and
operating point. The old labels are used by reference when comparing on the
phone. This val50 reference is a scratch evaluation aid and does not estimate
flaking accuracy.

The output's `embed/` contains the FP16 model and its sidecar. Check
`comparisons.json`, `reference_fp16.json` and `export_manifest.json` before
using the conversion. Keep only the conversion products and comparison records.
Run `mobile/tools/build_interim_demo.sh` with an approved app revision present
in the local checkout, the conversion output directory, and a new directory
under `~/nova508_data/builds/`. Installation and phone validation require
build approval. Random smoke builds are test artifacts.
