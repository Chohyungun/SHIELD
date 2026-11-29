"""Expectation authoring only: no server/parser/canonical imports. Run before implementation."""

import hashlib
import json
import struct
import uuid
import zlib
from copy import deepcopy
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "server/schemas/vectors/events_v02"
OUT.mkdir(parents=True, exist_ok=True)
V0 = "nova508.inspection_event.v0"
V02 = "nova508.inspection_event.v0.2"
PLAN = json.loads((OUT / "authoring_plan.json").read_text())


def base(case_id, version=V02):
    cap = {
        "captured_at": "2026-11-11T18:00:00.123456+09:00",
        "source": "phone_camera_handheld",
        "project_id": None,
        "block_id": None,
        "zone_id": "E01-SYN-01",
        "frame_index": 0,
        "media_ref": None,
        "source_ref": None,
    }
    if version == V02:
        cap["time_basis"] = "camera_frame_received"
    return {
        "schema_version": version,
        "event_id": str(uuid.uuid5(uuid.NAMESPACE_URL, "E1111a:" + case_id)),
        "data_origin": "synthetic",
        "site": {"site_id": "silo-golden", "kind": "virtual"},
        "device": {"device_id": "dev-golden-01", "model": None, "app_version": "golden-v02"},
        "capture": cap,
        "image": {
            "sha256": "a" * 64,
            "width": 640,
            "height": 480,
            "content_type": "image/jpeg",
            "bytes": 1234,
        },
        "model": {
            "model_id": "e01-yolo11n-scratch",
            "model_version": "golden-v02",
            "artifact_sha256": "b" * 64,
            "precision": "fp32",
            "input_size": [640, 640],
            "runtime": "golden",
            "delegate": "cpu",
            "class_map_version": "e01-scratch-nc1-v1",
        },
        "postprocess": {"score_threshold": 0.25, "nms_iou": 0.7, "max_det": 300},
        "detections": [
            {
                "class_index": 0,
                "category_id": 302,
                "score": 0.875,
                "bbox_xywh": [10.1235, 20.0004, 30.5555, 40.0004],
            }
        ],
        "hold": {"flag": False, "reasons": []},
        "transfer": {"policy": "metadata", "uploads": []},
        "device_timings_ms": None,
        "measurement": None,
        "delivery": {"attempt": 1, "sent_at": "2026-11-11T18:00:00.500+09:00", "mode": "realtime"},
    }


def raw(ev):
    return json.dumps(ev, ensure_ascii=False).encode("utf-8")


def normalized(ev):
    # Explicit contract oracle, not production code. Typed fields are authored as JSON numbers.
    d = deepcopy(ev)
    d.pop("delivery", None)
    d["capture"]["captured_at"] = (
        datetime.fromisoformat(d["capture"]["captured_at"])
        .astimezone(UTC)
        .strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    )
    for detection in d["detections"]:
        detection["score"] = float(
            Decimal(str(detection["score"])).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)
        )
        detection["bbox_xywh"] = [
            float(Decimal(str(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)) or 0.0
            for v in detection["bbox_xywh"]
        ]
    for upload in d["transfer"]["uploads"]:
        upload.setdefault("detection_index", None)
        upload.setdefault("crop_xywh", None)
        if upload["crop_xywh"] is not None:
            upload["crop_xywh"] = [
                float(Decimal(str(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)) or 0.0
                for v in upload["crop_xywh"]
            ]
    return d


def digest(d):
    return hashlib.sha256(
        json.dumps(
            d, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def png(w, h):
    def chunk(k, d):
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\0" + bytes(w * 3)) * h))
        + chunk(b"IEND", b"")
    )


blobs = []
for name, w, h in [("full", 640, 480), ("roi", 30, 40)]:
    data = png(w, h)
    sha = hashlib.sha256(data).hexdigest()
    file = f"{name}.png"
    (OUT / file).write_bytes(data)
    blobs.append({"file": file, "sha256": sha, "bytes": len(data), "content_type": "image/png"})

cases = []
for group, names in PLAN.items():
    for number, name in enumerate(names, 1):
        cid = f"{group}-{number:03d}"
        ev = base(cid)
        status = 201
        code = None
        parse_ok = True
        override = None
        route = "/api/v1/events"
        items = None
        stored = None
        sequence = None
        blob = None
        if group == "G-E1":
            if name == "nc1_zero_detections":
                ev["detections"] = []
                ev["capture"].update(source="file_replay", time_basis="replay_frame_read")
            if name == "overexposed_hold":
                ev["hold"] = {"flag": True, "reasons": ["overexposed"]}
                ev["capture"]["source"] = "phone_camera_airborne"
            if name == "camera_error_with_valid_frame":
                ev["hold"] = {"flag": True, "reasons": ["camera_error"]}
        elif group == "G-E2":
            if name == "class_id_only":
                ev["detections"][0] = {
                    "class_id": 302,
                    "score": 0.875,
                    "bbox_xywh": [10.0, 20.0, 30.0, 40.0],
                }
                parse_ok = False
            elif name == "class_id_with_explicit_pair":
                ev["detections"][0]["class_id"] = 302
                parse_ok = False
            elif name == "wrong_e01_pair":
                ev["detections"][0]["class_index"] = 1
                code = "class_mismatch"
            elif name == "unregistered_map":
                ev["model"]["class_map_version"] = "unknown-cmap"
                code = "unknown_class_map"
            elif name == "whole_map_index0_category302":
                ev["model"]["class_map_version"] = "aihub71447-cmap-v0"
                code = "class_mismatch"
            elif name == "valid_synth_pair":
                ev["model"]["class_map_version"] = "synth-cmap-0"
                ev["detections"][0]["category_id"] = 9000
            if name not in ("valid_e01_pair", "valid_synth_pair"):
                status = 422
                code = code or "schema"
        elif group == "G-E3":
            if name.startswith(("v0_", "v02_")):
                v, variant = name.split("_", 1)
                ev = base(cid, V0 if v == "v0" else V02)
                if variant in ("realtime", "post_landing_sync"):
                    ev["delivery"]["mode"] = variant
                elif variant == "mode_missing":
                    ev["delivery"].pop("mode")
                    status = 201 if v == "v0" else 422
                elif variant == "mode_null":
                    ev["delivery"]["mode"] = None
                    status = 201 if v == "v0" else 422
                elif variant == "channel_only":
                    ev["delivery"].pop("mode")
                    ev["delivery"]["channel"] = "cellular_live"
                    status = 422
                elif variant == "mode_and_channel":
                    ev["delivery"]["channel"] = "post_landing_sync"
                    status = 422
                elif variant == "cellular_live_value":
                    ev["delivery"]["mode"] = "cellular_live"
                    status = 422
                elif variant in ("overexposed", "camera_error"):
                    ev["hold"] = {"flag": True, "reasons": [variant]}
                    status = 201 if v == "v02" else 422
                elif variant == "flag_false_with_reason":
                    ev["hold"] = {"flag": False, "reasons": ["blur"]}
                    status = 422
                elif variant == "flag_true_empty":
                    ev["hold"] = {"flag": True, "reasons": []}
                    status = 422
                elif variant == "duplicate_reasons":
                    ev["hold"] = {"flag": True, "reasons": ["blur", "blur"]}
                    status = 422
            else:
                value = {
                    "version_v01": "nova508.inspection_event.v0.1",
                    "version_v1": "nova508.inspection_event.v1",
                    "version_null": None,
                    "version_number": 2,
                }.get(name)
                if name == "version_missing":
                    ev.pop("schema_version")
                else:
                    ev["schema_version"] = value
                status = 422
            if status == 422:
                parse_ok = False
                code = "schema"
        elif group == "G-E4":
            matched = False
            for source, actual in [
                ("handheld", "phone_camera_handheld"),
                ("airborne", "phone_camera_airborne"),
                ("file_replay", "file_replay"),
                ("synthetic", "synthetic"),
            ]:
                prefix = source + "_"
                if name.startswith(prefix) and name[len(prefix) :] in (
                    "camera_frame_received",
                    "replay_frame_read",
                    "synthetic",
                ):
                    basis = name[len(prefix) :]
                    ev["capture"].update(source=actual, time_basis=basis)
                    good = {
                        "phone_camera_handheld": "camera_frame_received",
                        "phone_camera_airborne": "camera_frame_received",
                        "file_replay": "replay_frame_read",
                        "synthetic": "synthetic",
                    }[actual]
                    if basis != good:
                        status = 422
                    matched = True
                    break
            if not matched:
                if name.startswith("legacy_"):
                    ev["capture"]["source"] = name.removeprefix("legacy_")
                    status = 422
                elif name == "time_basis_missing":
                    ev["capture"].pop("time_basis")
                    status = 422
                elif name == "time_basis_null":
                    ev["capture"]["time_basis"] = None
                    status = 422
                elif name == "time_basis_unknown":
                    ev["capture"]["time_basis"] = "exposure"
                    status = 422
                elif name.startswith("duplicate_"):
                    text = raw(ev).decode()
                    status = 422
                    code = "duplicate_key"
                    if name == "duplicate_root":
                        text = text.replace(
                            '"event_id":',
                            '"event_id": "00000000-0000-4000-8000-000000000000", "event_id":',
                            1,
                        )
                    elif name == "duplicate_capture":
                        text = text.replace(
                            '"captured_at":',
                            '"captured_at": "2020-01-01T00:00:00Z", "captured_at":',
                            1,
                        )
                    elif name == "duplicate_detection":
                        text = text.replace('"score":', '"score": 0.1, "score":', 1)
                    elif name == "duplicate_delivery":
                        text = text.replace('"mode":', '"mode": "post_landing_sync", "mode":', 1)
                    elif name == "duplicate_version_downgrade":
                        text = text.replace(
                            '"schema_version": "' + V02 + '"',
                            '"schema_version": "' + V02 + '", "schema_version": "' + V0 + '"',
                            1,
                        )
                    elif name == "duplicate_escaped_key":
                        text = text.replace('"score":', r'"scor\u0065": 0.1, "score":', 1)
                    elif name == "duplicate_batch_envelope":
                        text = (
                            '{"events":['
                            + text
                            + '],"events":['
                            + raw(base(cid + "-v0", V0)).decode()
                            + "]}"
                        )
                        route = "/api/v1/sync/batch"
                        parse_ok = None
                    elif name == "duplicate_v02_in_mixed_batch":
                        v0 = base(cid + "-v0", V0)
                        bad = text.replace('"score":', '"score":0.1,"score":', 1)
                        text = '{"events":[' + raw(v0).decode() + "," + bad + "]}"
                        route = "/api/v1/sync/batch"
                        status = 200
                        items = [
                            {
                                "http_status": 201,
                                "status": "created",
                                "normalized": normalized(v0),
                                "body_sha256": digest(normalized(v0)),
                            },
                            {
                                "http_status": 422,
                                "status": "invalid",
                                "error_code": "duplicate_key",
                            },
                        ]
                        stored = [normalized(v0)]
                        code = None
                        parse_ok = None
                    override = text.encode()
                elif name == "v0_duplicate_score_preserved":
                    ev = base(cid, V0)
                    override = raw(ev).replace(b'"score":', b'"score": 0.1, "score":', 1)
                elif name == "v0_duplicate_envelope_preserved":
                    ev = base(cid, V0)
                    other = base(cid + "-ignored", V0)
                    route = "/api/v1/sync/batch"
                    parse_ok = None
                    status = 200
                    override = b'{"events":[' + raw(other) + b'],"events":[' + raw(ev) + b"]}"
                    items = [
                        {
                            "http_status": 201,
                            "status": "created",
                            "normalized": normalized(ev),
                            "body_sha256": digest(normalized(ev)),
                        }
                    ]
                    stored = [normalized(ev)]
                elif name == "uuid_upper":
                    ev["event_id"] = ev["event_id"].upper()
                    status = 422
                elif name == "uuid_invalid":
                    ev["event_id"] = "bad-uuid"
                    status = 422
                elif name == "timestamp_naive":
                    ev["capture"]["captured_at"] = "2026-11-11T18:00:00"
                    status = 422
                elif name.startswith("source_ref_"):
                    length = int(name.rsplit("_", 1)[1])
                    ev["capture"]["source_ref"] = "a" * length
                    status = 201 if length == 128 else 422
                elif name in ("ident_64", "ident_65"):
                    length = int(name.rsplit("_", 1)[1])
                    ev["site"]["site_id"] = "a" * length
                    status = 201 if length == 64 else 422
                elif name == "ident_invalid_character":
                    ev["site"]["site_id"] = "bad site"
                    status = 422
                elif name == "empty_zone":
                    ev["capture"]["zone_id"] = ""
                    status = 422
                elif name.startswith("score_"):
                    ev["detections"][0]["score"] = {
                        "score_string": "0.875",
                        "score_nan": float("nan"),
                        "score_infinity": float("inf"),
                        "score_negative_infinity": float("-inf"),
                    }[name]
                    status = 422
                elif name.startswith("image_width_"):
                    ev["image"]["width"] = 0 if name.endswith("zero") else -1
                    status = 422
                elif name == "bbox_width_zero":
                    ev["detections"][0]["bbox_xywh"] = [10.0, 20.0, 0.0, 40.0]
                    status = 422
                elif name == "bbox_outside":
                    ev["detections"][0]["bbox_xywh"] = [-0.501, 0.0, 1.0, 1.0]
                    status = 422
                elif name == "bbox_tolerated_edge":
                    ev["detections"][0]["bbox_xywh"] = [-0.5, 0.0, 1.0, 1.0]
                elif name == "class_index_bool":
                    ev["detections"][0]["class_index"] = True
                    status = 422
                elif name == "hold_flag_string":
                    ev["hold"]["flag"] = "true"
                    status = 422
                elif name == "unknown_top_field":
                    ev["unexpected"] = 1
                    status = 422
                elif name == "camera_error_without_image":
                    ev["hold"] = {"flag": True, "reasons": ["camera_error"]}
                    ev.pop("image")
                    status = 422
                elif name == "invalid_utf8":
                    override = b'{"bad":"\xff"}'
                    status = 422
                    code = "invalid_json"
                elif name == "truncated_json":
                    override = raw(ev)[:-2]
                    status = 422
                    code = "invalid_json"
                elif name.startswith("root_"):
                    override = {"root_array": b"[]", "root_number": b"12", "root_null": b"null"}[
                        name
                    ]
                    status = 422
                else:
                    raise AssertionError(name)
            if status == 422 and route.endswith("/events"):
                parse_ok = False
            if status == 422:
                code = code or "schema"
        elif group == "G-E5":
            first = base(cid)
            second = deepcopy(first)
            status = 200
            if name == "delivery_attempt_only":
                second["delivery"]["attempt"] = 2
            elif name == "delivery_mode_only":
                second["delivery"]["mode"] = "post_landing_sync"
            elif name == "delivery_sent_at_only":
                second["delivery"]["sent_at"] = "2026-11-11T18:01:00+09:00"
            elif name == "equivalent_timezone":
                second["capture"]["captured_at"] = "2026-11-11T09:00:00.123456Z"
            elif name == "changed_bbox":
                second["detections"][0]["bbox_xywh"][0] += 1
                status = 409
            elif name == "changed_hold":
                second["hold"] = {"flag": True, "reasons": ["blur"]}
                status = 409
            elif name == "version_transition":
                first = base(cid, V0)
                status = 409
            elif name == "changed_source_and_time_basis":
                second["capture"].update(source="file_replay", time_basis="replay_frame_read")
                status = 409
            elif name == "equivalent_rounding":
                second["detections"][0]["bbox_xywh"][0] = 10.1236
            elif name == "changed_detection_order":
                first["detections"].append(
                    {
                        "class_index": 0,
                        "category_id": 302,
                        "score": 0.75,
                        "bbox_xywh": [100.0, 100.0, 20.0, 20.0],
                    }
                )
                second = deepcopy(first)
                second["detections"].reverse()
                status = 409
            elif name == "changed_wall_clock":
                second["capture"]["captured_at"] = "2026-11-11T18:00:01.123456+09:00"
                status = 409
            elif name != "same_bytes":
                raise AssertionError(name)
            sequence = [(first, 201, None), (second, status, "conflict" if status == 409 else None)]
            stored = [normalized(first)]
        elif group == "G-E6":
            if name == "mixed_historical_queue":
                v0 = base(cid + "-old", V0)
                bad = base(cid + "-bad", V0)
                bad["detections"][0] = {
                    "class_id": 302,
                    "score": 0.5,
                    "bbox_xywh": [10.0, 20.0, 30.0, 40.0],
                }
                bad["delivery"] = {"attempt": 1, "channel": "cellular_live"}
                route = "/api/v1/sync/batch"
                status = 200
                parse_ok = None
                override = b'{"events":[' + raw(v0) + b"," + raw(bad) + b"," + raw(ev) + b"]}"
                items = [
                    {
                        "http_status": 201,
                        "status": "created",
                        "normalized": normalized(v0),
                        "body_sha256": digest(normalized(v0)),
                    },
                    {"http_status": 422, "status": "invalid", "error_code": "schema"},
                    {
                        "http_status": 201,
                        "status": "created",
                        "normalized": normalized(ev),
                        "body_sha256": digest(normalized(ev)),
                    },
                ]
                stored = [normalized(v0), normalized(ev)]
            elif name == "full_valid":
                blob = blobs[0]
                ev["image"].update(
                    sha256=blob["sha256"], bytes=blob["bytes"], content_type="image/png"
                )
                ev["transfer"] = {
                    "policy": "full",
                    "uploads": [{"role": "full", "sha256": blob["sha256"], "bytes": blob["bytes"]}],
                }
            elif name == "roi_valid":
                blob = blobs[1]
                ev["detections"][0]["bbox_xywh"] = [10.0, 20.0, 30.0, 40.0]
                ev["transfer"] = {
                    "policy": "roi",
                    "uploads": [
                        {
                            "role": "roi",
                            "sha256": blob["sha256"],
                            "bytes": blob["bytes"],
                            "detection_index": 0,
                            "crop_xywh": [10.0, 20.0, 30.0, 40.0],
                        }
                    ],
                }
            elif name == "metadata_invalid_upload":
                ev["transfer"]["uploads"] = [{"role": "full", "sha256": "a" * 64, "bytes": 1234}]
                status = 422
                parse_ok = False
                code = "schema"
            elif name == "full_missing_upload":
                ev["transfer"]["policy"] = "full"
                status = 422
                parse_ok = False
                code = "schema"
            elif name == "roi_missing_index":
                ev["transfer"]["policy"] = "roi"
                status = 422
                parse_ok = False
                code = "schema"
            elif name == "unapproved_real_origin":
                ev["data_origin"] = "aihub_71447"
                status = 403
                code = "real_data_not_approved"
            elif name.startswith("e01_"):
                n = 101 if name == "e01_101_detections" else 301
                ev["detections"] = [
                    {
                        "class_index": 0,
                        "category_id": 302,
                        "score": 0.5,
                        "bbox_xywh": [10.0 + (i % 15) * 2, 20.0, 30.0, 40.0],
                    }
                    for i in range(n)
                ]
                if n == 301:
                    status = 422
                    code = "schema"
                    parse_ok = False
            elif name != "metadata_valid":
                raise AssertionError(name)
        if sequence is None:
            sequence = [(ev, status, code)]
        steps = []
        for j, (request, expected_status, expected_code) in enumerate(sequence, 1):
            content = override if override is not None else raw(request)
            file = f"{cid}-{j:02d}.json"
            (OUT / file).write_bytes(content)
            step = {
                "file": file,
                "file_sha256": hashlib.sha256(content).hexdigest(),
                "route": route,
                "parse_ok": parse_ok,
                "api_status": expected_status,
                "error_code": expected_code,
            }
            if items is not None:
                step["items"] = items
            elif parse_ok and expected_status in (200, 201, 409):
                norm = normalized(request)
                step.update(normalized=norm, body_sha256=digest(norm))
            steps.append(step)
        if stored is None:
            stored = [normalized(ev)] if status == 201 else []
        item = {
            "case_id": cid,
            "name": name,
            "steps": steps,
            "stored_events": stored,
            "event_count": len(stored),
            "report_count": len(stored),
            "revision_count": len(stored),
            "conflict_count": sum(s["api_status"] == 409 for s in steps),
        }
        if blob:
            item["blob"] = blob
        cases.append(item)
assert len(cases) == 116
legacy = json.loads((OUT / "legacy_sha256.json").read_text())
for name, expected in legacy.items():
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
manifest = {
    "contract": "nova508.event_goldens/v0.2",
    "expected_author": "server-contract",
    "expectation_method": "Explicit contract normalization; stdlib Decimal/UTC/SHA only, no production parser/canonical imports. Frozen before implementation and before C bytes.",
    "required_producer_cases": [f"G-E1-{i:03d}" for i in range(1, 5)],
    "case_count": len(cases),
    "cases": cases,
}
(OUT / "expectations.json").write_text(
    json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
)
print(
    json.dumps(
        {
            "cases": len(cases),
            "requests": sum(len(c["steps"]) for c in cases),
            "expectations_sha256": hashlib.sha256(
                (OUT / "expectations.json").read_bytes()
            ).hexdigest(),
        }
    )
)
