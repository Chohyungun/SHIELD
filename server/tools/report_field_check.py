"""Compare committed report fields with an independent copy of the phone records.

Recheck defect classes, the most boxes in one frame, photos, and capture source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path
from uuid import UUID

from server.report.bundle_view import DIRECT_SOURCE_LABELS, report_fields, report_source_fields

FIELDS = ("defect_types", "max_boxes_per_frame", "photos", "source")
CATEGORIES = {"302": "스크래치", "303": "도막떨어짐"}
SESSION_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}")
SHA256 = re.compile(r"[0-9a-f]{64}")
SCHEMA = "nova508.report-field-check/v1"


class EvidenceError(ValueError):
    """A fixed diagnostic code that can safely be included in the JSON."""


def _open_readonly(path):
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    conn.execute("BEGIN")
    return conn


def _json_object(data):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise EvidenceError("duplicate_json_key")
            result[key] = value
        return result

    result = json.loads(data, object_pairs_hook=unique)
    if not isinstance(result, dict):
        raise EvidenceError("expected_json_object")
    return result


def _source_file(root, path):
    if path.resolve() != path or not path.is_relative_to(root):
        raise EvidenceError("phone_source_path_unsafe")
    return path


def _session_header(roots, sid):
    if not isinstance(sid, str) or SESSION_ID.fullmatch(sid) is None:
        raise EvidenceError("session_id_invalid")
    candidates = [(root, root / "sessions" / sid) for root in roots
                  if (root / "sessions" / sid / "header.json").is_file()]
    if len(candidates) != 1:
        raise EvidenceError("phone_session_missing" if not candidates else "phone_session_ambiguous")
    root, session = candidates[0]
    header = _json_object(_source_file(root, session / "header.json").read_bytes())
    if header.get("session_id") != sid:
        raise EvidenceError("phone_session_id_mismatch")
    return root, session, header


def _excluded(header):
    config = header["config"]
    if config.get("data_origin") == "synthetic" or config.get("detector") == "replay":
        return "phone_marked_synthetic"
    if header.get("device", {}).get("is_emulator") is True:
        return "phone_marked_emulator"
    for data in (header, config):
        if data.get("synthetic") is True:
            return "phone_marked_synthetic"
        if data.get("is_test") is True:
            return "phone_marked_test"
    return None


def _phone_source(header):
    info = header["input"]
    source = info["capture_source"]
    if header["config"]["data_origin"] != "own_capture":
        raise EvidenceError("phone_origin_unverified")
    if info["kind"] == "camera" and source in DIRECT_SOURCE_LABELS:
        return source, report_source_fields(source)
    if info["kind"] == "own_camera_video" and source == "file_replay":
        replay = info["replay_source"]
        if replay["media"] != info["source_media"]:
            raise EvidenceError("phone_replay_source_invalid")
        return source, report_source_fields("phone_dcim_replay", replay)
    raise EvidenceError("phone_capture_source_invalid")


def _frame_index(path):
    frames = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            frame = _json_object(line)
            index = frame["i"]
            if type(index) is not int or index < 0 or index in frames:
                raise EvidenceError("phone_frame_index_invalid")
            frames[index] = (frame["src"]["w"], frame["src"]["h"])
    return frames


def _phone_records(root, session, stack, queues):
    export = session / "events.jsonl"
    if export.exists() or export.is_symlink():
        with _source_file(session, export).open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    body = _json_object(line)
                    yield body["event_id"], body
        return
    if root not in queues:
        queue_path = _source_file(root, root / "event_queue.db")
        queues[root] = stack.enter_context(closing(_open_readonly(queue_path)))
    rows = queues[root].execute("SELECT event_id, body FROM events WHERE session_id = ?", (session.name,))
    for eid, raw in rows:
        yield eid, _json_object(raw)


def _phone_events(records, sid, event_ids, frames, expected_source):
    if not isinstance(event_ids, list) or not event_ids or len(event_ids) != len(set(event_ids)):
        raise EvidenceError("bundle_event_ids_invalid")
    wanted, events, frame_ids = set(event_ids), {}, set()
    peak = dict.fromkeys(CATEGORIES, 0)
    for eid, body in records:
        if eid not in wanted:
            continue
        if eid in events:
            raise EvidenceError("duplicate_phone_event")
        stamp, image = body["capture"], body["image"]
        index = stamp["frame_index"]
        dims = image["width"], image["height"]
        if (body["schema_version"] != "nova508.inspection_event.v0.2"
                or body["event_id"] != eid or body["data_origin"] != "own_capture"
                or stamp["media_ref"] != sid or stamp["source"] != expected_source
                or type(index) is not int or index not in frames or index in frame_ids
                or dims != frames[index]):
            raise EvidenceError("phone_event_frame_mismatch")
        counts = Counter()
        for detection in body["detections"]:
            category = str(detection["category_id"])
            if category not in peak or detection["class_index"] != int(category) - 302:
                raise EvidenceError("phone_detection_class_invalid")
            counts[category] += 1
        if not counts:
            raise EvidenceError("bundle_event_has_no_detections")
        for category, count in counts.items():
            peak[category] = max(peak[category], count)
        events[eid] = (index, image["sha256"])
        frame_ids.add(index)
    if events.keys() != wanted:
        raise EvidenceError("phone_events_missing")
    return peak, events


def _result(value, reason=None):
    result = {"status": {True: "match", False: "mismatch", None: "unverifiable"}[value]}
    if reason:
        result["reason"] = reason
    return result


def _photos_result(conn, state, bundle_id, photos, declared, events, session):
    if not photos:
        return _result(False, "report_photo_absent")
    if [(f["event_id"], f["frame_sha256"]) for f in photos] != [
        (f["event_id"], f["frame_sha256"]) for f in declared
    ]:
        return _result(False, "report_photo_reference_mismatch")
    registered = {row[0] for row in conn.execute(
        "SELECT sha256 FROM bundle_frames WHERE bundle_id = ?", (bundle_id,))}
    unavailable = None
    for frame in photos:
        sha = frame["frame_sha256"]
        if (not isinstance(sha, str) or SHA256.fullmatch(sha) is None or sha not in registered
                or events.get(frame["event_id"]) != (frame["frame_index"], sha)):
            return _result(False, "phone_photo_reference_mismatch")
        expected = state / "report6" / bundle_id / f"{sha}.jpg"
        try:
            if expected.resolve() != expected or not expected.is_file():
                return _result(False, "report_photo_missing_or_unsafe")
            with expected.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                    return _result(False, "report_photo_sha_mismatch")
        except (OSError, RuntimeError):
            unavailable = "report_photo_unreadable"
        try:
            with _source_file(session, session / "frames" / f"{sha}.jpg").open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                    return _result(False, "phone_photo_sha_mismatch")
        except (EvidenceError, OSError, RuntimeError):
            unavailable = "phone_photo_unavailable"
    return _result(None, unavailable) if unavailable else _result(True)


def _all_unknown(reason):
    return {field: _result(None, reason) for field in FIELDS}


def _check_receipt(conn, state, row, sources, stack, queues):
    raw = row["body_json"]
    bundle = _json_object(raw)["bundle"]
    if bundle.get("data_origin") == "synthetic":
        return None, "manifest_marked_synthetic"
    if (bundle["bundle_id"] != row["bundle_id"]
            or hashlib.sha256(raw.encode("utf-8")).hexdigest() != row["body_sha256"]):
        return _all_unknown("stored_manifest_integrity_error"), None

    try:
        root, session, header = _session_header(sources, bundle["session_id"])
        exclusion = _excluded(header)
        if exclusion:
            return None, exclusion
    except EvidenceError as exc:
        return _all_unknown(str(exc)), None
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        return _all_unknown("phone_header_unavailable"), None

    if row["revision"] is None or row["status"] in (None, "pending", "failed"):
        return _all_unknown("report_not_ready"), None
    view = report_fields(bundle)
    try:
        event_source, expected_source = _phone_source(header)
    except EvidenceError as exc:
        return _all_unknown(str(exc)), None
    except (KeyError, TypeError, ValueError):
        return _all_unknown("phone_source_metadata_invalid"), None
    fields = {"source": _result(view["source"] == expected_source)}
    try:
        frames = _frame_index(_source_file(session, session / "frames.jsonl"))
        with closing(_phone_records(root, session, stack, queues)) as records:
            peak, events = _phone_events(records, bundle["session_id"], bundle["event_ids"],
                                         frames, event_source)
    except EvidenceError as exc:
        fields.update({key: _result(None, str(exc)) for key in FIELDS if key != "source"})
        return fields, None
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError, RuntimeError):
        fields.update({key: _result(None, "phone_detection_records_unavailable")
                       for key in FIELDS if key != "source"})
        return fields, None

    actual = {entry["id"]: entry["peak"] for entry in view["classes"]}
    observed_types = {(entry["id"], entry["name"]) for entry in view["classes"] if entry["peak"] > 0}
    expected_types = {(category, CATEGORIES[category]) for category, count in peak.items() if count > 0}
    fields.update({
        "defect_types": _result(observed_types == expected_types),
        "max_boxes_per_frame": _result(actual == peak),
        "photos": _photos_result(conn, state, bundle["bundle_id"], view["photos"],
                                 bundle["representative_frames"], events, session),
    })
    return fields, None


def check(stores, phone_sources):
    """Return one JSON-compatible report. Committed receipts with missing evidence stay counted."""
    sources = tuple(dict.fromkeys(Path(path).resolve() for path in phone_sources))
    states = tuple(dict.fromkeys(Path(path).resolve() for path in stores))
    bundles, excluded, input_errors = [], [], []
    seen = set()
    with ExitStack() as stack:
        queues = {}
        for index, state in enumerate(states, 1):
            try:
                with closing(_open_readonly(state / "nova508.sqlite3")) as conn:
                    rows = conn.execute("""
                        SELECT b.bundle_id, b.body_json, b.body_sha256, r.status, rv.revision
                        FROM bundles AS b LEFT JOIN reports AS r USING (bundle_id)
                        LEFT JOIN report_revisions AS rv
                            ON rv.report_id = r.report_id AND rv.revision = r.head_revision
                        WHERE b.committed_at IS NOT NULL ORDER BY b.bundle_id
                    """)
                    for row in rows:
                        try:
                            bundle_id = str(UUID(row["bundle_id"]))
                            if bundle_id != row["bundle_id"]:
                                raise ValueError
                        except (ValueError, AttributeError, TypeError):
                            input_errors.append({"store": index, "reason": "bundle_id_invalid"})
                            continue
                        key = {"store": index, "bundle_id": bundle_id}
                        if bundle_id in seen:
                            input_errors.append({**key, "reason": "bundle_in_multiple_stores"})
                            continue
                        seen.add(bundle_id)
                        try:
                            fields, exclusion = _check_receipt(conn, state, row, sources, stack,
                                                               queues)
                        except (KeyError, TypeError, ValueError, AttributeError):
                            fields, exclusion = _all_unknown("receipt_or_report_invalid"), None
                        if exclusion:
                            excluded.append({**key, "reason": exclusion})
                        else:
                            matches = all(field["status"] == "match" for field in fields.values())
                            bundles.append({**key, "match": matches, "fields": fields})
            except (OSError, sqlite3.Error):
                input_errors.append({"store": index, "reason": "receipt_store_unavailable"})
    checked = len(bundles)
    matched = sum(row["match"] for row in bundles)
    mismatch = {field: sum(row["fields"][field]["status"] == "mismatch" for row in bundles)
                for field in FIELDS}
    unverifiable = {field: sum(row["fields"][field]["status"] == "unverifiable"
                               for row in bundles) for field in FIELDS}
    complete = bool(checked) and not input_errors and not any(unverifiable.values())
    return {
        "schema": SCHEMA, "bundles": bundles, "excluded": excluded, "input_errors": input_errors,
        "summary": {"checked": checked, "matched": matched, "not_matched": checked - matched,
                    "excluded": len(excluded), "field_mismatches": mismatch,
                    "field_unverifiable": unverifiable,
                    "accuracy": matched / checked if complete else None,
                    "complete": complete, "target_met": checked == matched if complete else None},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, action="append", required=True,
                        help="Server directory with nova508.sqlite3 and report6/. Repeat for each store.")
    parser.add_argument("--phone-source", type=Path, action="append", default=[],
                        help="Phone snapshot directory with sessions/. Supply events.jsonl in each "
                             "session directory or event_queue.db at the snapshot root. Repeat as needed.")
    args = parser.parse_args()
    result = check(args.state, args.phone_source)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["summary"]["target_met"] is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
