"""Private JPEG staging, transactional receipt, and report analysis."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import tempfile
import threading
from pathlib import Path

from PIL import Image
from sqlalchemy import func, insert, select, update
from sqlalchemy.exc import SQLAlchemyError

from server import db
from server.canonical import canonical_json
from server.notify.bundles import load_committed_bundle, queue_bundle
from server.report.bundle_view import draft_for_bundle
from server.report.gradcam import METHOD, MODEL_SHA, GradCam
from server.schemas.report_bundle import ReplayBundle, parse_submission

MAX_PIXELS = 20_000_000
log = logging.getLogger(__name__)


class BundleError(Exception):
    def __init__(self, status, code, message, detail=None):
        self.status, self.code, self.message, self.detail = status, code, message, detail


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".incoming-", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            temporary.unlink(missing_ok=True)


class BundleService:
    def __init__(self, config, engine, reports, dry_sink):
        self.config, self.engine, self.reports = config, engine, reports
        self.root = config.state_dir.resolve() / "report6"
        self.cams = {
            sha: GradCam(model.checkpoint, config.gradcam_backend,
                         checkpoint_sha256=model.checkpoint_sha256, input_size=model.input_size)
            for sha, model in config.gradcam_models.items()
        }
        if config.gradcam_checkpoint:
            self.cams[MODEL_SHA] = GradCam(config.gradcam_checkpoint, config.gradcam_backend)
        self.dry_sink = dry_sink
        self._wakeup = threading.Event()
        self._stopped = threading.Event()
        self._thread = None

    def _path(self, bundle_id, name):
        path = self.root / bundle_id / name
        if path.resolve() != path:
            raise BundleError(500, "storage_scope", "승인된 로컬 저장 위치를 확인해야 한다")
        return path

    def _row(self, conn, bundle_id):
        table = db.bundles
        found = conn.execute(select(table).where(table.c.bundle_id == bundle_id)).first()
        if found is None:
            raise BundleError(404, "bundle_not_found", "묶음 manifest가 없다")
        return found

    def _frames(self, row):
        bundle = json.loads(row.body_json)["bundle"]
        return {frame["frame_sha256"]: frame for frame in bundle["representative_frames"]}

    def _progress(self, conn, row):
        declared = self._frames(row)
        present = set(conn.execute(select(db.bundle_frames.c.sha256).where(
            db.bundle_frames.c.bundle_id == row.bundle_id)).scalars())
        received = [sha for sha in declared if sha in present
                    and self._path(row.bundle_id, f"{sha}.jpg").is_file()]
        result = {"bundle_id": row.bundle_id, "manifest_sha256": row.body_sha256,
                  "received_frame_sha256s": received,
                  "missing_frame_sha256s": [sha for sha in declared if sha not in received],
                  "status": "committed" if row.committed_at else "staged"}
        if row.committed_at:
            result["receipt"] = self._committed_receipt(conn, row)
        return result

    @staticmethod
    def _receipt(row, report_id):
        return {"bundle_id": row.bundle_id, "manifest_sha256": row.body_sha256,
                "report_id": report_id}

    def _committed_receipt(self, conn, row):
        report_id = conn.execute(select(db.reports.c.report_id).where(
            db.reports.c.bundle_id == row.bundle_id)).scalar_one()
        return self._receipt(row, report_id)

    def stage(self, bundle_id, raw):
        digest = _sha(raw)
        with self.engine.begin() as conn:
            existing = conn.execute(select(db.bundles).where(
                db.bundles.c.bundle_id == bundle_id)).first()
            if existing is not None:
                if existing.body_sha256 != digest or existing.body_json.encode("utf-8") != raw:
                    raise BundleError(409, "manifest_conflict", "같은 묶음 ID에 다른 manifest가 있다")
                return self._progress(conn, existing), False
            bundle = parse_submission(raw).bundle
            if str(bundle.bundle_id) != bundle_id:
                raise BundleError(422, "bundle_id_mismatch", "URL과 manifest의 묶음 ID가 다르다")
            if self.reports.class_maps.get(bundle.class_map_version) is None:
                raise BundleError(422, "class_map_unknown", "묶음의 클래스 맵이 등록되지 않았다")
            if any(frame.bytes > self.config.max_blob_bytes or frame.width * frame.height > MAX_PIXELS
                   for frame in bundle.representative_frames):
                raise BundleError(413, "image_too_large", "대표 사진의 규격이 상한을 넘는다")
            if isinstance(bundle, ReplayBundle):
                body = db.bundles.c.body_json
                same_session = select(db.bundles.c.bundle_id).where(
                    func.json_extract(body, "$.bundle.session_id") == bundle.session_id,
                    func.json_extract(body, "$.bundle.capture_source") == "phone_dcim_replay",
                )
                if bundle.replay_source.media != "phone_dcim_jpeg":
                    same_session = same_session.where(
                        func.json_extract(body, "$.bundle.replay_source.media") == "phone_dcim_jpeg")
                if conn.execute(same_session.limit(1)).first() is not None:
                    raise BundleError(409, "replay_photo_session_conflict",
                                      "JPEG 재분석 세션에는 묶음 한 건만 접수한다")
            conn.execute(insert(db.bundles).values(bundle_id=bundle_id, body_json=raw.decode("utf-8"),
                                                   body_sha256=digest, staged_at=db.utcnow_iso()))
            return self._progress(conn, self._row(conn, bundle_id)), True

    def status(self, bundle_id):
        with self.engine.connect() as conn:
            return self._progress(conn, self._row(conn, bundle_id))

    def frame_contract(self, bundle_id, sha):
        with self.engine.connect() as conn:
            declared = self._frames(self._row(conn, bundle_id)).get(sha)
        if declared is None:
            raise BundleError(404, "frame_undeclared", "manifest에 선언된 사진이 아니다")
        return declared

    @staticmethod
    def _verify_jpeg(data, sha, frame):
        if len(data) != frame["bytes"] or _sha(data) != sha:
            raise BundleError(422, "image_integrity", "사진의 크기 또는 SHA-256이 다르다")
        try:
            with Image.open(io.BytesIO(data), formats=["JPEG"]) as image:
                width, height = image.size
                if width * height > MAX_PIXELS:
                    raise BundleError(413, "image_too_large", "대표 사진의 픽셀 수가 상한을 넘는다")
                if image.getexif().get(274, 1) in (5, 6, 7, 8):
                    width, height = height, width
                if (width, height) != (frame["width"], frame["height"]):
                    raise BundleError(422, "image_dimensions", "사진의 폭·높이가 선언과 다르다")
                image.load()
        except (OSError, ValueError, Image.DecompressionBombError):
            raise BundleError(422, "invalid_jpeg", "JPEG를 완전히 디코딩할 수 없다") from None

    def put_frame(self, bundle_id, sha, frame, data):
        self._verify_jpeg(data, sha, frame)
        target = self._path(bundle_id, f"{sha}.jpg")
        table = db.bundle_frames
        with self.engine.begin() as conn:
            self._row(conn, bundle_id)
            existing = conn.execute(select(table.c.sha256).where(
                table.c.bundle_id == bundle_id, table.c.sha256 == sha)).first()
            if existing and target.is_file() and _sha(target.read_bytes()) == sha:
                return False
            _atomic_write(target, data)
            if existing is None:
                conn.execute(insert(table).values(bundle_id=bundle_id, sha256=sha,
                                                  content_type="image/jpeg", width=frame["width"],
                                                  height=frame["height"]))
        return True

    def commit(self, bundle_id, digest):
        with self.engine.begin() as conn:
            row = self._row(conn, bundle_id)
            if row.body_sha256 != digest or _sha(row.body_json.encode("utf-8")) != digest:
                raise BundleError(409, "manifest_sha_mismatch", "manifest SHA-256이 다르다")
            if row.committed_at:
                return self._committed_receipt(conn, row)
            metadata = self._progress(conn, row)
            missing = list(metadata["missing_frame_sha256s"])
            for sha in metadata["received_frame_sha256s"]:
                path = self._path(bundle_id, f"{sha}.jpg")
                if _sha(path.read_bytes()) != sha:
                    missing.append(sha)
            if missing:
                raise BundleError(409, "missing_frames", "대표 사진을 먼저 전송해야 한다", missing)
            now = db.utcnow_iso()
            conn.execute(update(db.bundles).where(db.bundles.c.bundle_id == bundle_id)
                         .values(committed_at=now))
            report_id = conn.execute(insert(db.reports).values(
                bundle_id=bundle_id, status="pending", head_revision=0,
                created_at=now, updated_at=now)).inserted_primary_key[0]
            bundle = json.loads(row.body_json)["bundle"]
            rule = "hold" if bundle["quality"]["held_detection_frames"] else "defect"
            queue_bundle(conn, self.config, bundle, rule, now)
        self.wake()
        return self._receipt(row, report_id)

    def get(self, bundle_id):
        with self.engine.connect() as conn:
            manifest = load_committed_bundle(conn, bundle_id)
            if manifest is None:
                return None
            q = db.report_revisions.join(db.reports)
            row = conn.execute(select(db.report_revisions.c.facts_json,
                                      db.report_revisions.c.knowledge_sha256).select_from(q)
                               .where(db.reports.c.bundle_id == bundle_id,
                                      db.report_revisions.c.revision == 1)).first()
            facts = json.loads(row.facts_json) if row is not None else {}
            if row is not None:
                facts["knowledge_sha256"] = row.knowledge_sha256
        return manifest, facts

    def media(self, bundle_id, sha, box_index=None):
        found = self.get(bundle_id)
        if found is None:
            return None
        manifest, facts = found
        if sha not in {frame["frame_sha256"] for frame in manifest["bundle"]["representative_frames"]}:
            return None
        if box_index is None:
            candidate = self._path(bundle_id, f"{sha}.jpg")
        else:
            boxes = facts.get("cams", {}).get(sha, [])
            if not 0 <= box_index < len(boxes) or not boxes[box_index]["png_sha256"]:
                return None
            candidate = self._path(bundle_id, f"{boxes[box_index]['png_sha256']}.png")
        return candidate if candidate.is_file() else None

    def _frame_cams(self, bundle, frame):
        sha = frame["frame_sha256"]
        boxes = frame["boxes"]
        unavailable = {"png_sha256": None, "backend": None}
        model_sha = bundle["model_sha"]
        cam = self.cams.get(model_sha)
        if cam is None:
            return [{**unavailable, "reason": "model_mismatch"} for _ in boxes]
        photo = self._path(bundle["bundle_id"], f"{sha}.jpg")
        if not photo.is_file() or _sha(photo.read_bytes()) != sha:
            return [{**unavailable, "reason": "photo_unavailable"} for _ in boxes]
        try:
            runtime = cam.runtime()
            key = _sha(canonical_json([METHOD, model_sha, cam.checkpoint_sha256, cam.input_size,
                                       sha, boxes, runtime]))
            cache = self._path(bundle["bundle_id"], f"{key}.json")
            if cache.is_file():
                facts = json.loads(cache.read_bytes())
                if all(not cam["png_sha256"] or self._path(
                    bundle["bundle_id"], f"{cam['png_sha256']}.png").is_file() for cam in facts):
                    return facts
            results = cam.compute(photo, boxes)
            for result in results:
                if result.png:
                    _atomic_write(self._path(bundle["bundle_id"], f"{result.png_sha256}.png"),
                                  result.png)
            facts = [{**result.facts(), "runtime": runtime, "method": METHOD,
                      "checkpoint_sha256": cam.checkpoint_sha256} for result in results]
            _atomic_write(cache, canonical_json(facts))
            return facts
        except FileNotFoundError:
            reason = "checkpoint_missing"
        except ValueError as exc:
            reason = "checkpoint_mismatch" if str(exc) == "checkpoint_sha_mismatch" else "cam_failed"
        except (RuntimeError, ImportError, OSError, KeyError, IndexError):
            reason = "cam_failed"
        return [{**unavailable, "reason": reason} for _ in boxes]

    def run_once(self):
        r = db.reports
        with self.engine.connect() as conn:
            pending = conn.execute(select(r.c.report_id, r.c.bundle_id).where(
                r.c.status == "pending", r.c.bundle_id.is_not(None)).order_by(r.c.report_id)).all()
        for report_id, bundle_id in pending:
            if self._stopped.is_set():
                break
            try:
                manifest, _ = self.get(bundle_id)
                bundle = manifest["bundle"]
                cams = {frame["frame_sha256"]: self._frame_cams(bundle, frame)
                        for frame in bundle["representative_frames"]}
                cmap = self.reports.class_maps.get(bundle["class_map_version"])
                draft = draft_for_bundle(manifest, cams, self.reports.knowledge, cmap.digest)
                self.reports.persist_draft(report_id, draft, "bundle_v1", "NOVA508")
            except (SQLAlchemyError, OSError, ValueError, AttributeError, TypeError, BundleError):
                log.error("묶음 보고서 생성 실패")
                with self.engine.begin() as conn:
                    conn.execute(update(r).where(r.c.report_id == report_id, r.c.status == "pending")
                                 .values(status="failed", last_error="보고서 근거를 만들지 못했다",
                                         updated_at=db.utcnow_iso()))
        if self.dry_sink:
            self.dry_sink.drain()

    def wake(self):
        self._wakeup.set()

    def _run(self):
        while not self._stopped.is_set():
            self._wakeup.clear()
            try:
                self.run_once()
            except (SQLAlchemyError, OSError):
                log.error("묶음 보고서 저장소 오류")
            self._wakeup.wait(1)

    def start(self):
        self._thread = threading.Thread(target=self._run, name="bundle-reports", daemon=True)
        self._thread.start()

    def close(self):
        self._stopped.set()
        self.wake()
        if self._thread:
            self._thread.join()
