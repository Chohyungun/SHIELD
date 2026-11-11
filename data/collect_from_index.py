"""1028a: Drive 색인 기반 잔여 스크래치 후보 수집 — 실행은 Colab 에서만, Mac 은 합성 시험만.

입력 계약은 docs/REPRODUCIBILITY.md.
- 색인: 선별본 폴더의 `scratch-index-v1-{seq}-{segment,status}.zip` 체인(Collector). 체인 연속성 · 직전 status
  sha256 · 누적 수 · 최종 status sha256 핀을 검증한 뒤에만 쓴다.
- 대상 = pool v1(data.scratch_pool) ∩ 색인 − 선별본 폴더의 모든 `raw-candidates-*.zip` manifest(정본)
  − 그 STATUS.json 에 적힌 기각. 순서는 결정적이고 묶음(group_id) 라운드로빈으로 다양성을 먼저 챙긴다.
  계획은 처음 한 번 `a-collect-v1-plan-*.json` 으로 Drive 에 올리고, 재시작 때는 그 파일만 읽는다.
- 멤버는 색인의 offset · 압축 크기로 Range GET 한 번에 읽고 CRC32 · 길이 · sha256 · JPEG 를 검증한다. 디코드
  크기 ≠ 라벨 크기(EXIF 회전 의심) 는 제외하고 사유를 남긴다. 라벨 JSON 은 TL ZIP 멤버를 pool 의
  label_member_sha256 로 확인한다.
- 저장: part ZIP(ZIP_STORED, ≤ 256 MiB, raw/ · labels/ · manifest.jsonl · STATUS.json) → 재조회 sha256 →
  체크포인트 JSON(append-only, 직전 sha256 체인). 이미지 바이트는 메모리에만 있고 디스크에 쓰지 않는다.
  Drive 에는 새 이름 파일만 올린다(삭제 · 덮어쓰기 0). part 를 올린 뒤 체크포인트 전에 끊기면 재시작이
  STATUS.json 범위로 그 part 를 검증해 이어 붙인다.
- 요청 간격 ≥ 0.25 s. 403 · 429 는 사유(reason)만 기록하고 멈춘다. 읽기의 일시 오류(전송 · 5xx)만 최대 3번
  다시 시도하고, 업로드는 다시 시도하지 않는다(중복 방지 — 재시작의 대조가 맡는다).
"""

from __future__ import annotations

import hashlib
import io
import json
import time
import unicodedata
import zipfile
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

COLLECTOR_VERSION = "a-collect-from-index-v1"
INDEX_PREFIX = "scratch-index-v1-"
PART_PREFIX = "raw-candidates-"
OWN_PREFIX = "a-collect-v1-"
CHECKPOINT_SCHEMA = "a-collect-checkpoint-v1"
PLAN_SCHEMA = "a-collect-plan-v1"
MAX_PART_BYTES = 256 * 1024**2
PART_RESERVE = 1024**2
MAX_IMAGE_BYTES = 32 * 1024**2
MAX_PIXELS = 64_000_000
MIN_INTERVAL = 0.25
MAX_RETRIES = 3
UPLOAD_CHUNK = 32 * 1024**2
DRIVE_API = "https://www.googleapis.com/drive/v3/files"
UPLOAD_API = "https://www.googleapis.com/upload/drive/v3/files"
# Collector 선별본과 같은 노출 표지 — 수집본은 학습 승인 · 평가 자격이 없다
EXPOSURE = {"training_ready": False, "training_approved": False, "test_eligible": False,
            "eligible_for_training": False, "eligible_for_final_test": False,
            "selection_exposure": "development_preview", "source_archive_complete": False}
INDEX_FIELDS = ("member", "local_header_offset", "compressed_offset", "compressed_bytes",
                "source_bytes", "next_header_offset", "crc32", "image_sha256")


class CollectStop(RuntimeError):
    """쿼터 · 권한(403 · 429) 이나 재시도 소진 — 사유를 남기고 멈춘다(다음 실행이 체크포인트에서 잇는다)."""

    def __init__(self, reason: str, status: int | None = None):
        super().__init__(reason)
        self.reason, self.status = reason, status


class IntegrityError(ValueError):
    """핀 · 체인 · CRC · sha256 불일치 — 자료가 바뀌었거나 계약이 깨졌다. 자동으로 잇지 않는다."""


def _enc(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def basename(name: str) -> str:
    if not isinstance(name, str) or "\\" in name or any(ord(c) < 32 for c in name):
        raise IntegrityError(f"unsafe member name {name!r}")
    out = PurePosixPath(name).name
    if out in ("", ".", ".."):
        raise IntegrityError(f"unsafe member basename {name!r}")
    return out


def name_key(name: str) -> str:
    """Collector 와 같은 이름 키: NFC basename 의 casefold."""
    return unicodedata.normalize("NFC", basename(name)).casefold()


def sample_id(row: dict) -> str:
    """Collector 의 indexed sample_id 와 같은 값(키 = 이름 키 · image sha256 · local header offset)."""
    keys = [name_key(row["member"]), row["image_sha256"], row["local_header_offset"]]
    return "indexed-" + _sha(_enc(keys))[:32]


# --------------------------------------------------------------------------- Drive 접근


class HttpDrive:
    """Drive v3 REST — session 은 google.auth.transport.requests.AuthorizedSession 같은 것.

    모든 요청 사이 간격 ≥ min_interval. 읽기만 일시 오류에 최대 max_retries 번 다시 시도한다.
    """

    def __init__(self, session, *, min_interval=MIN_INTERVAL, max_retries=MAX_RETRIES,
                 sleep=time.sleep, clock=time.monotonic, backoff=2.0):
        self.session, self.min_interval, self.max_retries = session, min_interval, max_retries
        self.sleep, self.clock, self.backoff = sleep, clock, backoff
        self._last = None
        self.stats = Counter()

    def _pace(self):
        if self._last is not None:
            wait = self.min_interval - (self.clock() - self._last)
            if wait > 0:
                self.sleep(wait)
        self._last = self.clock()

    @staticmethod
    def _reason(resp) -> str:
        try:
            err = resp.json().get("error", {})
            errors = err.get("errors") or [{}]
            return str(errors[0].get("reason") or err.get("status") or "unknown")
        except Exception:  # noqa: BLE001 — 본문이 JSON 이 아니어도 사유 없이 멈춘다
            return "unknown"

    def _request(self, method, url, *, ok, retry=True, **kw):
        attempts = 1 + (self.max_retries if retry else 0)
        last = "unknown"
        for attempt in range(attempts):
            if attempt:
                self.stats["retries"] += 1
                self.sleep(self.backoff * 2 ** (attempt - 1))
            self._pace()
            self.stats["requests"] += 1
            try:
                resp = self.session.request(method, url, timeout=120, **kw)
            except Exception as exc:  # noqa: BLE001 — 전송 오류(연결 · 시간 초과)
                last = f"transport:{type(exc).__name__}"
                continue
            if resp.status_code in ok:
                return resp
            if resp.status_code in (403, 429):
                raise CollectStop(f"http_{resp.status_code}:{self._reason(resp)}",
                                  resp.status_code)
            if resp.status_code >= 500:
                last = f"http_{resp.status_code}:{self._reason(resp)}"
                continue
            raise CollectStop(f"http_{resp.status_code}:{self._reason(resp)}", resp.status_code)
        raise CollectStop(f"retries_exhausted:{last}")

    def metadata(self, file_id):
        resp = self._request("GET", f"{DRIVE_API}/{file_id}", ok=(200,), params={
            "fields": "id,name,version,size,md5Checksum", "supportsAllDrives": "true"})
        return resp.json()

    def list_folder(self, folder_id):
        files, token = [], None
        while True:
            params = {"q": f"'{folder_id}' in parents and trashed = false", "pageSize": 1000,
                      "fields": "files(id,name,size,md5Checksum),nextPageToken,incompleteSearch",
                      "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"}
            if token:
                params["pageToken"] = token
            page = self._request("GET", DRIVE_API, ok=(200,), params=params).json()
            if page.get("incompleteSearch"):
                raise CollectStop("incomplete_folder_listing")
            files.extend(page.get("files", []))
            token = page.get("nextPageToken")
            if not token:
                return files

    def get_range(self, file_id, start, end):
        resp = self._request("GET", f"{DRIVE_API}/{file_id}", ok=(206,),
                             params={"alt": "media", "supportsAllDrives": "true"},
                             headers={"Range": f"bytes={start}-{end}"})
        data = resp.content
        if len(data) != end - start + 1:
            raise IntegrityError("range length mismatch")
        self.stats["bytes_read"] += len(data)
        return data

    def download(self, file_id):
        resp = self._request("GET", f"{DRIVE_API}/{file_id}", ok=(200,),
                             params={"alt": "media", "supportsAllDrives": "true"})
        self.stats["bytes_read"] += len(resp.content)
        return resp.content

    def upload(self, folder_id, name, payload, mime):
        """새 파일 하나(재개 가능 업로드, 다시 시도 없음)."""
        meta = {"name": name, "parents": [folder_id],
                "description": "Development selection; not training approved or test eligible."}
        resp = self._request("POST", UPLOAD_API, ok=(200,), retry=False, params={
            "uploadType": "resumable", "supportsAllDrives": "true",
            "fields": "id,name,size,md5Checksum"}, json=meta,
            headers={"X-Upload-Content-Type": mime, "X-Upload-Content-Length": str(len(payload))})
        location = resp.headers["Location"]
        total, pos = len(payload), 0
        while True:
            end = min(pos + UPLOAD_CHUNK, total) - 1
            resp = self._request("PUT", location, ok=(200, 201, 308), retry=False,
                                 allow_redirects=False,
                                 data=payload[pos:end + 1],
                                 headers={"Content-Range": f"bytes {pos}-{end}/{total}"})
            self.stats["bytes_uploaded"] += end + 1 - pos
            if resp.status_code in (200, 201):
                return resp.json()
            pos = end + 1
            if pos >= total:
                raise CollectStop("upload_not_finalized")


class RangeFile(io.RawIOBase):
    """Drive 파일을 Range GET 으로 읽는 seekable 파일 — zipfile 이 central directory 와 멤버만 읽게 한다."""

    def __init__(self, drive, file_id, size, block=1024**2):
        self.drive, self.file_id, self.size, self.block = drive, file_id, int(size), block
        self.pos, self._cache = 0, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def _block(self, i):
        if i not in self._cache:
            start = i * self.block
            self._cache = {i: self.drive.get_range(self.file_id, start,
                                                   min(start + self.block, self.size) - 1)}
        return self._cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            i, off = divmod(self.pos, self.block)
            chunk = self._block(i)[off:off + n - len(out)]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def _download_verified(drive, doc) -> bytes:
    data = drive.download(doc["id"])
    if doc.get("md5Checksum") and hashlib.md5(data).hexdigest() != doc["md5Checksum"]:
        raise IntegrityError(f"{doc['name']}: md5 differs from Drive metadata")
    return data


# --------------------------------------------------------------------------- 색인


def _zip_files(data: bytes, limit=16 * 1024**2) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        if sum(i.file_size for i in zf.infolist()) > limit:
            raise IntegrityError("index artifact too large")
        return {n: zf.read(n) for n in zf.namelist()}


def load_index(drive, folder_id, pin: dict) -> list[dict]:
    """색인 체인 전체를 검증해 행 목록을 돌려준다. pin: source{id,size} · final_status_sha256 · count."""
    docs = [d for d in drive.list_folder(folder_id) if d["name"].startswith(INDEX_PREFIX)]
    by_name = {d["name"]: d for d in docs}
    if len(by_name) != len(docs) or len(docs) % 2:
        raise IntegrityError("duplicate or unpaired index artifacts")
    rows, previous, state = [], None, None
    for seq in range(1, len(docs) // 2 + 1):
        base = f"{INDEX_PREFIX}{seq:06d}"
        seg_doc, st_doc = by_name.get(base + "-segment.zip"), by_name.get(base + "-status.zip")
        if seg_doc is None or st_doc is None:
            raise IntegrityError(f"missing index segment/status {seq}")
        st_bytes = _download_verified(drive, st_doc)
        receipt = json.loads(_zip_files(st_bytes)["status.json"])
        if (receipt.get("status") != "segment_readback_sha256_verified"
                or receipt["segment"]["file_id"] != seg_doc["id"]):
            raise IntegrityError(f"index receipt {seq} unverified")
        seg_bytes = _download_verified(drive, seg_doc)
        if _sha(seg_bytes) != receipt["segment"]["sha256"]:
            raise IntegrityError(f"index segment {seq} sha256 differs from receipt")
        seg = _zip_files(seg_bytes)
        ckpt = json.loads(seg["checkpoint.json"])
        if receipt["checkpoint"] != ckpt:
            raise IntegrityError(f"index checkpoint {seq} differs from receipt")
        new = [json.loads(x) for x in seg["index.jsonl"].splitlines() if x.strip()]
        cursor = state["next_header_offset"] if state else ckpt["initial_offset"]
        for r in new:
            if r["local_header_offset"] != cursor or r["next_header_offset"] <= cursor:
                raise IntegrityError(f"index rows noncontiguous in segment {seq}")
            cursor = r["next_header_offset"]
        source = ckpt["source"]
        if (str(source["id"]), int(source["size"])) != (pin["source"]["id"], int(pin["source"]["size"])):
            raise IntegrityError("index source differs from the pinned source")
        if (ckpt["sequence"] != seq or ckpt["previous_status_sha256"] != previous
                or ckpt["next_header_offset"] != cursor
                or ckpt["indexed_member_count"] != len(rows) + len(new)
                or (state and ckpt["source"] != state["source"])):
            raise IntegrityError(f"index chain broken at {seq}")
        rows.extend(new)
        state, previous = ckpt, _sha(st_bytes)
    if previous != pin["final_status_sha256"] or len(rows) != pin["count"]:
        raise IntegrityError(f"index tip {previous} / {len(rows)} differs from the pin")
    return rows


# --------------------------------------------------------------------------- 기존 선별본


@dataclass
class Existing:
    names: set = field(default_factory=set)
    shas: set = field(default_factory=set)
    offsets: set = field(default_factory=set)
    rejected_shas: set = field(default_factory=set)
    pairs: int = 0
    parts: int = 0

    def contains(self, row) -> str | None:
        if name_key(row["member"]) in self.names or row["image_sha256"] in self.shas \
                or row["local_header_offset"] in self.offsets:
            return "already_collected"
        if row["image_sha256"] in self.rejected_shas:
            return "previously_rejected"
        return None


def read_part_meta(drive, doc) -> tuple[list[dict], dict]:
    """part ZIP 의 manifest.jsonl · STATUS.json 만 Range 로 읽는다."""
    with zipfile.ZipFile(RangeFile(drive, doc["id"], doc["size"])) as zf:
        manifest = [json.loads(x) for x in zf.read("manifest.jsonl").splitlines() if x.strip()]
        status = json.loads(zf.read("STATUS.json")) if "STATUS.json" in zf.namelist() else {}
    return manifest, status


def existing_selection(drive, folder_id) -> Existing:
    out = Existing()
    for doc in sorted(drive.list_folder(folder_id), key=lambda d: d["name"]):
        if not (doc["name"].startswith(PART_PREFIX) and doc["name"].endswith(".zip")):
            continue
        manifest, status = read_part_meta(drive, doc)
        out.parts += 1
        for r in manifest:
            out.names.add(name_key(r["member"]))
            out.shas.add(r["image_sha256"])
            out.offsets.add(r["local_header_offset"])
            out.pairs += 1
        for x in status.get("excluded") or []:
            if isinstance(x, dict) and x.get("image_sha256"):
                out.rejected_shas.add(x["image_sha256"])
    out.rejected_shas -= out.shas
    return out


# --------------------------------------------------------------------------- 대상 계획


def _h(seed, s) -> str:
    return _sha(f"{seed}\x00{s}".encode())


def build_plan(pool_rows, index_rows, existing: Existing, pins: dict, seed: str) -> dict:
    """pool v1 ∩ 색인 − 기존 = 대상. 묶음 라운드로빈(묶음 · 묶음 안 순서 모두 seed 해시)."""
    idx = defaultdict(list)
    for r in index_rows:
        idx[name_key(r["member"])].append(r)
    pool = defaultdict(list)
    for p in pool_rows:
        pool[name_key(p["image_key"])].append(p)
    skipped = Counter()
    by_group = defaultdict(list)
    for key, ps in sorted(pool.items()):
        if len(ps) != 1:
            skipped["ambiguous_pool_name"] += len(ps)
            continue
        cands = idx.get(key, [])
        if not cands:
            skipped["not_in_index"] += 1
            continue
        if len(cands) != 1:
            skipped["ambiguous_index_name"] += 1
            continue
        r, p = cands[0], ps[0]
        if r.get("member_crc_checked") is not True:
            skipped["index_crc_unchecked"] += 1
            continue
        why = existing.contains(r)
        if why:
            skipped[why] += 1
            continue
        item = {k: r[k] for k in INDEX_FIELDS}
        item.update({k: p[k] for k in ("image_key", "label_archive", "label_member",
                                         "label_member_sha256", "width", "height", "part",
                                         "part_tier", "official_split", "group_id",
                                         "max_area_ratio", "other_class_ids")})
        by_group[p["group_id"]].append(item)
    groups = sorted(by_group, key=lambda g: _h(seed, g))
    queues = {g: sorted(by_group[g], key=lambda it: _h(seed, it["image_key"])) for g in groups}
    items, depth = [], 0
    while len(items) < sum(len(q) for q in queues.values()):
        for g in groups:
            if depth < len(queues[g]):
                items.append(queues[g][depth])
        depth += 1
    body = {"schema": PLAN_SCHEMA, "collector_version": COLLECTOR_VERSION, "seed": seed,
            "pins": pins, "existing": {"pairs": existing.pairs, "parts": existing.parts,
                                       "rejected": len(existing.rejected_shas)},
            "skipped": dict(sorted(skipped.items())), "items": items}
    return {**body, "plan_sha256": _sha(_enc(body))}


def plan_name(plan) -> str:
    return f"{OWN_PREFIX}plan-{plan['plan_sha256'][:16]}.json"


def checkpoint_name(plan_sha, seq) -> str:
    return f"{OWN_PREFIX}ckpt-{plan_sha[:16]}-{seq:06d}.json"


def part_name(plan_sha, part_no) -> str:
    return f"{PART_PREFIX}a-{plan_sha[:16]}-{part_no:05d}.zip"


def load_plans(drive, folder_id) -> list[dict]:
    out = []
    for doc in drive.list_folder(folder_id):
        if doc["name"].startswith(OWN_PREFIX + "plan-"):
            plan = json.loads(_download_verified(drive, doc))
            body = {k: v for k, v in plan.items() if k != "plan_sha256"}
            if _sha(_enc(body)) != plan.get("plan_sha256") or doc["name"] != plan_name(plan):
                raise IntegrityError(f"{doc['name']}: plan sha256 mismatch")
            out.append(plan)
    return out


# --------------------------------------------------------------------------- 멤버 읽기 · 검증


def _decode_name(raw: bytes, flags: int) -> str:
    """zipio 와 같은 규칙: UTF-8 플래그면 UTF-8, 아니면 UTF-8 → cp949 → cp437."""
    if flags & 0x800:
        return raw.decode("utf-8")
    for enc in ("utf-8", "cp949"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("cp437")


def fetch_member(drive, source_id, item) -> bytes:
    """local header ~ 압축 끝을 Range GET 한 번에 읽고 inflate → CRC32 · 길이 · sha256 · JPEG 대조."""
    start, cstart, csize = item["local_header_offset"], item["compressed_offset"], item["compressed_bytes"]
    if not 0 <= start < cstart or csize <= 0 or item["source_bytes"] > MAX_IMAGE_BYTES:
        raise IntegrityError(f"{item['image_key']}: invalid index bounds")
    raw = drive.get_range(source_id, start, cstart + csize - 1)
    if raw[:4] != b"PK\x03\x04":
        raise IntegrityError(f"{item['image_key']}: no local header at offset")
    method = int.from_bytes(raw[8:10], "little")
    n_name, n_extra = int.from_bytes(raw[26:28], "little"), int.from_bytes(raw[28:30], "little")
    if 30 + n_name + n_extra != cstart - start:
        raise IntegrityError(f"{item['image_key']}: local header length differs from index")
    flags, name_raw = int.from_bytes(raw[6:8], "little"), raw[30:30 + n_name]
    if name_key(_decode_name(name_raw, flags)) != name_key(item["member"]):
        raise IntegrityError(f"{item['image_key']}: member name differs from index")
    comp = raw[cstart - start:]
    if method == 8:
        d = zlib.decompressobj(-15)
        data = d.decompress(comp, item["source_bytes"] + 1)
        if d.unconsumed_tail or not d.eof:
            raise IntegrityError(f"{item['image_key']}: deflate stream incomplete")
    elif method == 0:
        data = comp
    else:
        raise IntegrityError(f"{item['image_key']}: unsupported compression {method}")
    if (len(data) != item["source_bytes"] or f"{zlib.crc32(data):08x}" != item["crc32"]
            or _sha(data) != item["image_sha256"]):
        raise IntegrityError(f"{item['image_key']}: CRC · size · sha256 differ from index")
    if not data.startswith(b"\xff\xd8\xff"):
        raise IntegrityError(f"{item['image_key']}: not a JPEG")
    return data


def decoded_size(payload: bytes) -> tuple[int, int]:
    """EXIF 회전을 적용하지 않은 저장 크기(Collector 검증기와 같은 기준)."""
    import warnings

    from PIL import Image

    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(payload)) as im:
            if im.format != "JPEG" or im.width * im.height > MAX_PIXELS:
                raise ValueError("unsupported image or pixel limit")
            im.load()
            return im.width, im.height


class ZipLabelReader:
    """라벨 ZIP(TL · VL) 멤버 읽기 — 이름은 zipio 규칙(NFC). 경로는 check_read_path 를 거친다."""

    def __init__(self, archives: dict[str, Path], *, env=None, content_dir=None):
        from data.paths import check_read_path

        self.paths = {unicodedata.normalize("NFC", k): check_read_path(v, env=env, content_dir=content_dir)
                      for k, v in archives.items()}
        self._open = {}

    def read(self, archive: str, member: str) -> bytes:
        from data.zipio import list_members, read_member

        archive = unicodedata.normalize("NFC", archive)
        if archive not in self._open:
            zf = zipfile.ZipFile(self.paths[archive])
            self._open[archive] = (zf, {e.name: e for e in list_members(zf)})
        zf, entries = self._open[archive]
        entry = entries.get(unicodedata.normalize("NFC", member))
        if entry is None:
            raise IntegrityError(f"{archive}: label member {member} missing")
        data, _ = read_member(zf, entry)
        return data

    def close(self):
        for zf, _ in self._open.values():
            zf.close()
        self._open.clear()


# --------------------------------------------------------------------------- 상태 · 재시작


def _new_state(plan) -> dict:
    return {"schema": CHECKPOINT_SCHEMA, "collector_version": COLLECTOR_VERSION,
            "plan_sha256": plan["plan_sha256"], "plan_items": len(plan["items"]), "sequence": 0,
            "previous_sha256": None, "next_index": 0, "parts": [], "excluded": [],
            "counts": {"saved": 0, "excluded": {}}, "stop": None}


def _status_of_part(payload: bytes) -> tuple[dict, list[dict]]:
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        if zf.testzip() is not None:
            raise IntegrityError("part ZIP CRC error")
        return (json.loads(zf.read("STATUS.json")),
                [json.loads(x) for x in zf.read("manifest.jsonl").splitlines() if x.strip()])


class Collector:
    """한 계획(plan)을 체크포인트 단위로 수집한다. drive · label_reader 는 주입(합성 시험은 가짜)."""

    def __init__(self, drive, plan, *, folder_id, source_pin, label_reader,
                 part_bytes=MAX_PART_BYTES, now=None, log=print, after_upload=None):
        self.drive, self.plan, self.folder = drive, plan, folder_id
        self.source_pin, self.labels = source_pin, label_reader
        self.part_bytes, self.log = part_bytes, log
        self.part_limit = part_bytes - min(PART_RESERVE, part_bytes // 16)  # manifest · STATUS 몫
        self.now = now or (lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        self.after_upload = after_upload  # 시험용: part 업로드 직후 · 체크포인트 전 강제 중단
        self.sha = plan["plan_sha256"]

    # ---- 원격 상태
    def _listing(self):
        docs = self.drive.list_folder(self.folder)
        listing = {d["name"]: d for d in docs}
        if len(listing) != len(docs):
            raise IntegrityError("duplicate Drive filename in collection folder")
        return listing

    def _check_source(self):
        m = self.drive.metadata(self.source_pin["id"])
        got = (str(m.get("version")), int(m.get("size", -1)), m.get("md5Checksum"))
        want = (str(self.source_pin["version"]), int(self.source_pin["size"]),
                self.source_pin["md5Checksum"])
        if got != want:
            raise IntegrityError(f"source metadata {got} differs from pin {want}")

    def _put_new(self, name, payload, mime, listing=None):
        listing = self._listing() if listing is None else listing
        if name in listing:
            raise IntegrityError(f"{name} already exists on Drive — never overwritten")
        doc = self.drive.upload(self.folder, name, payload, mime)
        back = self.drive.download(doc["id"])
        if _sha(back) != _sha(payload) or (doc.get("md5Checksum")
                                           and doc["md5Checksum"] != hashlib.md5(payload).hexdigest()):
            raise IntegrityError(f"{name}: readback sha256 differs")
        return {"name": name, "file_id": doc["id"], "sha256": _sha(payload), "bytes": len(payload)}

    def write_checkpoint(self, state):
        state = {**state, "sequence": state["sequence"] + 1, "written_at": self.now()}
        payload = _enc(state) + b"\n"
        self._put_new(checkpoint_name(self.sha, state["sequence"]), payload, "application/json")
        state["previous_sha256"] = _sha(payload)
        return state

    def _verify_part(self, doc, *, part_no, first_index, end_index=None, expected_sha=None):
        payload = _download_verified(self.drive, doc)
        if expected_sha and _sha(payload) != expected_sha:
            raise IntegrityError(f"{doc['name']}: sha256 differs from checkpoint")
        status, manifest = _status_of_part(payload)
        end = status.get("end_index")
        if (status.get("plan_sha256") != self.sha or status.get("collector_version") != COLLECTOR_VERSION
                or status.get("part_no") != part_no or status.get("first_index") != first_index
                or type(end) is not int or not first_index <= end <= len(self.plan["items"])
                or (end_index is not None and end != end_index)
                or status.get("count") != len(manifest)
                or any(status.get(key) != value for key, value in EXPOSURE.items())):
            raise IntegrityError(f"{doc['name']}: part status differs from plan or checkpoint")
        excluded = status.get("excluded") or []
        excluded_by_index = {}
        for item in excluded:
            index = item.get("index") if isinstance(item, dict) else None
            if (type(index) is not int or not first_index <= index < end
                    or index in excluded_by_index
                    or item.get("image_sha256") != self.plan["items"][index]["image_sha256"]
                    or item.get("image_key") != self.plan["items"][index]["image_key"]):
                raise IntegrityError(f"{doc['name']}: excluded item differs from plan range")
            excluded_by_index[index] = item
        accepted = [index for index in range(first_index, end) if index not in excluded_by_index]
        if len(accepted) != len(manifest):
            raise IntegrityError(f"{doc['name']}: manifest does not partition plan range")
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            names = zf.namelist()
            if len(names) != len(set(names)):
                raise IntegrityError(f"{doc['name']}: duplicate ZIP member")
            expected_paths = {"manifest.jsonl", "STATUS.json"}
            for index, row in zip(accepted, manifest, strict=True):
                item = self.plan["items"][index]
                label = self.labels.read(item["label_archive"], item["label_member"])
                expected = self._row(item, label)
                if row != expected:
                    raise IntegrityError(f"{doc['name']}: manifest row differs from plan index {index}")
                image = zf.read(row["raw_path"])
                stored_label = zf.read(row["label_path"])
                if (len(image) != item["source_bytes"] or _sha(image) != item["image_sha256"]
                        or f"{zlib.crc32(image):08x}" != item["crc32"]
                        or not image.startswith(b"\xff\xd8\xff")
                        or _sha(stored_label) != item["label_member_sha256"]
                        or stored_label != label):
                    raise IntegrityError(f"{doc['name']}: stored image or label differs from plan")
                expected_paths.update((row["raw_path"], row["label_path"]))
            if set(names) != expected_paths:
                raise IntegrityError(f"{doc['name']}: unexpected ZIP members")
        return payload, status, manifest, accepted

    def _verify_checkpoint_parts(self, state, listing):
        accepted, status_excluded, seen = [], [], set()
        for part_no, part in enumerate(state["parts"]):
            name = part.get("name")
            doc = listing.get(name)
            if (name in seen or doc is None or doc.get("id") != part.get("file_id")
                    or int(doc.get("size", -1)) != part.get("bytes")
                    or name != part_name(self.sha, part_no)):
                raise IntegrityError(f"checkpoint part {name!r} is missing or differs")
            seen.add(name)
            _, status, manifest, indices = self._verify_part(
                doc, part_no=part_no, first_index=part.get("first_index"),
                end_index=part.get("end_index"), expected_sha=part.get("sha256"))
            if part.get("count") != len(manifest):
                raise IntegrityError(f"{name}: checkpoint part count differs")
            accepted.extend(indices)
            status_excluded.extend(status.get("excluded") or [])
        excluded = state.get("excluded") or []
        excluded_indices = [item.get("index") for item in excluded if isinstance(item, dict)]
        if (len(excluded_indices) != len(excluded) or len(set(excluded_indices)) != len(excluded_indices)
                or any(item not in excluded for item in status_excluded)
                or set(accepted) & set(excluded_indices)
                or set(accepted) | set(excluded_indices) != set(range(state["next_index"]))
                or state["counts"]["saved"] != len(accepted)
                or state["counts"]["excluded"] != dict(sorted(Counter(
                    item["reason"] for item in excluded).items()))):
            raise IntegrityError("checkpoint parts and exclusions do not partition completed plan range")

    def resume(self) -> dict:
        """원격 체크포인트 체인을 검증해 마지막 상태를 돌려준다. 체크포인트 없이 올라간 part 는 이어 붙인다."""
        listing = self._listing()
        if plan_name(self.plan) not in listing:
            self._put_new(plan_name(self.plan), _enc(self.plan) + b"\n", "application/json", listing)
            listing = self._listing()
        prefix = f"{OWN_PREFIX}ckpt-{self.sha[:16]}-"
        names = sorted(n for n in listing if n.startswith(prefix))
        state = _new_state(self.plan)
        for i, n in enumerate(names, start=1):
            if n != checkpoint_name(self.sha, i):
                raise IntegrityError(f"checkpoint chain gap at {n}")
            payload = _download_verified(self.drive, listing[n])
            ck = json.loads(payload)
            if (ck.get("schema") != CHECKPOINT_SCHEMA or ck["plan_sha256"] != self.sha
                    or ck["sequence"] != i or ck["previous_sha256"] != state["previous_sha256"]):
                raise IntegrityError(f"{n}: checkpoint chain mismatch")
            state = {**ck, "previous_sha256": _sha(payload)}
        self._verify_checkpoint_parts(state, listing)
        own = sorted(n for n in listing if n.startswith(f"{PART_PREFIX}a-{self.sha[:16]}-"))
        known = {p["name"] for p in state["parts"]}
        orphans = [n for n in own if n not in known]
        if len(orphans) > 1:
            raise IntegrityError(f"{len(orphans)} parts without checkpoint — reconcile by hand")
        if orphans:
            state = self._adopt(state, listing[orphans[0]])
        return state

    def _adopt(self, state, doc):
        expect = part_name(self.sha, len(state["parts"]))
        if doc["name"] != expect:
            raise IntegrityError(f"orphan part {doc['name']} is not the next part {expect}")
        payload, status, manifest, _ = self._verify_part(
            doc, part_no=len(state["parts"]), first_index=state["next_index"])
        self.log(json.dumps({"phase": "orphan_part_adopted", "name": doc["name"],
                             "count": len(manifest)}, ensure_ascii=False))
        state = self._advance(state, {"name": doc["name"], "file_id": doc["id"],
                                      "sha256": _sha(payload), "bytes": len(payload),
                                      "count": len(manifest), "first_index": status["first_index"],
                                      "end_index": status["end_index"]},
                              status["end_index"], status.get("excluded") or [])
        return self.write_checkpoint(state)

    @staticmethod
    def _advance(state, part, end_index, excluded):
        counts = Counter(state["counts"]["excluded"])
        counts.update(x["reason"] for x in excluded)
        return {**state, "next_index": end_index,
                "parts": state["parts"] + ([part] if part else []),
                "excluded": state["excluded"] + list(excluded),
                "counts": {"saved": state["counts"]["saved"] + (part["count"] if part else 0),
                           "excluded": dict(sorted(counts.items()))}}

    # ---- 수집
    def _row(self, item, label_payload) -> dict:
        ratio = item["max_area_ratio"]
        size = "small" if ratio < 0.05 else "medium" if ratio < 0.15 else "large"
        return {**{k: item[k] for k in INDEX_FIELDS}, "member_crc_checked": True,
                "jpeg_magic_checked": True,
                "source_file_id": self.source_pin["id"], "source_version": self.source_pin["version"],
                "source_size": int(self.source_pin["size"]),
                "source_width": item["width"], "source_height": item["height"],
                "image_name_candidate": basename(item["member"]), "sample_id": sample_id(item),
                "selection_stratum": [item["part"], size], "selection_seed": self.plan["seed"],
                "index_status_sha256": self.plan["pins"]["index"]["final_status_sha256"], **EXPOSURE,
                "raw_path": "raw/" + basename(item["member"]),
                "label_path": "labels/" + basename(item["label_member"]),
                "label_sha256": _sha(label_payload),
                "label_match": "pool_v1_label_member_sha256_dimensions", "geometry_checked": False,
                "image_key": item["image_key"], "label_archive": item["label_archive"],
                "label_member": item["label_member"], "group_id": item["group_id"],
                "part": item["part"], "part_tier": item["part_tier"],
                "official_split": item["official_split"], "max_area_ratio": ratio,
                "other_class_ids": item["other_class_ids"], "plan_sha256": self.sha,
                "collector_version": COLLECTOR_VERSION}

    def _build_part(self, part_no, first, end, pending, excluded) -> bytes:
        buf = io.BytesIO()
        written = {}
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            for row, image, label in pending:
                zf.writestr(row["raw_path"], image)
                if row["label_path"] in written:
                    if written[row["label_path"]] != row["label_sha256"]:
                        raise IntegrityError(f"conflicting label basename {row['label_path']}")
                else:
                    zf.writestr(row["label_path"], label)
                    written[row["label_path"]] = row["label_sha256"]
            zf.writestr("manifest.jsonl", b"\n".join(_enc(r) for r, _, _ in pending) + b"\n")
            zf.writestr("STATUS.json", _enc({
                **EXPOSURE, "status": "collection_only_pending_upload_verification",
                "collector_version": COLLECTOR_VERSION, "plan_sha256": self.sha,
                "part_no": part_no, "first_index": first, "end_index": end, "count": len(pending),
                "excluded": excluded,
                "excluded_counts": dict(sorted(Counter(x["reason"] for x in excluded).items()))}))
        return buf.getvalue()

    def _flush(self, state, end, pending, excluded):
        self._check_source()
        part = None
        if pending:
            part_no = len(state["parts"])
            payload = self._build_part(part_no, state["next_index"], end, pending, excluded)
            part = {**self._put_new(part_name(self.sha, part_no), payload, "application/zip"),
                    "count": len(pending), "first_index": state["next_index"], "end_index": end}
            self.log(json.dumps({"phase": "part_verified", "name": part["name"],
                                 "count": part["count"], "bytes": part["bytes"]}, ensure_ascii=False))
            if self.after_upload:
                self.after_upload(part)
        state = self._advance(state, part, end, excluded)
        state = self.write_checkpoint(state)
        self.log(json.dumps({"phase": "checkpoint_written", "sequence": state["sequence"],
                             "next_index": state["next_index"], "saved": state["counts"]["saved"]},
                            ensure_ascii=False))
        return state

    def run(self, *, max_items=None, max_seconds=None, clock=time.monotonic) -> dict:
        state = {**self.resume(), "stop": None}
        self._check_source()
        began, items, first = clock(), self.plan["items"], state["next_index"]
        pending, pending_bytes, excluded, i = [], 0, [], state["next_index"]
        stop = None
        try:
            while i < len(items):
                if max_items is not None and i - first >= max_items:
                    break
                if max_seconds is not None and clock() - began >= max_seconds:
                    break
                item = items[i]
                image = fetch_member(self.drive, self.source_pin["id"], item)
                try:
                    w, h = decoded_size(image)
                except Exception as exc:  # noqa: BLE001 — 디코드 실패는 제외 사유로만 남긴다
                    excluded.append({"index": i, "image_key": item["image_key"],
                                     "image_sha256": item["image_sha256"],
                                     "reason": "image_decode_failed", "error": type(exc).__name__})
                    i += 1
                    continue
                if (w, h) != (item["width"], item["height"]):
                    excluded.append({"index": i, "image_key": item["image_key"],
                                     "image_sha256": item["image_sha256"],
                                     "reason": "decoded_dimensions_mismatch",
                                     "label_dimensions": [item["width"], item["height"]],
                                     "decoded_dimensions": [w, h]})
                    i += 1
                    continue
                label = self.labels.read(item["label_archive"], item["label_member"])
                if _sha(label) != item["label_member_sha256"]:
                    raise IntegrityError(f"{item['image_key']}: label sha256 differs from pool v1")
                row = self._row(item, label)
                size = len(image) + len(label) + len(_enc(row)) + 1024
                if size > self.part_limit:
                    raise IntegrityError(f"{item['image_key']}: pair cannot fit a part")
                if pending and pending_bytes + size > self.part_limit:
                    state = self._flush(state, i, pending, excluded)
                    pending, pending_bytes, excluded = [], 0, []
                pending.append((row, image, label))
                pending_bytes += size
                i += 1
            if pending or excluded:
                state = self._flush(state, i, pending, excluded)
                pending, excluded = [], []
        except CollectStop as exc:
            stop = {"reason": exc.reason, "status": exc.status, "at_index": i}
            self.log(json.dumps({"phase": "collection_stopped", **stop}, ensure_ascii=False))
            try:  # 사유를 체인에 남긴다(이 요청도 막히면 출력에만 남는다). 읽은 미저장분은 다음 실행이 다시 읽는다
                state = self.write_checkpoint({**state, "stop": stop})
            except CollectStop:
                pass
        done = state["next_index"] >= len(items)
        return {"status": "plan_complete" if done else ("stopped" if stop else "paused"),
                "stop": stop, "sequence": state["sequence"], "next_index": state["next_index"],
                "plan_items": len(items), "saved": state["counts"]["saved"],
                "excluded": state["counts"]["excluded"], "parts": len(state["parts"]),
                "drive_stats": dict(getattr(self.drive, "stats", {}))}


# --------------------------------------------------------------------------- Colab 입구


def build_pool_rows(label_roots, pool_pin: dict, *, env=None, content_dir=None) -> list[dict]:
    """마운트된 TL · VL 라벨 ZIP 으로 감사 → pool v1. 이미지 수 · input_digest 가 Mac 결과 핀과 같아야 한다."""
    from data.audit import run_label_audit
    from data.paths import LabelApproval, RealDataAccessDenied, approved_label_archives, is_colab
    from data.scratch_pool import build_pools, load_pool_config
    from data.split import load_split_config

    if not is_colab(env, content_dir):
        raise RealDataAccessDenied("pool v1 rebuild from mounted label ZIPs runs on Colab only")
    appr = LabelApproval(approved=True, roots=tuple(Path(r).resolve() for r in label_roots),
                         ref="data_access_policy")
    res = run_label_audit(approved_label_archives(appr))
    pools = build_pools(res.images, load_pool_config(), load_split_config())
    s = pools.summary
    if (s["scratch"]["images"], s["input_digest"]) != (pool_pin["images"], pool_pin["input_digest"]):
        raise IntegrityError(f"pool v1 {s['scratch']['images']} / {s['input_digest']} differs from pin")
    return pools.scratch


def make_session():
    """Colab 사용자 인증 → Drive 범위 AuthorizedSession(값은 출력하지 않는다)."""
    import google.auth
    from google.auth.transport.requests import AuthorizedSession
    from google.colab import auth

    auth.authenticate_user()
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
    return AuthorizedSession(creds)
