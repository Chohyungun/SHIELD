"""1028a 색인 기반 수집 — 합성 전 경로 시험(네트워크 0, 가짜 Drive · 가짜 원천 · 가짜 라벨)."""

import hashlib
import io
import json
import zipfile

import pytest
from PIL import Image

from data import collect_from_index as cfi
from data.fixtures import SYNTHETIC_DESCRIPTION

SOURCE = {"id": "src-synthetic", "version": "6", "size": 0, "md5Checksum": ""}
FOLDER = "folder-synthetic"
TL = "TL_도막 손상_스크래치.zip"


class FakeDrive:
    """files: id → {name, parent, data}. fail(op, file_id) 가 예외를 던지면 그 요청을 막는다."""

    def __init__(self):
        self.files, self.n, self.fail = {}, 0, None
        self.stats = {"requests": 0}

    def _check(self, op, fid):
        self.stats["requests"] += 1
        if self.fail:
            self.fail(op, fid)

    def add(self, name, data, parent=FOLDER, fid=None):
        self.n += 1
        fid = fid or f"id{self.n:04d}"
        self.files[fid] = {"name": name, "parent": parent, "data": data}
        return fid

    def _doc(self, fid):
        f = self.files[fid]
        return {"id": fid, "name": f["name"], "size": str(len(f["data"])), "version": "6",
                "md5Checksum": hashlib.md5(f["data"]).hexdigest()}

    def metadata(self, fid):
        self._check("metadata", fid)
        return self._doc(fid)

    def list_folder(self, folder):
        self._check("list", folder)
        return [self._doc(i) for i, f in self.files.items() if f["parent"] == folder]

    def get_range(self, fid, start, end):
        self._check("range", fid)
        return self.files[fid]["data"][start:end + 1]

    def download(self, fid):
        self._check("download", fid)
        return self.files[fid]["data"]

    def upload(self, folder, name, payload, mime):
        self._check("upload", name)
        return self._doc(self.add(name, bytes(payload), folder))

    def names(self, prefix=""):
        return sorted(f["name"] for f in self.files.values() if f["name"].startswith(prefix))


def _jpeg(w, h, seed):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), ((seed * 37) % 256, (seed * 11) % 256, 90)).save(buf, "JPEG")
    return buf.getvalue()


def _label(name, w, h):
    return json.dumps({"info": {"description": SYNTHETIC_DESCRIPTION},
                       "images": [{"id": 1, "file_name": name, "width": w, "height": h}],
                       "annotations": [{"image_id": 1, "category_id": 302,
                                        "bbox": [1, 1, w / 2, h / 2]}]}).encode()


def _zip(files, method=zipfile.ZIP_DEFLATED):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as zf:
        for n, d in files.items():
            zf.writestr(n, d)
    return buf.getvalue()


def _index_rows(source_bytes):
    rows = []
    with zipfile.ZipFile(io.BytesIO(source_bytes)) as zf:
        infos = sorted(zf.infolist(), key=lambda i: i.header_offset)
        ends = [i.header_offset for i in infos[1:]] + [zf.start_dir]
        for info, nxt in zip(infos, ends):
            h = source_bytes[info.header_offset:info.header_offset + 30]
            cstart = (info.header_offset + 30 + int.from_bytes(h[26:28], "little")
                      + int.from_bytes(h[28:30], "little"))
            data = zf.read(info)
            rows.append({"member": info.filename, "local_header_offset": info.header_offset,
                         "compressed_offset": cstart, "compressed_bytes": info.compress_size,
                         "source_bytes": info.file_size, "next_header_offset": nxt,
                         "crc32": f"{info.CRC:08x}", "member_crc_checked": True,
                         "jpeg_magic_checked": True,
                         "image_sha256": hashlib.sha256(data).hexdigest()})
    return rows


def _publish_index(drive, rows, source, per_segment=3):
    previous, count, cursor = None, 0, 0
    for seq, s in enumerate(range(0, len(rows), per_segment), start=1):
        seg_rows = rows[s:s + per_segment]
        count += len(seg_rows)
        cursor = seg_rows[-1]["next_header_offset"]
        ckpt = {"source": {"id": source["id"], "version": "6", "size": source["size"]},
                "initial_offset": 0, "sequence": seq, "previous_status_sha256": previous,
                "next_header_offset": cursor, "indexed_member_count": count,
                "source_archive_complete": False, "status": "checkpoint"}
        seg = _zip({"index.jsonl": b"\n".join(cfi._enc(r) for r in seg_rows),
                    "checkpoint.json": cfi._enc(ckpt)})
        seg_id = drive.add(f"{cfi.INDEX_PREFIX}{seq:06d}-segment.zip", seg)
        status = _zip({"status.json": cfi._enc({
            "status": "segment_readback_sha256_verified",
            "segment": {"file_id": seg_id, "sha256": hashlib.sha256(seg).hexdigest()},
            "checkpoint": ckpt})})
        drive.add(f"{cfi.INDEX_PREFIX}{seq:06d}-status.zip", status)
        previous = hashlib.sha256(status).hexdigest()
    return previous, count


class Labels:
    def __init__(self, docs):
        self.docs = docs

    def read(self, archive, member):
        return self.docs[(archive, member)]


@pytest.fixture
def world():
    """원천 ZIP 10장(마지막 하나는 라벨과 가로세로가 바뀜) · 색인 체인 · 기존 선별본 1쌍 · pool 11행."""
    drive = FakeDrive()
    images, sizes = {}, {}
    for k in range(10):
        w, h = (64 + k, 48) if k < 9 else (48, 80)
        name = f"/302_11_{k:08d}-0000-0000-0000-000000000000.jpg"
        images[name], sizes[name] = _jpeg(w, h, k), (w, h)
    src = _zip(images)
    sid = drive.add("TS_도막 손상_스크래치.zip", src, parent="src-folder", fid=SOURCE["id"])
    source = {**SOURCE, "size": len(src), "md5Checksum": hashlib.md5(src).hexdigest()}
    rows = _index_rows(src)
    tip, count = _publish_index(drive, rows, source)
    # Collector 형식 기존 part 1개(첫 이미지) + STATUS 기각 1건(둘째 이미지)
    first = rows[0]
    drive.add("raw-candidates-0123abcd.zip", _zip({
        "raw/" + cfi.basename(first["member"]): images[first["member"]],
        "manifest.jsonl": cfi._enc({**first, "sample_id": cfi.sample_id(first)}) + b"\n",
        "STATUS.json": cfi._enc({"excluded": [{"image_sha256": rows[1]["image_sha256"],
                                               "reason": "decoded_image_dimensions_mismatch"}]})},
        zipfile.ZIP_STORED))
    pool, labels = [], {}
    for k, name in enumerate(images):
        w, h = sizes[name]
        if k == 9:
            w, h = h, w  # 라벨은 회전 전 크기(EXIF 회전 의심 사례)
        key = cfi.basename(name)
        member = "/" + key.replace(".jpg", ".json")
        doc = _label(key, w, h)
        labels[(TL, member)] = doc
        pool.append({"image_key": key, "label_archive": TL, "label_member": member,
                     "label_member_sha256": hashlib.sha256(doc).hexdigest(), "width": w,
                     "height": h, "part": "선실", "part_tier": "cabin_engine",
                     "official_split": "Training", "group_id": f"g{k % 4}",
                     "max_area_ratio": 0.1, "other_class_ids": []})
    pool.append({**pool[2], "image_key": "302_99_missing.jpg"})  # 색인에 없는 pool 행
    pins = {"source": source, "index": {"source": source, "final_status_sha256": tip,
                                        "count": count}}
    return {"drive": drive, "source": source, "pool": pool, "labels": Labels(labels),
            "pins": pins, "images": images, "sid": sid}


def _plan(w):
    rows = cfi.load_index(w["drive"], FOLDER, w["pins"]["index"])
    existing = cfi.existing_selection(w["drive"], FOLDER)
    return cfi.build_plan(w["pool"], rows, existing, w["pins"], seed="synthetic-seed")


def _collector(w, plan, **kw):
    return cfi.Collector(w["drive"], plan, folder_id=FOLDER, source_pin=w["source"],
                         label_reader=w["labels"], now=lambda: "T", log=lambda _: None, **kw)


def _parts(drive, plan):
    out = []
    for name in drive.names(cfi.part_name(plan["plan_sha256"], 0)[:-9]):
        fid = next(i for i, f in drive.files.items() if f["name"] == name)
        out.append(drive.files[fid]["data"])
    return out


def test_full_path_plan_collect_verify(world):
    plan = _plan(world)
    assert plan["skipped"] == {"already_collected": 1, "not_in_index": 1, "previously_rejected": 1}
    assert len(plan["items"]) == 8
    # 묶음 라운드로빈: 첫 4개(묶음 수만큼) 는 모두 다른 묶음
    groups = [it["group_id"] for it in plan["items"]]
    assert len(set(groups[:len(set(groups))])) == len(set(groups))
    res = _collector(world, plan, part_bytes=2 * 1024**2).run()
    assert res["status"] == "plan_complete" and res["saved"] == 7
    assert res["excluded"] == {"decoded_dimensions_mismatch": 1}
    parts = _parts(world["drive"], plan)
    assert len(parts) == 1
    with zipfile.ZipFile(io.BytesIO(parts[0])) as zf:
        assert all(i.compress_type == zipfile.ZIP_STORED for i in zf.infolist())
        manifest = [json.loads(x) for x in zf.read("manifest.jsonl").splitlines()]
        status = json.loads(zf.read("STATUS.json"))
        for r in manifest:
            image = zf.read(r["raw_path"])
            assert hashlib.sha256(image).hexdigest() == r["image_sha256"]
            assert image == world["images"][r["member"]]
            assert hashlib.sha256(zf.read(r["label_path"])).hexdigest() == r["label_sha256"]
            assert r["eligible_for_training"] is False and r["sample_id"].startswith("indexed-")
    assert status["excluded_counts"] == {"decoded_dimensions_mismatch": 1}
    assert status["excluded"][0]["decoded_dimensions"] == [48, 80]
    ckpts = world["drive"].names(cfi.OWN_PREFIX + "ckpt-")
    last = json.loads(world["drive"].files[next(i for i, f in world["drive"].files.items()
                                                if f["name"] == ckpts[-1])]["data"])
    assert last["next_index"] == 8 and last["counts"]["saved"] == 7
    # 다시 돌리면 아무것도 새로 올리지 않는다
    before = len(world["drive"].files)
    assert _collector(world, plan).run()["status"] == "plan_complete"
    assert len(world["drive"].files) == before


def test_forced_stop_after_upload_resumes_from_checkpoint(world):
    plan = _plan(world)
    ref_world = {**world, "drive": FakeDrive()}
    ref_world["drive"].files = {k: dict(v) for k, v in world["drive"].files.items()}
    ref = _collector(ref_world, plan, part_bytes=8 * 1024).run()
    assert ref["parts"] >= 3
    logs = []

    class Crash(Exception):
        pass

    def crash(part):
        if part["name"].endswith("-00001.zip"):
            raise Crash
    with pytest.raises(Crash):
        _collector(world, plan, part_bytes=8 * 1024, after_upload=crash).run()
    # 둘째 part 는 올라갔지만 체크포인트가 없다 → 재시작이 STATUS 범위로 검증해 이어 붙인다
    res = cfi.Collector(world["drive"], plan, folder_id=FOLDER, source_pin=world["source"],
                        label_reader=world["labels"], now=lambda: "T", log=logs.append,
                        part_bytes=8 * 1024).run()
    assert res["status"] == "plan_complete"
    assert any('"orphan_part_adopted"' in x and "-00001.zip" in x for x in logs)
    assert (res["saved"], res["excluded"], res["parts"]) == (ref["saved"], ref["excluded"], ref["parts"])
    assert [hashlib.sha256(p).hexdigest() for p in _parts(world["drive"], plan)] == \
        [hashlib.sha256(p).hexdigest() for p in _parts(ref_world["drive"], plan)]


def test_resume_rejects_missing_or_modified_checkpoint_part(world):
    plan = _plan(world)
    _collector(world, plan).run()
    part_id = next(i for i, f in world["drive"].files.items()
                   if f["name"].startswith(cfi.PART_PREFIX + "a-"))
    original = bytes(world["drive"].files[part_id]["data"])
    del world["drive"].files[part_id]
    with pytest.raises(cfi.IntegrityError, match="missing or differs"):
        _collector(world, plan).run()
    world["drive"].add(cfi.part_name(plan["plan_sha256"], 0), original, fid=part_id)
    damaged = bytearray(original)
    damaged[len(damaged) // 2] ^= 1
    world["drive"].files[part_id]["data"] = bytes(damaged)
    with pytest.raises(cfi.IntegrityError, match="sha256 differs"):
        _collector(world, plan).run()


def test_orphan_adoption_rejects_payload_not_matching_manifest_and_plan(world):
    plan = _plan(world)

    class Crash(Exception):
        pass

    def crash(part):
        raise Crash

    with pytest.raises(Crash):
        _collector(world, plan, after_upload=crash).run()
    part_id = next(i for i, f in world["drive"].files.items()
                   if f["name"] == cfi.part_name(plan["plan_sha256"], 0))
    original = world["drive"].files[part_id]["data"]
    rewritten = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(original)) as source, \
            zipfile.ZipFile(rewritten, "w", zipfile.ZIP_STORED) as target:
        changed = False
        for member in source.infolist():
            payload = source.read(member)
            if not changed and member.filename.startswith("raw/"):
                payload = payload[:10] + bytes([payload[10] ^ 1]) + payload[11:]
                changed = True
            target.writestr(member.filename, payload)
    world["drive"].files[part_id]["data"] = rewritten.getvalue()
    with pytest.raises(cfi.IntegrityError, match="stored image or label"):
        _collector(world, plan).run()


def test_duplicate_drive_filename_is_not_silently_collapsed(world):
    plan = _plan(world)
    _collector(world, plan).run(max_items=1)
    name = next(f["name"] for f in world["drive"].files.values()
                if f["name"].startswith(cfi.OWN_PREFIX + "ckpt-"))
    world["drive"].add(name, b"duplicate")
    with pytest.raises(cfi.IntegrityError, match="duplicate Drive filename"):
        _collector(world, plan).run()


def test_quota_stop_records_reason_and_resumes(world):
    plan = _plan(world)
    calls = {"range": 0}

    def fail(op, fid):
        if op == "range" and fid == SOURCE["id"]:
            calls["range"] += 1
            if calls["range"] == 4:
                raise cfi.CollectStop("http_429:rateLimitExceeded", 429)
    world["drive"].fail = fail
    res = _collector(world, plan).run()
    assert res["status"] == "stopped" and res["stop"]["reason"] == "http_429:rateLimitExceeded"
    assert res["saved"] == 0  # 저장 전 멈춤 — 읽은 3장은 다음 실행이 다시 읽는다
    world["drive"].fail = None
    res = _collector(world, plan).run()
    assert res["status"] == "plan_complete" and res["saved"] == 7


def test_max_items_pauses_and_continues(world):
    plan = _plan(world)
    first = _collector(world, plan).run(max_items=3)
    assert first["status"] == "paused" and first["next_index"] == 3
    res = _collector(world, plan).run()
    assert res["status"] == "plan_complete" and res["saved"] == 7


def test_index_chain_tamper_refused(world):
    drive = world["drive"]
    seg = next(i for i, f in drive.files.items() if f["name"].endswith("000002-segment.zip"))
    files = cfi._zip_files(drive.files[seg]["data"])
    ck = json.loads(files["checkpoint.json"])
    ck["previous_status_sha256"] = "0" * 64
    drive.files[seg]["data"] = _zip({"index.jsonl": files["index.jsonl"],
                                     "checkpoint.json": cfi._enc(ck)})
    with pytest.raises(cfi.IntegrityError):
        cfi.load_index(drive, FOLDER, world["pins"]["index"])


def test_wrong_tip_pin_refused(world):
    pin = {**world["pins"]["index"], "final_status_sha256": "f" * 64}
    with pytest.raises(cfi.IntegrityError):
        cfi.load_index(world["drive"], FOLDER, pin)


def test_source_crc_mismatch_stops(world):
    plan = _plan(world)
    plan["items"][0] = {**plan["items"][0], "crc32": "00000000"}
    body = {k: v for k, v in plan.items() if k != "plan_sha256"}
    plan["plan_sha256"] = cfi._sha(cfi._enc(body))
    with pytest.raises(cfi.IntegrityError, match="CRC"):
        _collector(world, plan).run()
    assert not world["drive"].names(cfi.PART_PREFIX + "a-")


def test_source_changed_refused(world):
    plan = _plan(world)
    pin = {**world["source"], "md5Checksum": "0" * 32}
    with pytest.raises(cfi.IntegrityError, match="source metadata"):
        cfi.Collector(world["drive"], plan, folder_id=FOLDER, source_pin=pin,
                      label_reader=world["labels"], log=lambda _: None).run()


def test_foreign_checkpoint_in_chain_refused(world):
    plan = _plan(world)
    world["drive"].add(cfi.part_name(plan["plan_sha256"], 0) + ".x", b"")  # 이름 다름 → 영향 없음
    world["drive"].add(cfi.checkpoint_name(plan["plan_sha256"], 1), b"{}")
    with pytest.raises(cfi.IntegrityError):
        _collector(world, plan).run()


class _Resp:
    def __init__(self, status, content=b"", body=None, headers=None):
        self.status_code, self.content, self._body = status, content, body
        self.headers = headers or {}

    def json(self):
        if self._body is None:
            raise ValueError
        return self._body


class _Session:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def request(self, method, url, **kw):
        self.calls.append((method, url, kw))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class _Clock:
    def __init__(self):
        self.t, self.sleeps = 0.0, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def test_http_policy_quota_stops_without_retry():
    clock = _Clock()
    err = {"error": {"errors": [{"reason": "userRateLimitExceeded"}]}}
    s = _Session([_Resp(403, body=err)])
    d = cfi.HttpDrive(s, sleep=clock.sleep, clock=clock)
    with pytest.raises(cfi.CollectStop, match="http_403:userRateLimitExceeded"):
        d.get_range("x", 0, 3)
    assert len(s.calls) == 1


def test_http_policy_retries_transient_reads_and_paces():
    clock = _Clock()
    s = _Session([_Resp(503), OSError("reset"), _Resp(206, content=b"abcd")])
    d = cfi.HttpDrive(s, sleep=clock.sleep, clock=clock)
    assert d.get_range("x", 0, 3) == b"abcd"
    assert d.stats["retries"] == 2 and len(s.calls) == 3
    s2 = _Session([_Resp(500)] * 4)
    d2 = cfi.HttpDrive(s2, sleep=clock.sleep, clock=clock, backoff=0)
    with pytest.raises(cfi.CollectStop, match="retries_exhausted"):
        d2.get_range("x", 0, 3)
    assert len(s2.calls) == 4  # 처음 1 + 다시 3
    # 연속 요청 간격 ≥ 0.25 s
    clock3 = _Clock()
    s3 = _Session([_Resp(206, content=b"a")] * 3)
    d3 = cfi.HttpDrive(s3, sleep=clock3.sleep, clock=clock3)
    for _ in range(3):
        d3.get_range("x", 0, 0)
    assert clock3.sleeps == [0.25, 0.25]


def test_http_upload_is_not_retried():
    clock = _Clock()
    s = _Session([_Resp(503)])
    d = cfi.HttpDrive(s, sleep=clock.sleep, clock=clock)
    with pytest.raises(cfi.CollectStop):
        d.upload("f", "n.zip", b"x", "application/zip")
    assert len(s.calls) == 1


def test_pool_rebuild_refused_off_colab(tmp_path):
    with pytest.raises(PermissionError):
        cfi.build_pool_rows([tmp_path], {"images": 0, "input_digest": ""}, env={},
                            content_dir=tmp_path / "none")


def test_notebook_cells_parse_and_carry_no_ids():
    import ast
    from pathlib import Path

    nb = json.loads((Path(__file__).resolve().parents[2] / "notebooks"
                     / "collect_from_index.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code:
        ast.parse(src)
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")
    params = code[0]
    for line in ('"id": ""', 'FOLDER_ID = ""', 'CODE_COMMIT = ""', 'PLAN_SHA = ""'):
        assert line in params
