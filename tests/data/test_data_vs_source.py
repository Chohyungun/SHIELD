"""data.vs_source — 합성 tar(.zip.partN) · 라벨 ZIP 으로 조각 결합 · CRC · 라벨 1:1 · sha256 · 결합 쓰기."""

import hashlib
import io
import itertools
import json
import tarfile
import zipfile

import pytest

from data.vs_source import SourceError, main, tar_segments, verify_source

NAME = "VS_도막 손상_스크래치.zip"


def image_zip(names, *, payload=lambda n: (n * 50).encode()):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for n in names:
            zf.writestr(n, payload(n))
    return buf.getvalue()


def label_zip(path, stems):
    with zipfile.ZipFile(path, "w") as zf:
        for s in stems:
            zf.writestr(f"/{s}.json", "{}")
    return path


def source_tar(path, data, *, cuts=(3,), mode="ordinal", name=NAME, order=None):
    size = len(data)
    bounds = [0, *(size * k // (cuts[0] + 1) for k in range(1, cuts[0] + 1)), size]
    pieces = [data[a:b] for a, b in itertools.pairwise(bounds)]
    nums = list(range(len(pieces))) if mode == "ordinal" else bounds[:-1]
    idx = order or range(len(pieces))
    with tarfile.open(path, "w") as tf:
        for i in idx:
            info = tarfile.TarInfo(f"194/Validation/01/{name.replace(' ', '_')}.part{nums[i]}")
            info.size = len(pieces[i])
            tf.addfile(info, io.BytesIO(pieces[i]))
    return path


IMAGES = [f"302_12_{i:04d}.jpg" for i in range(40)]


@pytest.mark.parametrize("mode", ["ordinal", "offset"])
def test_pass_and_sha(tmp_path, mode):
    data = image_zip(IMAGES)
    tar = source_tar(tmp_path / "s.tar", data, mode=mode)
    labels = label_zip(tmp_path / "VL.zip", [n[:-4] for n in IMAGES])
    rep = verify_source(tar, labels, NAME)
    assert rep["verdict"] == "PASS" and rep["parts"] == 4 and rep["members"] == 40
    assert rep["zip_sha256"] == hashlib.sha256(data).hexdigest()
    assert rep["zip_bytes"] == len(data) and rep["zip_only"] == rep["label_only"] == 0


def test_joined_zip_input_and_join_to(tmp_path):
    data = image_zip(IMAGES)
    labels = label_zip(tmp_path / "VL.zip", [n[:-4].upper() for n in IMAGES])  # 대소문자 무시
    tar = source_tar(tmp_path / "s.tar", data)
    out = tmp_path / NAME
    rep = verify_source(tar, labels, NAME, join_to=out)
    assert out.read_bytes() == data and rep["joined"]["sha256"] == rep["zip_sha256"]
    with pytest.raises(FileExistsError):
        verify_source(tar, labels, NAME, join_to=out)
    again = verify_source(out, labels, NAME)  # 이미 결합된 ZIP 도 검증한다
    assert again["parts"] == 1 and again["zip_sha256"] == rep["zip_sha256"]


def test_fail_on_label_mismatch_and_crc(tmp_path):
    data = image_zip(IMAGES)
    labels = label_zip(tmp_path / "VL.zip", [n[:-4] for n in IMAGES[1:]] + ["302_12_extra"])
    rep = verify_source(source_tar(tmp_path / "a.tar", data), labels, NAME)
    assert rep["verdict"] == "FAIL" and rep["zip_only"] == 1 and rep["label_only"] == 1
    with pytest.raises(SourceError):
        verify_source(source_tar(tmp_path / "a2.tar", data), labels, NAME, join_to=tmp_path / "o.zip")
    assert not (tmp_path / "o.zip").exists()
    good = label_zip(tmp_path / "VL2.zip", [n[:-4] for n in IMAGES])
    bad = bytearray(data)
    at = data.index(b"302_12_0007.jpg" * 2)  # 멤버 본문 한 바이트를 바꾼다(CRC 오류)
    bad[at] ^= 0xFF
    rep = verify_source(source_tar(tmp_path / "b.tar", bytes(bad)), good, NAME)
    assert rep["verdict"] == "FAIL" and rep["crc_errors"] == 1


def test_unsafe_duplicate_and_non_image(tmp_path):
    names = ["../x/302_12_a.jpg", "d1/302_12_b.jpg", "d2/302_12_b.jpg", "302_12_c.txt"]
    labels = label_zip(tmp_path / "VL.zip", ["302_12_a", "302_12_b", "302_12_c"])
    rep = verify_source(source_tar(tmp_path / "s.tar", image_zip(names)), labels, NAME)
    assert rep["verdict"] == "FAIL"
    assert (rep["unsafe_paths"], rep["duplicate_basenames"], rep["not_image"]) == (1, 1, 1)


def test_tar_rules(tmp_path):
    data = image_zip(IMAGES)
    with pytest.raises(SourceError, match="out of order"):
        tar_segments(source_tar(tmp_path / "o.tar", data, order=[0, 2, 1, 3]), NAME)
    with pytest.raises(SourceError, match="is not"):
        tar_segments(source_tar(tmp_path / "n.tar", data, name="VS_양품_외판.zip"), NAME)
    with pytest.raises(SourceError, match="out of order"):
        tar_segments(source_tar(tmp_path / "f.tar", data, order=[1, 2, 3]), NAME)


def test_cli_report_new_file_only(tmp_path, capsys):
    data = image_zip(IMAGES)
    tar = source_tar(tmp_path / "s.tar", data)
    labels = label_zip(tmp_path / "VL.zip", [n[:-4] for n in IMAGES])
    rep_path = tmp_path / "report.json"
    argv = ["--source", str(tar), "--label-zip", str(labels), "--name", NAME, "--report", str(rep_path)]
    assert main(argv) == 0
    assert json.loads(rep_path.read_text(encoding="utf-8"))["verdict"] == "PASS"
    capsys.readouterr()
    assert main(argv) == 2  # 보고 파일이 있으면 검증 전에 거부


def test_leading_slash_normalized_pass(tmp_path):
    data = image_zip([f"/{n}" for n in IMAGES])  # AI Hub 꼴: 선행 / 하나
    labels = label_zip(tmp_path / "VL.zip", [n[:-4] for n in IMAGES])  # 라벨도 선행 /
    rep = verify_source(source_tar(tmp_path / "s.tar", data), labels, NAME)
    assert rep["verdict"] == "PASS" and rep["verdict_detail"] == "PASS(경로 정규화)"
    pn = rep["path_normalization"]
    assert rep["unsafe_paths"] == 0 and pn["normalized_members"] == 40
    assert pn["member_name_form"] == {"leading_slash": 40, "relative": 0}
    assert pn["label_name_form"] == {"leading_slash": 40, "relative": 0} and pn["same_form_as_label"]
    plain = verify_source(source_tar(tmp_path / "p.tar", image_zip(IMAGES)), labels, NAME)
    assert plain["verdict_detail"] == "PASS" and not plain["path_normalization"]["same_form_as_label"]


@pytest.mark.parametrize("bad", ["//302_12_a.jpg", "/../302_12_a.jpg", "/C:/302_12_a.jpg",
                                 "C:/302_12_a.jpg", "/a/../../302_12_a.jpg"])
def test_leading_slash_still_unsafe(tmp_path, bad):
    labels = label_zip(tmp_path / "VL.zip", ["302_12_a"])
    rep = verify_source(source_tar(tmp_path / "s.tar", image_zip([bad])), labels, NAME)
    assert rep["verdict"] == "FAIL" and rep["unsafe_paths"] == 1


def test_leading_slash_other_fail_kept(tmp_path):
    names = [f"/{n}" for n in IMAGES]
    labels = label_zip(tmp_path / "VL.zip", [n[:-4] for n in IMAGES[1:]])
    rep = verify_source(source_tar(tmp_path / "s.tar", image_zip(names)), labels, NAME)
    assert rep["verdict"] == rep["verdict_detail"] == "FAIL" and rep["zip_only"] == 1
