import tarfile

import pytest
from train_fixtures import make_synthetic_subset, reseal

from training.importer import SubsetIntegrityError, import_subset
from training.paths import RealDataAccessDenied


def test_valid_subset_imports(tmp_path, synthetic_subset):
    imp = import_subset(synthetic_subset["root"], tmp_path / "dst")
    assert imp.kind == "synthetic"
    assert imp.n_images == synthetic_subset["n_images"]
    assert (tmp_path / "dst" / "subset_images.csv").is_file()
    assert (tmp_path / "dst" / "labels" / "example.json").is_file()
    assert len(list((tmp_path / "dst" / "images").iterdir())) == synthetic_subset["n_images"]


def test_reimport_into_same_dst_is_reused(tmp_path, synthetic_subset):
    import_subset(synthetic_subset["root"], tmp_path / "dst")
    again = import_subset(synthetic_subset["root"], tmp_path / "dst")
    assert again.reused


def test_nonempty_foreign_dst_is_refused(tmp_path, synthetic_subset):
    (tmp_path / "dst").mkdir()
    (tmp_path / "dst" / "other.txt").write_text("x")
    with pytest.raises(SubsetIntegrityError):
        import_subset(synthetic_subset["root"], tmp_path / "dst")


def test_missing_complete_is_refused(tmp_path, synthetic_subset):
    (synthetic_subset["root"] / "COMPLETE").unlink()
    with pytest.raises((SubsetIntegrityError, RealDataAccessDenied)):
        import_subset(synthetic_subset["root"], tmp_path / "dst")


def test_complete_mismatch_is_refused(tmp_path, synthetic_subset):
    (synthetic_subset["root"] / "COMPLETE").write_text("f" * 64 + "\n")
    with pytest.raises(SubsetIntegrityError):
        import_subset(synthetic_subset["root"], tmp_path / "dst")


def test_file_changed_after_sums_is_refused(tmp_path, synthetic_subset):
    with open(synthetic_subset["root"] / "annotations.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(SubsetIntegrityError):
        import_subset(synthetic_subset["root"], tmp_path / "dst")


def test_corrupted_shard_is_refused(tmp_path, synthetic_subset):
    shard = synthetic_subset["root"] / "shard_001.tar"
    data = bytearray(shard.read_bytes())
    data[1000] ^= 0xFF
    shard.write_bytes(bytes(data))
    with pytest.raises(SubsetIntegrityError):
        import_subset(synthetic_subset["root"], tmp_path / "dst")
    assert not (tmp_path / "dst" / "images").exists() or not any(
        (tmp_path / "dst" / "images").iterdir()
    )


def test_unlisted_shard_is_refused(tmp_path, synthetic_subset):
    root = synthetic_subset["root"]
    reseal(root)
    sums = (root / "SHA256SUMS").read_text().splitlines()
    kept = "\n".join(x for x in sums if not x.endswith("shard_001.tar")) + "\n"
    (root / "SHA256SUMS").write_text(kept)
    import hashlib

    (root / "COMPLETE").write_text(hashlib.sha256(kept.encode()).hexdigest() + "\n")
    with pytest.raises(SubsetIntegrityError):
        import_subset(root, tmp_path / "dst")


def test_image_hash_mismatch_is_refused(tmp_path):
    sub = make_synthetic_subset(tmp_path / "s", wrong_image_sha=True)
    with pytest.raises(SubsetIntegrityError):
        import_subset(sub["root"], tmp_path / "dst")


def _ti(name, kind=tarfile.REGTYPE, size=1, link=""):
    ti = tarfile.TarInfo(name)
    ti.type, ti.size, ti.linkname = kind, size, link
    return ti


@pytest.mark.parametrize(
    "member",
    [
        (_ti("images/../../evil.jpg"), b"x"),
        (_ti("/abs/evil.jpg"), b"x"),
        (_ti("images/link.jpg", tarfile.SYMTYPE, 0, "/etc/passwd"), None),
        (_ti("images/hard.jpg", tarfile.LNKTYPE, 0, "images/x.jpg"), None),
        (_ti("other/evil.jpg"), b"x"),
        (_ti("images/dev", tarfile.CHRTYPE, 0), None),
    ],
    ids=["dotdot", "absolute", "symlink", "hardlink", "outside-prefix", "device"],
)
def test_malicious_tar_entries_are_refused(tmp_path, member):
    sub = make_synthetic_subset(tmp_path / "s", extra_tar_members=[member])
    with pytest.raises(SubsetIntegrityError):
        import_subset(sub["root"], tmp_path / "dst")
    assert not (tmp_path / "evil.jpg").exists()


def test_real_subset_without_approval_is_refused(tmp_path):
    sub = make_synthetic_subset(tmp_path / "s", marker=False)
    with pytest.raises(RealDataAccessDenied):
        import_subset(sub["root"], tmp_path / "dst")


def test_importer_cli(synthetic_subset, tmp_path, capsys):
    import json

    from training.importer import main

    main(["--src", str(synthetic_subset["root"]), "--dst", str(tmp_path / "imp")])
    out = json.loads(capsys.readouterr().out)
    assert (
        out["kind"] == "synthetic" and out["root"] == str(tmp_path / "imp") and out["n_images"] > 0
    )
