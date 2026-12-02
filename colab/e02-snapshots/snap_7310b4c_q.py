import base64, hashlib, io, json, tarfile, zlib

BASE = {"commit": "8562f931c515e65dc70cee00ea7b7d564952e4c2",
        "sha256": "1ac5c51a198fbe7c6b691eb08d32e8ee5d065584d5e7fae391b234645ffd6086"}
NEW = {"commit": "7310b4c4973fd5f85ea2a866718193edd7a04887",
       "sha256": "84c7ca457df62539971d178e3b465fabb57e81748e5ed7381b1ff97d9789474f"}
from pathlib import Path as _DeltaPath
from os import environ as _delta_environ
DELTA = _DeltaPath(_delta_environ["COLAB_SNAPSHOT_DELTA_B85"]).read_text().strip()
assert hashlib.sha256(DELTA.encode()).hexdigest() == "a395676427566ecb7a322bc195b6b80a792d62759dadd4d2a0f0205c214f9e6e", "delta sha"


def _snap():
    delta = json.loads(zlib.decompress(base64.b85decode(DELTA)))
    src = (work / "code" / (BASE["commit"] + ".tar")).read_bytes()
    assert hashlib.sha256(src).hexdigest() == BASE["sha256"], "base snapshot sha"
    with tarfile.open(fileobj=io.BytesIO(src)) as tf:
        members = [(m.name, tf.extractfile(m).read(), m.mode) for m in tf.getmembers()]
    manifest = json.loads(members[0][1])
    assert members[0][0] == "SNAPSHOT.json" and manifest["commit"] == BASE["commit"]
    files = {n: (d, m) for n, d, m in members[1:] if n not in delta["removed"]}
    for name, (blob, mode) in delta["changed"].items():
        files[name] = (zlib.decompress(base64.b85decode(blob)), mode)
    files = sorted((n, d, m) for n, (d, m) in files.items())
    manifest["commit"] = NEW["commit"]
    manifest["files"] = {n: hashlib.sha256(d).hexdigest() for n, d, _ in files}
    head = (json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for name, data, mode in [("SNAPSHOT.json", head, 0o644), *files]:
            ti = tarfile.TarInfo(name)
            ti.size, ti.mode, ti.mtime = len(data), mode, 0
            ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, "", ""
            tf.addfile(ti, io.BytesIO(data))
    out = buf.getvalue()
    got = hashlib.sha256(out).hexdigest()
    assert got == NEW["sha256"], ("rebuilt snapshot differs", got)
    dst = work / "code" / (NEW["commit"] + ".tar")
    if dst.exists():
        assert hashlib.sha256(dst.read_bytes()).hexdigest() == NEW["sha256"], "existing file differs"
    else:
        with open(dst, "xb") as f:
            f.write(out)
    print("SNAP_DONE", NEW["commit"][:7], len(out), got[:12], len(delta["changed"]), "changed")


try:
    _snap()
except Exception as exc:  # 뒤에 대기한 칸을 끊지 않는다
    print("SNAP_ERR", NEW["commit"][:7], type(exc).__name__, str(exc).replace("/content/drive/MyDrive", "<drive>")[-300:])
