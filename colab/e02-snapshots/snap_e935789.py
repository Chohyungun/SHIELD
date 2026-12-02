import base64, hashlib, io, json, tarfile, zlib

BASE = {"commit": "184a770262bed210538f5cc212dbd97f78aabd46",
        "sha256": "1771cdf8c3dd423949b15fa48326f786b6d409623157bad8f00a1392c0b8c01b"}
NEW = {"commit": "e935789f62fbf837848fb5133e31be2bb6fa8185",
       "sha256": "13c7f2c979aa3918fdc45c4648e3b3efe037a11695036c0622015bf8c5d55592"}
from pathlib import Path as _DeltaPath
from os import environ as _delta_environ
DELTA = _DeltaPath(_delta_environ["COLAB_SNAPSHOT_DELTA_B85"]).read_text().strip()
assert hashlib.sha256(DELTA.encode()).hexdigest() == "a8211ff1900d9320cb4938bfb7a9811b2b1986129e366b22ae47de2ed514aa6c", "delta sha"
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
