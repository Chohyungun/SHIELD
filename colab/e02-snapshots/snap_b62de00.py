import hashlib, io, json, tarfile

BASE = {"commit": "184a770262bed210538f5cc212dbd97f78aabd46",
        "sha256": "1771cdf8c3dd423949b15fa48326f786b6d409623157bad8f00a1392c0b8c01b"}
NEW = {"commit": "b62de00c148f7fbb17e46587382a51200e08aa34",
       "sha256": "f2dcd2aedf70201c9e8165078ed98b85b7617c642f3b9a21462fe1968fa25eaf"}
TARGET = "training/e02v2_demo.py"
EDITS = [('            dataset.mosaic_until = max_epochs - 10\n',
  '            dataset.mosaic_until = max_epochs - cfg.e02_augment.mosaic_off_epochs\n'),
 ('def run_demo(\n',
  'def demo_mosaic(mosaic, mosaic_off_epochs):\n'
  '    if type(mosaic) not in (int, float) or not 0 <= mosaic <= 1:\n'
  '        raise ValueError("Mosaic probability must be between 0 and 1")\n'
  '    if type(mosaic_off_epochs) is not int or not 0 <= mosaic_off_epochs <= PLAN:\n'
  '        raise ValueError("Mosaic-off epochs must be an integer within the planned epochs")\n'
  '\n'
  '\n'
  'def run_demo(\n'),
 ('    precision="fp32",\n):\n    limit = demo_limits(time_limit_hours, num_workers)\n',
  '    precision="fp32",\n'
  '    mosaic=1.0,\n'
  '    mosaic_off_epochs=10,\n'
  '):\n'
  '    limit = demo_limits(time_limit_hours, num_workers)\n'
  '    demo_mosaic(mosaic, mosaic_off_epochs)\n'),
 ('            "data.max_normal_fraction=1.0",\n        ],\n    )\n    profile = ',
  '            "data.max_normal_fraction=1.0",\n'
  '            f"e02_augment.mosaic={float(mosaic)}",\n'
  '            f"e02_augment.mosaic_off_epochs={mosaic_off_epochs}",\n'
  '        ],\n'
  '    )\n'
  '    profile = '),
 ('            "precision": precision,\n            "subset_complete": COMPLETE,\n',
  '            "precision": precision,\n'
  '            "mosaic": float(mosaic),\n'
  '            "mosaic_off_epochs": mosaic_off_epochs,\n'
  '            "subset_complete": COMPLETE,\n'),
 ('    p.add_argument("--precision", choices=PRECISIONS, default="fp32")\n    add_demo_arguments(p)\n',
  '    p.add_argument("--precision", choices=PRECISIONS, default="fp32")\n'
  '    p.add_argument("--mosaic", type=float, default=1.0)\n'
  '    p.add_argument("--mosaic-off-epochs", type=int, default=10)\n'
  '    add_demo_arguments(p)\n'),
 ('            demo_model(a.arch, a.imgsz, a.precision)\n',
  '            demo_model(a.arch, a.imgsz, a.precision)\n'
  '            demo_mosaic(a.mosaic, a.mosaic_off_epochs)\n'),
 ('                    precision=a.precision,\n                ).sha256\n',
  '                    precision=a.precision,\n'
  '                    mosaic=a.mosaic,\n'
  '                    mosaic_off_epochs=a.mosaic_off_epochs,\n'
  '                ).sha256\n')]

src = (work / "code" / (BASE["commit"] + ".tar")).read_bytes()
assert hashlib.sha256(src).hexdigest() == BASE["sha256"], "base snapshot sha"
with tarfile.open(fileobj=io.BytesIO(src)) as tf:
    members = [(m.name, tf.extractfile(m).read(), m.mode) for m in tf.getmembers()]
manifest = json.loads(members[0][1])
assert members[0][0] == "SNAPSHOT.json" and manifest["commit"] == BASE["commit"]
files = []
for name, data, mode in members[1:]:
    if name == TARGET:
        text = data.decode("utf-8")
        for old, new in EDITS:
            assert text.count(old) == 1, old[:50]
            text = text.replace(old, new)
        data = text.encode("utf-8")
    files.append((name, data, mode))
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
print("SNAP_DONE", NEW["commit"][:7], len(out), got[:12])
