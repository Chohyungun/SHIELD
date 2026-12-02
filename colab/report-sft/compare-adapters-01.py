# 정식 v1 폴더의 파일명·크기, SHA256SUMS 유무와 DriveFS의 업로드 대기 로그를 읽는다.
# 파일 완전성은 별도로 고정 목록과 SHA-256을 대조해 확인한다.
import glob, os
from pathlib import Path
D = Path("<DRIVE_WORK>/llm/l1/formal-report6-v1-20261130a")
for sub in ("gguf", "merged", "baseline"):
    p = D / sub
    rows = [(n, (p / n).stat().st_size) for n in sorted(os.listdir(p))] if p.is_dir() else None
    print("FORMAL_DIR", sub, rows, flush=True)
print("FORMAL_SUMS", (D / "SHA256SUMS").is_file(), flush=True)
for log in sorted(glob.glob("/root/.config/Google/DriveFS/Logs/drive_fs*.txt"))[-1:]:
    lines = Path(log).read_text(errors="replace").splitlines()
    print("DRIVEFS_LOG", log, len(lines), flush=True)
    hits = [x for x in lines[-5000:] if any(k in x.lower() for k in ("upload", "pending", "queue"))]
    for x in hits[-12:]:
        print("DRIVEFS", x[:260], flush=True)
print("CHECK_66A_DONE", flush=True)
