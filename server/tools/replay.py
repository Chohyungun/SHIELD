"""합성 재생 smoke — 합성 이벤트를 측정 세션으로 서버에 재생하고 세션 내보내기 합계를 모은다.

    NOVA508_INGEST_TOKEN=... python -m server.tools.replay --n 20 --repeats 3 \
        --base-url http://127.0.0.1:8000 --out .scratch/replay_smoke.json

- 결과 이름은 "합성 재생 smoke" 다. E06 결과가 아니다(폰 · 실제 네트워크 · 실데이터 아님).
- 루프백(127.0.0.1 · ::1 · localhost) 밖 주소는 거부한다(외부 호출 0).
- 세 조건(full · roi · metadata) 은 같은 seed 의 같은 촬영(source_ref) 을 쓰고, event_id 는 세션마다
  새로 만든다. 측정 세션에서는 HEAD 생략을 하지 않고 blob 을 매번 올린다(§7 · §8).
- 반복 공정성(§7): E06 은 세션마다 새 state_dir 로 서버를 띄운다. 한 서버에 여러 세션을 재생하면
  blob 은 "exists" 로 받아도 본문 바이트는 원장에 남는다.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from server.tools.synth_events import make_event

POLICIES = ("full", "roi", "metadata")
LABEL = "합성 재생 smoke — E06 결과 아님"


def check_loopback(base_url: str) -> None:
    host = urlsplit(base_url).hostname or ""
    if host == "localhost":
        return
    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except ValueError:
        pass
    raise ValueError(f"루프백 주소만 허용한다: {base_url!r}")


def session_id_for(policy: str, seed: int, repeat: int) -> str:
    return f"smoke-{policy}-s{seed}-r{repeat}"


def replay_session(client: httpx.Client, *, token: str, policy: str, n: int, seed: int,
                   repeat: int) -> dict:
    sid = session_id_for(policy, seed, repeat)
    auth = {"Authorization": f"Bearer {token}"}
    source_refs = []
    for i in range(n):
        se = make_event(seed, i, policy=policy,
                        measurement={"session_id": sid, "condition": policy, "repeat": repeat})
        ev = se.event
        ev["event_id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"nova508-replay:{sid}:{i}"))
        source_refs.append(ev["capture"]["source_ref"])
        for sha, (data, ctype) in se.blobs.items():
            r = client.put(f"/api/v1/blobs/{sha}", content=data, headers={
                **auth, "Content-Type": ctype, "X-Nova508-Data-Origin": "synthetic",
                "X-Nova508-Session": sid})
            r.raise_for_status()
        r = client.post("/api/v1/events", content=json.dumps(ev, ensure_ascii=False).encode(),
                        headers={**auth, "Content-Type": "application/json"})
        r.raise_for_status()
    export = client.get(f"/api/v1/measure/sessions/{sid}")
    export.raise_for_status()
    ex = export.json()
    return {"label": LABEL, "session_id": sid, "policy": policy, "repeat": repeat, "seed": seed,
            "n": n, "source_refs": source_refs, "totals": ex["totals"],
            "content_sha256": ex["content_sha256"]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=LABEL)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    check_loopback(args.base_url)
    token = os.environ.get("NOVA508_INGEST_TOKEN")
    if not token:
        raise SystemExit("NOVA508_INGEST_TOKEN 이 필요하다")
    results = []
    with httpx.Client(base_url=args.base_url, timeout=30.0) as client:
        for repeat in range(1, args.repeats + 1):
            for policy in POLICIES:
                results.append(replay_session(client, token=token, policy=policy, n=args.n,
                                              seed=args.seed, repeat=repeat))
    text = json.dumps({"label": LABEL, "sessions": results}, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(args.out, hashlib.sha256(text.encode()).hexdigest())
    else:
        print(text)


if __name__ == "__main__":
    main()
