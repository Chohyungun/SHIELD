"""합성 검사 이벤트를 루프백 서버에 보내 전송 조건별 요청 본문 바이트를 집계한다.

    NOVA508_INGEST_TOKEN=... python -m server.tools.replay --n 20 --repeats 3 \
        --base-url http://127.0.0.1:8000 --out .scratch/replay_smoke.json

세 전송 조건(full, roi, metadata)은 같은 시드와 합성 촬영 참조값(source_ref)을
쓴다. event_id는 세션마다 다시 만들고, 이미지 blob이 있는 경우 매번 전송한다.

저장소를 비운 상태에서 본문 바이트를 비교하려면 세션마다 새 state_dir로 서버를
띄운다. 이 명령은 실행 중인 서버에 연결하므로 여러 세션을 같은 서버에서 돌리면
이미 있는 blob의 요청 본문도 합계에 들어간다. 결과의 label은 "합성 재생 smoke"다.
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
LABEL = "합성 재생 smoke"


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
    ap = argparse.ArgumentParser(description="합성 검사 이벤트를 서버에 보내 전송 조건별 집계를 확인한다.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000",
                    help="미리 시작한 루프백 서버 주소. 서버와 같은 NOVA508_INGEST_TOKEN이 필요하다.")
    ap.add_argument("--n", type=int, default=20, help="세션당 합성 이벤트 수")
    ap.add_argument("--seed", type=int, default=0, help="합성 촬영을 생성하는 시드")
    ap.add_argument("--repeats", type=int, default=1, help="세 전송 조건을 반복하는 횟수")
    ap.add_argument("--out", type=Path, default=None, help="JSON을 쓸 파일. 생략하면 표준 출력에 쓴다.")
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
