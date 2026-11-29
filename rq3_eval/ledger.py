"""Exclusive event files with externally pinned checkpoints, no in-place updates."""

from pathlib import Path

from .core import (
    digest,
    integer,
    keys,
    parse,
    put,
    read_ref,
    reference,
    require,
    safe_path,
    seal,
    syn,
    utc,
    verify_seal,
)


def inspect(root, directory, checkpoint=None):
    directory = safe_path(root, directory)
    entries = sorted(directory.glob("*.json")) if directory.exists() else []
    require(
        not directory.exists() or set(directory.iterdir()) == set(entries),
        "partial/foreign ledger file",
    )
    records, ids, prev = [], [], None
    for i, path in enumerate(entries, 1):
        require(path.name == f"{i:08d}.json", "ledger deletion/reorder", "RQ3_PIN_MISMATCH")
        require(not path.is_symlink(), "symlink event")
        raw = path.read_bytes()
        item = parse(raw)
        keys(item, "schema_version sequence event_id event_at prev_event_sha256 record")
        require(item["schema_version"] == "nova508.rq3.event/v0.1", "event version")
        integer(item["sequence"], 1)
        require(
            item["sequence"] == i and item["prev_event_sha256"] == prev,
            "event chain",
            "RQ3_PIN_MISMATCH",
        )
        syn(item["event_id"])
        utc(item["event_at"])
        require(item["event_id"] not in ids, "event reused")
        ids.append(item["event_id"])
        records.append(item["record"])
        prev = digest(raw)
    if checkpoint is not None:
        sealed = verify_seal(root, checkpoint["relative_path"], checkpoint["sha256"])
        require(
            sealed["kind"] == "ledger"
            and sealed["metadata"]
            == {
                "directory": str(directory.relative_to(Path(root))),
                "count": len(records),
                "last_sha256": prev,
                "event_ids": ids,
            },
            "ledger checkpoint",
            "RQ3_PIN_MISMATCH",
        )
        require(
            [r["sha256"] for r in sealed["refs"]] == [digest(p.read_bytes()) for p in entries],
            "checkpoint event list",
            "RQ3_PIN_MISMATCH",
        )
    else:
        require(not entries, "existing ledger requires trusted checkpoint")
    return records


def append(
    root, directory, record, event_id, event_at, checkpoint=None, parents=(), chronological=True
):
    records = inspect(root, directory, checkpoint)
    syn(event_id)
    utc(event_at)
    count = len(records)
    prev = reference(root, f"{directory}/{count:08d}.json")["sha256"] if count else None
    if count:
        prior = parse(read_ref(root, reference(root, f"{directory}/{count:08d}.json")))
        require(
            not chronological or utc(event_at) >= utc(prior["event_at"]), "event clock reversed"
        )
        old_ids = verify_seal(root, checkpoint["relative_path"], checkpoint["sha256"])["metadata"][
            "event_ids"
        ]
        require(event_id not in old_ids, "event reused")
    else:
        old_ids = []
    put(
        root,
        f"{directory}/{count + 1:08d}.json",
        {
            "schema_version": "nova508.rq3.event/v0.1",
            "sequence": count + 1,
            "event_id": event_id,
            "event_at": event_at,
            "prev_event_sha256": prev,
            "record": record,
        },
    )
    refs = [reference(root, f"{directory}/{i:08d}.json") for i in range(1, count + 2)]
    # A crash after the exclusive write leaves an unsealed tail; no silent truncation or acceptance.
    return seal(
        root,
        f"{directory}-checkpoints/{count + 1:08d}.json",
        "ledger",
        refs,
        parents,
        metadata={
            "directory": directory,
            "count": count + 1,
            "last_sha256": refs[-1]["sha256"],
            "event_ids": old_ids + [event_id],
        },
    )
