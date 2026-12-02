"""Android에 넣는 실제 전달 DB DDL과 데모 전용 저장/네트워크 경계를 오프라인에서 검사한다."""

import re
import sqlite3
from pathlib import Path

import pytest

ROOT = Path("mobile/app/src/demo")
CODE = ROOT / "java/org/nova508/ondevice/demo"
SCHEMA = ROOT / "assets/demo_delivery_schema.sql"


@pytest.fixture
def db():
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys=ON")
    # Android execSQL과 같은 statement 경계. trigger 내부 세미콜론을 자르지 않는다.
    for statement in SCHEMA.read_text().split("-- statement"):
        if statement.strip():
            conn.execute(statement.strip())
    yield conn
    conn.close()


def begin(db, event="one", attempt=1):
    db.execute("INSERT INTO deliveries(event_id,local_body_sha256,attempts,state) VALUES(?,?,?,'SENDING')",
               (event, "a" * 64, attempt))


def receipt(db, event="one", attempt=1):
    db.execute("INSERT INTO server_receipts VALUES(?,?,?,?,?,?)", (event, attempt, "created", 7, "b" * 64,
                                                               "2026-11-25T01:00:00.000000Z"))


def test_schema_enforces_single_inflight_and_receipt_before_ack(db):
    begin(db)
    with pytest.raises(sqlite3.IntegrityError):
        begin(db, "two")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE deliveries SET state='ACKED' WHERE event_id='one'")
    receipt(db)
    db.execute("UPDATE deliveries SET state='ACKED' WHERE event_id='one'")
    begin(db, "two")
    assert db.execute("SELECT COUNT(*) FROM server_receipts").fetchone()[0] == 1
    assert "token" not in SCHEMA.read_text().lower()


def test_receipt_and_ack_roll_back_together(db):
    begin(db)
    db.commit()
    with pytest.raises(RuntimeError), db:
        receipt(db)
        db.execute("UPDATE deliveries SET state='ACKED' WHERE event_id='one'")
        raise RuntimeError("simulated process/storage failure before commit")
    assert db.execute("SELECT state,attempts FROM deliveries").fetchone() == ("SENDING", 1)
    assert db.execute("SELECT COUNT(*) FROM server_receipts").fetchone()[0] == 0


def test_receipt_must_match_sending_attempt_and_cannot_be_overwritten(db):
    begin(db)
    with pytest.raises(sqlite3.IntegrityError):
        receipt(db, attempt=2)
    with pytest.raises(sqlite3.IntegrityError):
        receipt(db, event="missing")
    receipt(db)
    with pytest.raises(sqlite3.IntegrityError):
        receipt(db)


def test_recovery_preserves_attempt_and_never_acknowledges(db):
    begin(db, attempt=4)
    db.execute("UPDATE deliveries SET state='UNCERTAIN',reason='INTERRUPTED' WHERE state='SENDING'")
    assert db.execute("SELECT state,attempts,reason FROM deliveries").fetchone() == ("UNCERTAIN", 4, "INTERRUPTED")
    with pytest.raises(sqlite3.IntegrityError):
        receipt(db, attempt=4)


@pytest.mark.parametrize("initial", ["ACKED", "UNCERTAIN"])
def test_version_one_can_quarantine_without_changing_pin_or_receipt(db, initial):
    begin(db)
    if initial == "ACKED":
        receipt(db)
    db.execute("UPDATE deliveries SET state=? WHERE event_id='one'", (initial,))
    db.commit()
    previous_receipts = db.execute("SELECT * FROM server_receipts").fetchall()
    with db:
        db.execute("UPDATE deliveries SET state='QUARANTINED',reason='BODY_CHANGED' WHERE event_id='one'")
    db.execute("UPDATE deliveries SET state='UNCERTAIN',reason='INTERRUPTED' WHERE state='SENDING'")
    assert db.execute("SELECT state,reason,attempts,local_body_sha256 FROM deliveries").fetchone() == (
        "QUARANTINED", "BODY_CHANGED", 1, "a" * 64)
    assert db.execute("SELECT * FROM server_receipts").fetchall() == previous_receipts


def test_demo_storage_is_separate_and_token_ui_is_ephemeral():
    database = (CODE / "delivery/DeliveryDb.kt").read_text()
    screen = (CODE / "DemoActivity.kt").read_text()
    transport = (CODE / "delivery/LoopbackHttp.kt").read_text()
    assert 'const val NAME = "demo_delivery.db"' in database
    assert "demo_delivery_schema.sql" in database
    assert "setForeignKeyConstraintsEnabled(true)" in database
    assert "TYPE_TEXT_VARIATION_PASSWORD" in screen
    assert "isSaveEnabled = false" in screen and "setSaveFromParentEnabled(false)" in screen
    assert "IMPORTANT_FOR_AUTOFILL_NO_EXCLUDE_DESCENDANTS" in screen
    assert "IME_FLAG_NO_PERSONALIZED_LEARNING" in screen
    assert "tokenInput.text.clear()" in screen
    assert "Proxy.NO_PROXY" in transport and "instanceFollowRedirects = false" in transport
    for p in CODE.rglob("*.kt"):
        text = p.read_text()
        if p.name == "DemoActivity.kt":
            assert set(re.findall(r'getSharedPreferences\("([^"]+)"', text)) == {"demo-display", "demo-live"}
        else:
            assert "SharedPreferences" not in text
        if p.name == "PhoneExplanation.kt":
            assert set(re.findall(r'\bLog\.\w+\("([^"]+)"', text)) == {"NovaReport6"}
            assert "token" not in "\n".join(line for line in text.splitlines() if re.search(r'\bLog\.', line)).lower()
        else:
            assert "android.util.Log" not in text and not re.search(r'\bLog\.\w+\(', text)
        assert "WorkManager" not in text and "AlarmManager" not in text
    assert not any((Path("mobile/app/src") / v / "assets/demo_delivery_schema.sql").exists()
                   for v in ("main", "debug", "release"))
