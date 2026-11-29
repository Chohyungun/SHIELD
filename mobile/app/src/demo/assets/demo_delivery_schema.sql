CREATE TABLE deliveries (
    event_id TEXT PRIMARY KEY NOT NULL,
    local_body_sha256 TEXT NOT NULL CHECK(length(local_body_sha256)=64),
    attempts INTEGER NOT NULL CHECK(attempts BETWEEN 1 AND 2147483647),
    state TEXT NOT NULL CHECK(state IN ('SENDING','UNCERTAIN','SETTINGS_REQUIRED','QUARANTINED','ACKED')),
    http_status INTEGER,
    reason TEXT
);
-- statement
CREATE UNIQUE INDEX one_sending ON deliveries(state) WHERE state='SENDING';
-- statement
CREATE TABLE server_receipts (
    event_id TEXT PRIMARY KEY NOT NULL REFERENCES deliveries(event_id),
    attempt INTEGER NOT NULL CHECK(attempt>0),
    status TEXT NOT NULL CHECK(status IN ('created','duplicate')),
    server_seq INTEGER NOT NULL CHECK(server_seq>0),
    body_sha256 TEXT NOT NULL CHECK(length(body_sha256)=64),
    received_at TEXT NOT NULL
);
-- statement
CREATE TRIGGER receipt_requires_sending BEFORE INSERT ON server_receipts
WHEN NOT EXISTS (SELECT 1 FROM deliveries WHERE event_id=NEW.event_id AND attempts=NEW.attempt AND state='SENDING')
BEGIN
    SELECT RAISE(ABORT, 'receipt must match sending attempt');
END;
-- statement
CREATE TRIGGER ack_requires_receipt BEFORE UPDATE OF state ON deliveries
WHEN NEW.state='ACKED' AND NOT EXISTS (SELECT 1 FROM server_receipts WHERE event_id=NEW.event_id AND attempt=NEW.attempts)
BEGIN
    SELECT RAISE(ABORT, 'ack requires receipt');
END;
