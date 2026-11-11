"""JSON Schema 내보내기 — 모바일 등 소비자 검토용 계약 사본.

    python -m server.schemas.export      # 파일을 다시 쓴다
시험(test_srv_schema) 이 저장소 파일과 모델의 일치를 확인한다.
"""

from __future__ import annotations

import json
from pathlib import Path

from server.schemas.event_v0 import InspectionEvent

SCHEMA_PATH = Path(__file__).resolve().parent / "inspection_event.v0.schema.json"


def schema_json_text() -> str:
    schema = InspectionEvent.model_json_schema()
    schema["$id"] = "nova508.inspection_event.v0"
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> None:
    SCHEMA_PATH.write_text(schema_json_text(), encoding="utf-8")
    print(SCHEMA_PATH)


if __name__ == "__main__":
    main()
