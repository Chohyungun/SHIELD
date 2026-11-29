"""v0.2 JSON Schema만 새 파일에 내보낸다. 기존 export와 계약 사본은 변경하지 않는다."""
from __future__ import annotations

import json
from pathlib import Path

from server.schemas.event_v02 import SCHEMA_VERSION, InspectionEventV02

SCHEMA_PATH = Path(__file__).with_name('inspection_event.v0.2.schema.json')


def schema_json_text() -> str:
    schema = InspectionEventV02.model_json_schema()
    schema['$id'] = SCHEMA_VERSION
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + '\n'


if __name__ == '__main__':
    SCHEMA_PATH.write_text(schema_json_text(), encoding='utf-8')
