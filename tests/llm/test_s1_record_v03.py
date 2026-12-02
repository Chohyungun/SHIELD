"""Check record editions, validation rules and error order with synthetic data."""

import ast
import copy
import json
from pathlib import Path

import pytest

from llm import s1_phone_contract_v02 as old
from llm import s1_phone_contract_v04 as new
from llm.knowledge_adapter import StrictFailure

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "tests/llm/fixtures/s1_phone_p2_v03"


def sample():
    if not (PRIOR / "manifest.json").is_file():
        pytest.skip("requires separately supplied phone contract fixtures")
    cases = json.loads((PRIOR / "manifest.json").read_bytes())["cases"]
    case = next(c for c in cases if c["case_id"] == "R_ok_base")
    ctl = json.loads((PRIOR / case["inputs"]["controls"]).read_bytes())
    return (json.loads((PRIOR / case["inputs"]["record"]).read_bytes()),
            {k: (PRIOR / v).read_bytes() for k, v in ctl["artifact_files"].items()})


def test_schema_changes_only_three_constants():
    a = json.loads((ROOT / "llm/contracts/s1_v02/analysis_local_record.v0.2.schema.json").read_bytes())
    b = json.loads(new.RECORD_SCHEMA.read_bytes())
    a["$id"] = a["$id"].replace("v0.2", "v0.3")
    a["properties"]["schema_version"]["const"] = new.RECORD_VERSION
    a["properties"]["validator_contract_ref"]["const"] = "nova508.llm.statement-core.r2"
    assert a == b


def test_checker_body_changes_only_schema_read():
    def body(module):
        source = Path(module.__file__).read_text()
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                    and n.name == "validate_local_record")
        source = ast.get_source_segment(source, node)
        source = source.replace('v01._schema(record, json.loads(RECORD_SCHEMA.read_bytes()), stage)',
                                'validate_schema(record, "analysis_local_record", stage=stage)')
        node = ast.parse(source).body[0]
        node.body.pop(0)  # description only
        return ast.dump(node)
    assert body(old) == body(new)


@pytest.mark.parametrize("edition,ref,reader,accepted", [
    ("v0.2", "L:b23d8dc", old, True),
    ("v0.3", "nova508.llm.statement-core.r2", new, True),
    ("v0.2", "L:b23d8dc", new, False),
    ("v0.3", "nova508.llm.statement-core.r2", old, False),
    ("v0.3", "L:b23d8dc", new, False),
])
def test_edition_crossing(edition, ref, reader, accepted):
    record, artifacts = sample()
    record = copy.deepcopy(record)
    record.update(schema_version="nova508.llm.analysis-local-record." + edition,
                  validator_contract_ref=ref)
    raw = old.canonical_bytes(record)
    if accepted:
        assert reader.validate_local_record(raw, artifacts=artifacts)
    else:
        with pytest.raises(StrictFailure) as exc:
            reader.validate_local_record(raw, artifacts=artifacts)
        assert (exc.value.code, exc.value.stage) == ("TYPE_MISMATCH", "local_record")
