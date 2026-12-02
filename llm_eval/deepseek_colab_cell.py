"""Plan a text review from a CPU Colab runtime with the repository and jsonschema.

For knowledge review, supply CSV, TSV or JSONL rows with a chunk ID, document ID,
PDF page and excerpt. For SFT review, use approved training or validation rows
and the pinned Report6 explanation schema. See `knowledge` and `example_pair`
in `tests/llm_eval/test_eval_deepseek_review.py` for synthetic inputs.

Run with SEND disabled to inspect the plan locally before authorizing requests.
"""

from getpass import getpass

from llm_eval.deepseek_review import main

INPUT = ""  # Approved input file
OUTPUT = ""  # Private folder for the plan, review records and resume cache
K_REVIEW = ""  # Optional prior decisions with chunk_id and review_decision
SOURCES = ""  # Optional document manifest for links in the local review queue
KIND = "knowledge"  # Use "sft" for approved training or validation rows
SCHEMA = ""  # For SFT, use llm/contracts/report6_v1/explanation.v1.schema.json
ENTRIES = ""  # Optional local evidence table for resolving SFT entry IDs
SEND = False  # Plan first, then set True to run the text-only requests.


def run_cell():
    if not INPUT or not OUTPUT:
        raise ValueError("Set INPUT and OUTPUT")
    args = [INPUT, "--out", OUTPUT, "--kind", KIND]
    for flag, value in (
        ("--k-review", K_REVIEW),
        ("--sources", SOURCES),
        ("--schema", SCHEMA),
        ("--entries", ENTRIES),
    ):
        if value:
            args.extend((flag, value))
    if not SEND:
        return main(args)
    key = getpass("DeepSeek API key: ")
    try:
        if not key:
            raise ValueError("Enter a nonempty DeepSeek API key")
        return main([*args, "--send"], api_key=key)
    finally:
        del key


if __name__ == "__main__":
    run_cell()
