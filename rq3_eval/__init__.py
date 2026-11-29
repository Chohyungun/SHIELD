"""RQ3 synthetic-only evaluation records; no model or network execution."""

MODE = "synthetic_dry_run"
ARMS = ("template", "base_llm", "rag", "rag_sft")
STAGES = ("MAIN_REPORT", "EXTRA_QA")
VERSION = "nova508.rq3/0.1"
