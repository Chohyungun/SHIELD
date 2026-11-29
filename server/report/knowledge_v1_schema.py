"""Knowledge v1 wire models. Strict JSON; runtime objects are frozen separately."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Text = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
Ident = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")]
Sha = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
MAX_INTEGER = 2**53 - 1
Positive = Annotated[int, Field(gt=0, le=MAX_INTEGER)]
Nonnegative = Annotated[int, Field(ge=0, le=MAX_INTEGER)]
Kind = Literal["definition", "observation", "check", "cause", "action"]
Purpose = Literal["rag_index", "phone_distribution", "sft"]
KINDS = ("definition", "observation", "check", "cause", "action")
AREAS = ("domain", "common", "extension")
FILES = ("knowledge.json", "sources.json", "evidence.json", "rights.json", "approvals.json")
METHOD = "nova508.excerpt.nfkc-hyphen-v1"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Constraints(Strict):
    substrate: tuple[Text, ...] | None = Field(default=None, min_length=1)
    coating_product: tuple[Text, ...] | None = Field(default=None, min_length=1)
    inspection_area: tuple[Text, ...] | None = Field(default=None, min_length=1)
    exposure: tuple[Text, ...] | None = Field(default=None, min_length=1)
    process_stage: tuple[Text, ...] | None = Field(default=None, min_length=1)


class Scope(Strict):
    summary: Text
    constraints: Constraints


class SourceRef(Strict):
    source_id: Ident
    pdf_sha256: Sha
    pdf_page: Positive
    printed_page: Text | None
    section: Text | None
    quote_sha256: Sha


class Dependency(Strict):
    entry_id: Ident
    entry_sha256: Sha


class Provenance(Strict):
    original_row_id: Text
    original_file_sha256: Sha
    ai_review_ref: Text
    ai_review_file_sha256: Sha
    model: Text | None
    run: Text | None
    shard: Text | None


class Entry(Strict):
    entry_id: Ident
    entry_sha256: Sha
    chunk_id: Ident
    kind: Kind
    text: Text
    scope: Scope
    source: SourceRef
    rights_id: Ident
    dependencies: tuple[Dependency, ...]
    provenance: Provenance


class DomainEntry(Entry):
    category_id: Positive
    relation: Literal["direct"]


class CommonEntry(Entry):
    concept_id: Ident
    relation: Literal["common_reference"]


class ExtensionEntry(Entry):
    concept_id: Ident
    relation: Literal["extension_reference"]


class KnowledgeDoc(Strict):
    schema_version: Literal["nova508.knowledge.v1"]
    knowledge_version: Text
    domain_entries: tuple[DomainEntry, ...]
    common_entries: tuple[CommonEntry, ...]
    extension_entries: tuple[ExtensionEntry, ...]


class Source(Strict):
    source_id: Ident
    title: Text
    publisher: Text
    edition: Text
    url: Text
    pdf_sha256: Sha
    page_system: Literal["pdf_1_based_with_optional_printed_label"]


class Sources(Strict):
    schema_version: Literal["nova508.knowledge_sources.v1"]
    sources: tuple[Source, ...]


class EvidenceValidation(Strict):
    method: Literal["nova508.excerpt.nfkc-hyphen-v1"]
    extractor: Text
    result: Literal["pass", "fail", "pending"]
    reviewer: Text
    checked_at: Text


class Evidence(Strict):
    chunk_id: Ident
    source_id: Ident
    pdf_page: Positive
    printed_page: Text | None
    section: Text | None
    quote: Annotated[Text, Field(max_length=400)]
    quote_sha256: Sha
    validation: EvidenceValidation


class EvidenceDoc(Strict):
    schema_version: Literal["nova508.knowledge_evidence.v1"]
    evidence: tuple[Evidence, ...]


class Right(Strict):
    rights_id: Ident
    source_id: Ident
    evidence_ref: Text
    evidence_file_sha256: Sha
    allowed_purposes: tuple[
        Literal["rag_index", "phone_distribution", "sft", "internal_review"], ...
    ]
    audience: tuple[Text, ...]
    conditions_satisfied: bool
    reviewed_by: Text
    reviewed_at: Text
    status: Literal["allowed", "denied", "unknown"]


class RightsDoc(Strict):
    schema_version: Literal["nova508.knowledge_rights.v1"]
    rights: tuple[Right, ...]


class Bindings(Strict):
    sources_sha256: Sha
    evidence_sha256: Sha
    rights_sha256: Sha


class Approval(Strict):
    entry_id: Ident
    entry_sha256: Sha
    decision: Literal["approve", "reject", "pending"]
    approver: Text | None
    role: Text | None
    actor_type: Literal["human", "ai", "none"]
    decided_at: Text | None
    semantic_review: bool
    scope_review: bool
    class_review: bool
    general_scope_approved: bool
    unresolved: Literal["none", "fix", "drop"]
    bindings: Bindings


class Approvals(Strict):
    schema_version: Literal["nova508.knowledge_approvals.v1"]
    approval_policy_ref: Text
    approvals: tuple[Approval, ...]


class FileIdentity(Strict):
    file_sha256: Sha
    size_bytes: Nonnegative


class ClassIndex(Strict):
    class_index: Nonnegative
    category_id: Positive


class ClassMap(Strict):
    name: Text
    file_sha256: Sha
    canonical_digest: Sha | None
    registered_category_ids: tuple[Positive, ...]
    index_to_category: tuple[ClassIndex, ...]


class Generator(Strict):
    version: Text
    config_sha256: Sha


class FileList(Strict):
    knowledge: FileIdentity = Field(alias="knowledge.json")
    sources: FileIdentity = Field(alias="sources.json")
    evidence: FileIdentity = Field(alias="evidence.json")
    rights: FileIdentity = Field(alias="rights.json")
    approvals: FileIdentity = Field(alias="approvals.json")


class KindCounts(Strict):
    definition: Nonnegative
    observation: Nonnegative
    check: Nonnegative
    cause: Nonnegative
    action: Nonnegative


class AreaCounts(Strict):
    domain: KindCounts
    common: KindCounts
    extension: KindCounts


class Inputs(Strict):
    original: Sha
    ai_review: Sha


class Manifest(Strict):
    schema_version: Literal["nova508.knowledge_bundle.v1"]
    knowledge_version: Text
    files: FileList
    counts: AreaCounts
    class_map: ClassMap
    generator: Generator
    purpose: Purpose
    audience: Text
    synthetic: bool
    inputs: Inputs


MODELS = dict(zip(FILES, (KnowledgeDoc, Sources, EvidenceDoc, RightsDoc, Approvals), strict=True))
MODELS["manifest.json"] = Manifest
