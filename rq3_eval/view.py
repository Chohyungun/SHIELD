"""One opaque item per offline HTML file. Text is escaped, never repaired."""

import html
import re

from .core import digest, put, read_ref, require, seal, verify_seal


def render(blind_id, raw, neutral, evidence, checklist, rubric, availability="no_output"):
    # This is only an exposure flag, never an attempt to redact identifiable raw text.
    try:
        content = (
            raw.decode("utf-8")
            if raw is not None
            else (
                "Pending first raw; this is not a scored failure."
                if availability == "pending"
                else "Terminated without a first raw output."
            )
        )
        status = "UTF-8 original" if raw is not None else availability
    except UnicodeDecodeError:
        content = raw.hex()
        status = "UTF-8 decode failed; exact bytes shown as hex"
    possible = bool(
        re.search(r"(?i)\b(model|llama|gpt|gemma|qwen|rag_sft|base_llm)\b", content)
    )
    sections = [
        ("Neutral input", neutral),
        ("Permitted evidence", evidence),
        ("Checklist", checklist),
        ("First raw — E is scored on this original", content),
        ("Rubric", rubric),
    ]
    body = "".join(
        "<section><h2>"
        + html.escape(title)
        + "</h2><pre>"
        + html.escape(text, quote=True)
        + "</pre></section>"
        for title, text in sections
    )
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "script-src 'none'; style-src 'unsafe-inline'; connect-src 'none'; "
        "img-src 'none'; form-action 'none'; base-uri 'none'\">"
        "<title>Independent review</title><style>body{max-width:70ch;margin:2em auto;font:16px sans-serif}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px monospace}textarea{width:100%}</style>"
        "<h1>Independent review</h1><p>" + html.escape(blind_id) + "</p><p>" + status + "</p>"
        "<p>possible_unblinding="
        + str(possible).lower()
        + "</p>"
        + body
        + "<p>Save scoring in the independent JSON record. Corrected draft stays separate.</p>"
        '<label>Notes<textarea aria-label="Notes"></textarea></label>'
        + (
            '<p><a href="raw.bin" download="raw.bin">Original bytes</a></p>'
            if raw is not None
            else ""
        )
        + "</html>"
    )
    return page.encode("utf-8"), possible


def export_view(
    root,
    directory,
    blind_id,
    raw_ref,
    neutral_refs,
    freeze_ref,
    output_ref,
    *,
    stage_allowed,
    availability="pending",
):
    require(stage_allowed, "stage not unlocked")
    for r in (freeze_ref, output_ref):
        verify_seal(root, r["relative_path"], r["sha256"])
    require(set(neutral_refs) == {"neutral", "evidence", "checklist", "rubric"}, "neutral refs")
    raw = read_ref(root, raw_ref) if raw_ref else None
    texts = {k: read_ref(root, r).decode("utf-8") for k, r in neutral_refs.items()}
    page, flag = render(blind_id, raw, **texts, availability=availability)
    refs = [put(root, directory + "/index.html", page, raw=True)]
    if raw is not None:
        refs.append(put(root, directory + "/raw.bin", raw, raw=True))
        require(refs[-1]["sha256"] == raw_ref["sha256"], "view raw changed")
    return seal(
        root,
        directory + "/view_seal.json",
        "view",
        refs,
        (freeze_ref, output_ref),
        metadata={
            "blind_id": blind_id,
            "possible_unblinding": flag,
            "raw_sha256": digest(raw) if raw is not None else None,
        },
    )
