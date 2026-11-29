"""Pinned excerpt identity algorithm; semantic review remains a human decision.

Excerpt normalization and page matching,
without its project-specific source/chunk naming or CSV mutation.
"""

import re
import subprocess
import unicodedata
from pathlib import Path

from .knowledge_v1_schema import METHOD
from .knowledge_v1_validation import KnowledgeV1Error, fail, sha256


def norm(text, keep_hyphen):
    t = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", t)
    t = re.sub(r"(\w)-[ \t]*\n\s*(\w)", r"\1-\2" if keep_hyphen else r"\1\2", t)
    return re.sub(r"\s+", " ", t).strip()


def verify_pdf_excerpt(pdf, pdf_sha256, page, quote):
    path = Path(pdf)
    if path.is_symlink() or not path.is_file() or sha256(path.read_bytes()) != pdf_sha256:
        fail("K_PDF_HASH", str(path))
    if type(page) is not int or page <= 0 or not quote.strip() or len(quote) > 400:
        fail("K_EXCERPT", "invalid PDF page or excerpt")
    variants = []
    try:
        version = (
            subprocess.run(["pdftotext", "-v"], capture_output=True, check=True)
            .stderr.decode()
            .splitlines()[0]
        )
        for mode in (["-layout"], []):
            res = subprocess.run(
                ["pdftotext", "-f", str(page), "-l", str(page), *mode, str(path.resolve()), "-"],
                capture_output=True,
                check=True,
            )
            text = res.stdout.decode("utf-8", errors="replace")
            variants.extend((norm(text, True), norm(text, False)))
    except (OSError, subprocess.CalledProcessError, IndexError) as exc:
        raise KnowledgeV1Error("K_EXCERPT_TOOL", str(exc)) from exc
    for span in quote.split(" … "):
        a, b = norm(span, True), norm(span, False)
        if not a or not any(a in v or b in v for v in variants):
            fail("K_EXCERPT", "excerpt absent from specified PDF page")
    return {"method": METHOD, "extractor": version, "result": "pass"}
