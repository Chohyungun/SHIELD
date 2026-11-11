"""Error details for progress records.

Before a provider key exists in the process, the full class, message prefix and the
failing frame are safe to record (072b hid them and made diagnosis impossible).
After key entry only the class and a category are recorded; the message is dropped
because transport libraries may echo request headers.
"""
from __future__ import annotations

import traceback
from pathlib import PurePath

MESSAGE_LIMIT = 240


def _frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    if not frames:
        return None
    last = frames[-1]
    return f"{PurePath(last.filename).name}:{last.lineno}:{last.name}"


def error_details(error: BaseException, *, key_present: bool, category: str | None = None,
                  secrets: tuple[str, ...] = ()) -> dict:
    details = {"error_type": type(error).__name__}
    if category:
        details["error_category"] = category
    if key_present:
        return details
    message = str(error)
    for secret in secrets:
        if secret:
            message = message.replace(secret, "[redacted]")
    details["error_message"] = message[:MESSAGE_LIMIT]
    details["error_frame"] = _frame(error)
    cause = error.__cause__ or error.__context__
    if cause is not None and cause is not error:
        details["cause_type"] = type(cause).__name__
        details["cause_message"] = str(cause)[:MESSAGE_LIMIT]
    return details


def full_traceback(error: BaseException, *, key_present: bool) -> str | None:
    """Full traceback text only when no key is in the process (C4 diagnostic notebook)."""
    if key_present:
        return None
    return "".join(traceback.format_exception(type(error), error, error.__traceback__))
