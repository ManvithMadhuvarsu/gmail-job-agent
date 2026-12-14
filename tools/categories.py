"""The only job-mail classes MailAI uses: Applied, Shortlisted, Rejected (+ IRRELEVANT for non-job mail, never labelled)."""
import os

APPLIED = "APPLIED"
SHORTLISTED = "SHORTLISTED"
REJECTED = "REJECTED"
IRRELEVANT = "IRRELEVANT"

JOB_CATEGORIES = (APPLIED, SHORTLISTED, REJECTED)
ALL_CATEGORIES = JOB_CATEGORIES + (IRRELEVANT,)

LABEL_ENV = {APPLIED: "LABEL_APPLIED", SHORTLISTED: "LABEL_SHORTLISTED", REJECTED: "LABEL_REJECTED"}
DEFAULT_LABELS = {APPLIED: "Job/Applied", SHORTLISTED: "Job/Shortlisted", REJECTED: "Job/Rejected"}

LEGACY = {
    "REJECTION": REJECTED,
    "INTERVIEW": SHORTLISTED,
    "FOLLOW_UP": SHORTLISTED,
    "FOLLOWUP": SHORTLISTED,
    "OFFER": SHORTLISTED,
    "HOLD": APPLIED,
    "ON_HOLD": APPLIED,
}
LEGACY_LABELS = {
    "Job/Rejection": REJECTED,
    "Job/Interview": SHORTLISTED,
    "Job/Follow-Up": SHORTLISTED,
    "Job/On-Hold": APPLIED,
}

ACTIONS = {APPLIED: "LABEL_ONLY", SHORTLISTED: "DRAFT_CONFIRM", REJECTED: "DRAFT_FEEDBACK", IRRELEVANT: "SKIP"}


def normalize(value: str | None) -> str | None:
    """Map any old or new category name to one of ALL_CATEGORIES; None if unknown."""
    if not value:
        return None
    v = str(value).strip().upper().replace("-", "_").replace(" ", "_")
    if v in ALL_CATEGORIES:
        return v
    return LEGACY.get(v)


def label_map() -> dict[str, str]:
    return {c: (os.getenv(LABEL_ENV[c]) or DEFAULT_LABELS[c]) for c in JOB_CATEGORIES}


def rejected_retention_days() -> int:
    raw = (os.getenv("REJECTED_RETENTION_DAYS") or "39").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 39
