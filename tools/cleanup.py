"""Rejected-mail retention: move mail labelled Rejected that is older than N days to Gmail Trash.

Safety: only messages carrying the Rejected label ID are touched; starred messages are kept; messages go to Trash
(Gmail empties Trash after 30 days), never a permanent delete; dry runs only count; at most `max_per_run` per run.
"""
import logging

from googleapiclient.errors import HttpError

logger = logging.getLogger(__name__)


def find_old_rejections(service, label_id: str, days: int, max_per_run: int = 200) -> list[str]:
    ids, token = [], None
    while len(ids) < max_per_run:
        resp = service.users().messages().list(
            userId="me", labelIds=[label_id], q=f"older_than:{days}d -is:starred",
            maxResults=min(100, max_per_run - len(ids)), pageToken=token, includeSpamTrash=False,
        ).execute()
        ids += [m["id"] for m in resp.get("messages", [])]
        token = resp.get("nextPageToken")
        if not token:
            break
    return ids[:max_per_run]


def purge_old_rejections(service, label_id: str | None, days: int, dry_run: bool = False, max_per_run: int = 200) -> dict:
    """Returns {'found': n, 'trashed': n, 'errors': n, 'skipped': reason or None}."""
    if not label_id:
        return {"found": 0, "trashed": 0, "errors": 0, "skipped": "no Rejected label"}
    if days <= 0:
        return {"found": 0, "trashed": 0, "errors": 0, "skipped": "retention disabled"}
    try:
        ids = find_old_rejections(service, label_id, days, max_per_run)
    except HttpError as e:
        logger.warning(f"Rejected cleanup: listing failed: {e}")
        return {"found": 0, "trashed": 0, "errors": 1, "skipped": "list failed"}
    if dry_run:
        logger.info(f"Rejected cleanup (dry run): {len(ids)} message(s) older than {days} days would move to Trash")
        return {"found": len(ids), "trashed": 0, "errors": 0, "skipped": "dry run"}
    trashed = errors = 0
    for mid in ids:
        try:
            service.users().messages().trash(userId="me", id=mid).execute()
            trashed += 1
        except HttpError as e:
            errors += 1
            logger.warning(f"Rejected cleanup: could not trash {mid}: {e}")
    logger.info(f"Rejected cleanup: moved {trashed} message(s) older than {days} days to Trash ({errors} errors)")
    return {"found": len(ids), "trashed": trashed, "errors": errors, "skipped": None}
