"""Move mail from the old six MailAI labels into the three new ones.

  Job/Interview, Job/Follow-Up -> Job/Shortlisted
  Job/On-Hold                  -> Job/Applied
  Job/Rejection                -> Job/Rejected
  Job/Applied                  -> unchanged

Dry run by default (prints counts only). Add --apply to relabel. Add --delete-old-labels to remove the
now-empty old labels afterwards (deleting a label never deletes mail).
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

from tools import categories as cats  # noqa: E402
from tools.gmail_tool import get_gmail_service, get_or_create_label  # noqa: E402


def message_ids(service, label_id):
    ids, token = [], None
    while True:
        resp = service.users().messages().list(userId="me", labelIds=[label_id], maxResults=500, pageToken=token).execute()
        ids += [m["id"] for m in resp.get("messages", [])]
        token = resp.get("nextPageToken")
        if not token:
            return ids


def plan(existing_labels: dict, new_labels: dict) -> list[tuple[str, str, str]]:
    """(old_label_name, old_label_id, new_category) for every legacy label that exists in the mailbox."""
    out = []
    for name, category in cats.LEGACY_LABELS.items():
        if name in existing_labels and name != new_labels[category]:
            out.append((name, existing_labels[name], category))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="actually relabel (default: dry run)")
    ap.add_argument("--delete-old-labels", action="store_true", help="delete old labels once empty (mail is kept)")
    args = ap.parse_args(argv)
    load_dotenv()
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    service = get_gmail_service()
    labels = {lab["name"]: lab["id"] for lab in service.users().labels().list(userId="me").execute().get("labels", [])}
    new_names = cats.label_map()
    steps = plan(labels, new_names)
    if not steps:
        print("Nothing to migrate: none of the old labels exist.")
        return 0

    new_ids = {c: (get_or_create_label(service, n) if args.apply else labels.get(n)) for c, n in new_names.items()}
    total = 0
    for old_name, old_id, category in steps:
        ids = message_ids(service, old_id)
        total += len(ids)
        print(f"{old_name:<16} -> {new_names[category]:<16} {len(ids):>5} message(s)")
        if not args.apply or not ids:
            continue
        for i in range(0, len(ids), 1000):
            service.users().messages().batchModify(
                userId="me", body={"ids": ids[i:i + 1000], "addLabelIds": [new_ids[category]], "removeLabelIds": [old_id]}
            ).execute()
        if args.delete_old_labels and not message_ids(service, old_id):
            service.users().labels().delete(userId="me", id=old_id).execute()
            print(f"  deleted empty label {old_name}")
    print(("Relabelled " if args.apply else "Dry run: would relabel ") + f"{total} message(s).")
    if not args.apply:
        print("Run again with --apply to do it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
