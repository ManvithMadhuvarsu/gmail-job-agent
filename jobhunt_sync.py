"""The job-hunt side of the mailbox. Run after main.py with JOBHUNT_DIR pointing at a checkout of the job-hunt repo.

  1. Tracks every application (Applied / Shortlisted / Rejected) from the mail MailAI just classified.
  2. Writes a recruiter email and a referral request for each job in state/outreach.json, resume attached.
  3. Writes a follow-up when an application was confirmed 7-21 days ago and nothing came back.
  4. Writes a LinkedIn connection note and first messages for each job. The user copies and sends them; nothing here touches LinkedIn.

Every email is saved as a Gmail draft. Nothing is sent. When there is no real thing to say about a company, no draft is
made and a question is left for the user; answer it with MAIL_COMPANY and MAIL_NOTICED.
"""
import json
import logging
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from email.utils import parseaddr, parsedate_to_datetime
from pathlib import Path

from agents import writer
from tools import audit_log
from tools import categories as cats
from tools.atomic_io import atomic_write_json

logger = logging.getLogger(__name__)
IST = timezone(timedelta(hours=5, minutes=30))
AFTER_DAYS, UNTIL_DAYS, MAX_FOLLOW_UPS, WAIT_DAYS = 7, 21, 3, 14
KEEP_NOTES_DAYS = 30


# ── Company names ─────────────────────────────────────────────────────────────
FILLER = re.compile(r"\b(human resources|talent acquisition|hiring team|talent team|recruiting team|recruitment|recruiting|careers?|"
                    r"talent|jobs|hr|team|hiring|do not reply|donotreply|no-?reply|notifications?|via .*)\b", re.I)
PLATFORM = re.compile(r"workday|greenhouse|ashby|lever|smartrecruiters|workable|icims|linkedin|indeed|naukri|successfactors|taleo|hirepro|"
                      r"instahyre|gmail|outlook|yahoo|hotmail|hackerrank|codility|calendly", re.I)
SUBJECT_COMPANY = (r"^(?:re: |fwd: )?(.{2,50}?) (?:has )?received your application",
                   r"(?:applying|application|interest|interview) (?:to|at|with|in) (.{2,60}?)(?:[,!|.:]|\s[-\u2013\u2014]\s|$)")
NOT_A_COMPANY = re.compile(r"^(we|we have|we ve|us|our|the|your|this|a|an|you)\b", re.I)


def norm(s) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def company_of(subject: str, sender: str) -> str | None:
    """The company a job email is about, or None when it isn't clear."""
    subject = " ".join((subject or "").split())
    for pat in SUBJECT_COMPANY:
        m = re.search(pat, subject, re.I)
        if m and not NOT_A_COMPANY.match(norm(m.group(1))) and not re.search(r"\b(role|position|engineer|scientist|developer)\b", m.group(1), re.I):
            return m.group(1).strip()
    display, address = parseaddr(sender or "")
    display = re.sub(r"\(.*?\)", " ", display)
    short = " ".join(re.sub(r"[_|,]", " ", FILLER.sub(" ", display)).split()).strip(" -@")
    labels = address.split("@")[-1].lower().split(".")
    second = ("co", "com", "org", "net", "ac")
    org = labels[-3] if len(labels) > 2 and labels[-2] in second else labels[-2] if len(labels) > 1 else ""
    usable = len(norm(short)) >= 3 and not PLATFORM.search(display)
    named = short != " ".join(display.split()) or norm(short).replace(" ", "")[:4] == org[:4]
    if usable and (named or not org or PLATFORM.search(address)):
        return short
    return org.title() if org and not PLATFORM.search(address) else None


# ── Tracker ───────────────────────────────────────────────────────────────────
def when(e: dict) -> str:
    """When the mail arrived (IST). MailAI reads newest first, so its processing time would put old news on top."""
    try:
        return parsedate_to_datetime(e["email_date"]).astimezone(IST).isoformat(timespec="seconds")
    except (KeyError, TypeError, ValueError):
        return e.get("ts", "")


def track(apps: dict, entries: list[dict], roles: dict, seen: set) -> None:
    """Fold MailAI's classified mail into one row per company. The latest real news wins."""
    for e in sorted(entries, key=when):
        status = e.get("category")
        if status not in cats.JOB_CATEGORIES or e.get("dry_run") or e.get("email_id") in seen:
            continue
        seen.add(e.get("email_id"))
        company = company_of(e.get("subject", ""), e.get("sender", ""))
        if not company:
            company = "Unclear: " + (e.get("subject") or "")[:60]
        day, row = when(e)[:10], apps.get(norm(company))
        if row is None:
            row = apps[norm(company)] = {"company": company, "status": status, "first": day}
        elif not (status == cats.APPLIED and row["status"] == cats.SHORTLISTED):  # "we got your documents" isn't a step back
            row["status"] = status
        row["updated"], row["mail"] = day, (e.get("subject") or "")[:120]
        known = roles.get(norm(company), set())
        if len(known) == 1:
            row["role"] = next(iter(known))


def cell(s) -> str:
    return " ".join(str(s or "").replace("|", "/").split())


def tracker_md(apps: dict, questions: dict, stamp: str) -> str:
    count = {c: sum(1 for a in apps.values() if a["status"] == c) for c in cats.JOB_CATEGORIES}
    lines = ["# Applications", "", f"Updated {stamp}. {count[cats.SHORTLISTED]} shortlisted, {count[cats.APPLIED]} waiting, {count[cats.REJECTED]} rejected.", ""]
    if questions:
        lines += ["## Needs you", ""] + [f"- **{cell(q['company'])}:** {cell(q['ask'])}" for q in questions.values()] + [""]
    lines += ["| Status | Company | Role | First mail | Last update | Follow-up drafted | Last mail |", "|---|---|---|---|---|---|---|"]
    order = {cats.SHORTLISTED: 0, cats.APPLIED: 1, cats.REJECTED: 2}
    rows = sorted(sorted(apps.values(), key=lambda a: a["updated"], reverse=True), key=lambda a: order[a["status"]])
    lines += [f"| {a['status'].title()} | {cell(a['company'])} | {cell(a.get('role'))} | {a['first']} | {a['updated']} | {a.get('followed_up', '')} | {cell(a['mail'])} |" for a in rows]
    return "\n".join(lines) + "\n"


# ── Emails for a found job ────────────────────────────────────────────────────
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
HIRING_BOX = re.compile(r"career|jobs?\b|recruit|talent|hiring|\bhr\b|people|resume|\bcv\b", re.I)
HIRING_TEXT = re.compile(r"(send|email|mail|share|submit|forward|write to|reach out|contact).{0,80}$", re.I)
APPLY_TEXT = re.compile(r"resume|\bcv\b|apply|application|interested|recruiter|hiring manager|questions about (the|this) (role|position|job)", re.I)
NOT_HIRING = re.compile(r"accommodat|accessib|disab|privacy|data protection|gdpr|legal|fraud|scam|phish|impersonat|suspicious|verify|"
                        r"no-?reply|do-?not-?reply|support@|security@|abuse@|press@|media@", re.I)


def posted_email(description: str) -> str | None:
    """A hiring address printed in the job post, or None. Accommodation, privacy and scam-report addresses don't count."""
    d = description or ""
    for m in EMAIL.finditer(d):
        before, after = d[max(0, m.start() - 160):m.start()], d[m.end():m.end() + 60]
        if NOT_HIRING.search(before + m.group(0) + after):
            continue
        if HIRING_BOX.search(m.group(0).split("@")[0]) or (HIRING_TEXT.search(before) and APPLY_TEXT.search(before + after)):
            return m.group(0)
    return None


def job_emails(job: dict, noticed: str, p: dict) -> list[dict]:
    title, company, resume = writer.clean(job["title"]), writer.clean(job["company"]), " My resume is attached." if job.get("attach") else ""
    return [
        {"kind": "recruiter", "to": posted_email(job.get("description")), "subject": f"{title} role",
         "body": writer.assemble(f"Hi {company} team,", [
             writer.intro(p), noticed, f"I'd like to be considered for the {title} role: {job['url']}\n{resume.strip()}",
             "If you have questions about this kind of work, I'm happy to help either way."], p)},
        {"kind": "referral", "to": None, "subject": f"{title} role at {company}",
         "body": writer.assemble("Hi,", [
             writer.intro(p), noticed, f"I'm interested in the {title} role at {company}: {job['url']}\n{resume.strip()}",
             "Would you be open to referring me? No problem if not.",
             "And if I can ever help you with something on the AI side, just ask."], p)},
    ]


def follow_up(company: str, role: str | None, day: datetime, noticed: str, p: dict) -> dict:
    what = f"for the {writer.clean(role)} role" if role else f"to {company}"
    return {"kind": "follow-up", "to": None, "subject": f"My application to {company}",
            "body": writer.assemble(f"Hi {company} team,", [
                writer.intro(p), f"I applied {what} and got your confirmation on {day.day} {day:%B}. Is there any news on it?", noticed,
                "If you need anything else from me, I'm happy to help."], p)}


# ── Follow-up search ──────────────────────────────────────────────────────────
CONFIRMED = re.compile(r"received your application|application (has been |was )?(received|submitted|confirm)|(thanks|thank you) for (applying|your application)", re.I)
CONFIRM_QUERY = (f'older_than:{AFTER_DAYS}d newer_than:{UNTIL_DAYS}d -in:sent {{subject:"received your application" subject:"application received" '
                 'subject:"application submitted" subject:"application confirmation" subject:"application has been received" '
                 'subject:"thank you for applying" subject:"thanks for applying" subject:"thank you for your application"}')
CLOSED_QUERY = (f'newer_than:{UNTIL_DAYS + 10}d -in:sent {{label:Job-Rejected label:Job-Shortlisted subject:interview subject:assessment '
                '"not be moving forward" "not to move forward" "not moving forward" "with other candidates" "not been selected" "not selected" '
                '"position has been filled"}')
SENT_QUERY = f"in:sent newer_than:{UNTIL_DAYS}d {{subject:follow subject:following subject:application subject:role}}"


def headers(service, query: str, limit: int = 60) -> list[dict]:
    found = service.users().messages().list(userId="me", q=query, maxResults=limit).execute().get("messages") or []
    out = []
    for m in found:
        d = service.users().messages().get(userId="me", id=m["id"], format="metadata", metadataHeaders=["From", "To", "Subject"]).execute()
        h = {x["name"].lower(): x["value"] for x in (d.get("payload") or {}).get("headers") or []}
        out.append({"id": m["id"], "from": h.get("from", ""), "to": h.get("to", ""), "subject": h.get("subject", ""), "ms": int(d.get("internalDate") or 0)})
    return out


def body_of(service, message_id: str) -> str:
    from tools.gmail_tool import _parse_email
    return _parse_email(service.users().messages().get(userId="me", id=message_id, format="full").execute())["body"]


def mentions(company: str, m: dict) -> bool:
    return f" {norm(company)} " in f" {norm(m['from'] + ' ' + m['subject'] + ' ' + m['to'])} "


# ── The run ───────────────────────────────────────────────────────────────────
def load(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


class Sync:
    def __init__(self, root: Path, service, now: datetime, invoke=None, save=None):
        self.root, self.service, self.now, self.invoke = root, service, now, invoke
        self.today = now.strftime("%Y-%m-%d")
        if save is None:
            from tools.gmail_tool import save_draft as save
        self.save_draft = save
        self.box = load(root / "state/outreach.json", {})
        self.mail = load(root / "state/mail.json", {})
        self.done = self.box.setdefault("done", {})
        self.apps, self.questions = self.mail.setdefault("apps", {}), self.mail.setdefault("questions", {})
        self.answers = self.mail.setdefault("answers", {})
        self.profile = writer.load_profile()
        self.created, self.asked, self.notes, self.linked = [], [], [], []

    def write(self):
        atomic_write_json(self.root / "state/outreach.json", self.box)
        atomic_write_json(self.root / "state/mail.json", self.mail)

    def noticed(self, company: str, text: str) -> str | None:
        """What we can truthfully say about them: the user's own words first, then the model's checked sentence."""
        c = norm(company)
        if c in self.answers:
            return self.answers[c]
        if c in self.questions:  # already asked, still waiting
            return None
        try:
            line = writer.notice(company, text, self.invoke)
        except Exception as e:  # AI busy or down: leave this company for the next run
            logger.warning(f"{company}: skipped this run ({type(e).__name__})")
            return None
        if line is None:
            self.questions[c] = {"company": company, "ask": "What's one real thing you noticed about them?", "date": self.today}
            self.asked.append(self.questions[c])
        return line

    def draft(self, key: str, company: str, e: dict, attach: Path | None = None) -> bool:
        if key in self.done:
            return True
        if not self.save_draft(self.service, e["to"], e["subject"], e["body"], attach=attach):
            return False
        self.done[key] = self.today
        self.created.append({"company": company, "kind": e["kind"]})
        self.write()  # so a crash later in the run can't create it twice
        return True

    def linkedin(self, job: dict, line: str) -> bool:
        """Saves the LinkedIn wording for one job. False means the AI was down, so try again next run."""
        saved, key = self.box.setdefault("linkedin", []), f"{job['id']}:linkedin"
        if key in self.done:
            return True
        try:
            note = writer.linkedin_note(job["company"], line, job.get("description"), self.profile, self.invoke)
        except Exception as e:
            logger.warning(f"{job['company']}: LinkedIn note skipped this run ({type(e).__name__})")
            return False
        saved.append({k: job.get(k) for k in ("id", "company", "title", "url", "score")} | {"date": self.today, "note": note}
                     | writer.linkedin_messages(job["company"], job["title"], job["url"], line, self.profile))
        self.done[key] = self.today
        self.linked.append(job["company"])
        self.write()
        return True

    def jobs(self):
        oldest = (self.now - timedelta(days=WAIT_DAYS)).strftime("%Y-%m-%d")
        self.box["pending"] = [j for j in self.box.get("pending", []) if j.get("title") and j.get("url") and j.get("date", self.today) >= oldest]
        for job in list(self.box["pending"]):
            attach = self.root / job["attach"] if job.get("attach") else None
            if attach and not attach.is_file():
                continue  # the resume isn't built yet
            line = self.noticed(job["company"], job.get("description"))
            if line is None:
                continue
            if all([*(self.draft(f"{job['id']}:{e['kind']}", job["company"], e, attach) for e in job_emails(job, line, self.profile)), self.linkedin(job, line)]):
                self.box["pending"].remove(job)

    def follow_ups(self, roles: dict):
        confirmed = [m for m in headers(self.service, CONFIRM_QUERY) if CONFIRMED.search(m["subject"])]
        if not confirmed:
            return
        closed = headers(self.service, CLOSED_QUERY, 100) + headers(self.service, SENT_QUERY)
        names, made = set(), 0
        for m in sorted(confirmed, key=lambda x: x["ms"]):
            company = company_of(m["subject"], m["from"])
            c = norm(company)
            key = f"followup:{c}"
            if not c or c in names or key in self.done or any(mentions(company, x) for x in closed):
                continue
            if self.apps.get(c, {}).get("status", cats.APPLIED) != cats.APPLIED:
                continue
            names.add(c)
            line = self.noticed(company, body_of(self.service, m["id"]))
            if line is None:
                continue
            known = roles.get(c, set())
            e = follow_up(company, next(iter(known)) if len(known) == 1 else None, datetime.fromtimestamp(m["ms"] / 1000, IST), line, self.profile)
            if self.draft(key, company, e):
                made += 1
                if c in self.apps:
                    self.apps[c]["followed_up"] = self.today
            if made >= MAX_FOLLOW_UPS:
                break

    def run(self, entries: list[dict], answer: tuple[str, str] = ("", "")):
        company, said = answer
        if norm(company) and said.strip():
            text = writer.clean(said).replace("\n", " ")
            self.answers[norm(company)] = text if text.endswith((".", "?")) else text + "."
            self.questions.pop(norm(company), None)
        roles: dict = {}
        for h in load(self.root / "state/scored.json", []):
            roles.setdefault(norm(h.get("company")), set()).add(h.get("title"))
        seen = set(self.mail.get("seen", []))
        fresh = [e for e in entries if e.get("email_id") not in seen]
        track(self.apps, fresh, roles, seen)
        self.notes = [{"company": company_of(e.get("subject", ""), e.get("sender", "")) or (e.get("subject") or "")[:60], "needs": e["notes"][7:]}
                      for e in fresh if (e.get("notes") or "").startswith("needs: ") and not e.get("dry_run")]
        for n in self.notes:
            self.questions[f"reply {norm(n['company'])}"] = {"company": n["company"], "date": self.today,
                                                            "ask": f"They asked for something I don't know, so check the reply before sending: {n['needs']}"}
        shortlisted = [company_of(e.get("subject", ""), e.get("sender", "")) or (e.get("subject") or "")[:60]
                       for e in fresh if e.get("category") == cats.SHORTLISTED and not e.get("dry_run")]
        replies = [{"company": company_of(e.get("subject", ""), e.get("sender", "")) or "", "kind": "reply"} for e in fresh if e.get("draft_id")]
        self.mail["seen"] = [*self.mail.get("seen", []), *(e["email_id"] for e in fresh if e.get("email_id") in seen)][-5000:]
        try:
            self.jobs()
            self.follow_ups(roles)
        finally:
            old = (self.now - timedelta(days=UNTIL_DAYS)).strftime("%Y-%m-%d")
            for k in [k for k, q in self.questions.items() if q["date"] < old]:
                del self.questions[k]
            for k in [k for k, v in self.done.items() if v < (self.now - timedelta(days=120)).strftime("%Y-%m-%d")]:
                del self.done[k]
            if self.box.get("linkedin"):
                keep = (self.now - timedelta(days=KEEP_NOTES_DAYS)).strftime("%Y-%m-%d")
                self.box["linkedin"] = [n for n in self.box["linkedin"] if n["date"] >= keep]
            self.write()
            report = self.root / "reports/applications.md"
            report.parent.mkdir(exist_ok=True)
            report.write_text(tracker_md(self.apps, self.questions, self.now.strftime("%d %b %Y, %H:%M IST")), encoding="utf-8")
        summary = {"drafts": replies + self.created, "questions": self.asked, "needs": self.notes, "shortlisted": shortlisted, "linkedin": self.linked}
        print(f"jobhunt: {len(summary['drafts'])} drafts, {len(self.asked)} questions, {len(self.apps)} companies tracked")
        return summary


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    root = Path(os.environ["JOBHUNT_DIR"]).resolve()
    if not (root / "data/profile.json").is_file():
        sys.exit("JOBHUNT_DIR must point at the job-hunt repo")
    from tools.gmail_tool import get_gmail_service
    sync = Sync(root, get_gmail_service(), datetime.now(IST))
    summary = sync.run(list(audit_log.iter_entries()), (os.getenv("MAIL_COMPANY", ""), os.getenv("MAIL_NOTICED", "")))
    out = os.getenv("MAIL_SUMMARY", "").strip()
    if out:
        Path(out).write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
