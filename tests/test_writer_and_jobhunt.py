import base64
import email as pyemail
import json
from datetime import datetime, timedelta
from email import policy

import pytest

import jobhunt_sync as js
from agents import classifier_agent as ca
from agents import writer
from tools import categories as cats
from tools import gmail_tool

P = {"full_name": "Asha Rao", "short_name": "Asha", "intro": "I'm Asha, an AI engineer at Initech. I help support teams answer faster.",
     "phone": "+1 555", "linkedin": "https://linkedin.com/in/x", "notice_period": "2 months"}
JD = "Bluebird Health connects people with doctors. The machine learning team builds matching models that pair patients with the right provider across 40 states."
GOOD = {"quote": "builds matching models that pair patients", "line": "I saw your team builds matching models that pair patients with the right provider."}


def model(*answers):
    queue, calls = list(answers), []

    def invoke(prompt, inputs):
        prompt.format_messages(**inputs)  # every variable must be filled
        calls.append(inputs)
        return json.dumps(queue.pop(0))
    invoke.calls = calls
    return invoke


# ── writing rules ──
def test_notice_keeps_a_grounded_line():
    assert writer.notice("Bluebird Health", JD, model(GOOD)) == GOOD["line"]


@pytest.mark.parametrize("bad", [
    {"quote": "made up words here", "line": GOOD["line"]},
    {"quote": GOOD["quote"], "line": "I saw your innovative team is truly impressive!"},
    {"quote": GOOD["quote"], "line": "I saw your team builds matching models, which matches my experience."},
    {"quote": GOOD["quote"], "line": "I saw your team builds matching models across 90 states."},
    {"quote": GOOD["quote"], "line": 'I noticed "builds matching models that pair patients".'},
    {"quote": GOOD["quote"], "line": "I saw they build matching models that pair patients."},
    {"quote": GOOD["quote"], "line": "I saw your team is enabling the scaling of matching models."},
    {"quote": GOOD["quote"], "line": "I saw you recently raised money from several famous investors worldwide."},
])
def test_notice_rejects_then_retries_then_gives_up(bad):
    m = model(bad, GOOD)
    assert writer.notice("Bluebird Health", JD, m) == GOOD["line"]
    assert "rejected" in m.calls[1]["feedback"]
    assert writer.notice("Bluebird Health", JD, model(bad, bad, bad)) is None


def test_notice_says_nothing_when_there_is_nothing():
    assert writer.notice("X", JD, model({"quote": None, "line": None})) is None
    assert writer.notice("X", "Thanks for applying.", model()) is None


def mail(body="We would like to talk about the ML Engineer role next week. Please share your notice period.", name="Priya Sharma"):
    return {"id": "1", "subject": "Next round", "sender": f"{name} <p@acme.com>", "sender_name": name, "body": body}


def test_reply_shape():
    body, missing = writer.reply(mail(), "DRAFT_RESPONSE", P, model({
        "quote": "share your notice period", "body": "Thanks for the note about the ML Engineer role. My notice period is 2 months. Happy to help with anything else you need.",
        "missing": ["expected salary"]}))
    assert body.startswith("Hi Priya,\n\n" + P["intro"])
    assert body.rstrip().endswith("Thanks,\nAsha\n+1 555\nhttps://linkedin.com/in/x")
    assert missing == ["expected salary"]


@pytest.mark.parametrize("body,quote", [
    ("I am excited to talk. Happy to help.", "share your notice period"),
    ("My notice period is 3 months. Happy to help.", "share your notice period"),
    ("I'm free. Happy to help.", "words they never wrote"),
])
def test_bad_reply_makes_no_draft(body, quote):
    bad = {"quote": quote, "body": body}
    assert writer.reply(mail(), "DRAFT_CONFIRM", P, model(bad, bad)) == ("", [])


@pytest.mark.parametrize("name,want", [("Priya Sharma", "Hi Priya,"), ("Acme Hiring Team", "Hi,"), ("Workday", "Hi,"), ("", "Hi,")])
def test_greeting(name, want):
    assert writer.greeting({"sender_name": name}) == want


def test_fixed_lines_follow_the_rules():
    job = {"id": "j", "title": "ML Engineer", "company": "Bluebird Health", "url": "https://jobs/1", "attach": "r.pdf"}
    mails = js.job_emails(job, GOOD["line"], P) + [js.follow_up("Bluebird Health", "ML Engineer", datetime(2026, 12, 21), GOOD["line"], P)]
    for e in mails:
        text = e["body"].replace("https://jobs/1", "").replace(P["linkedin"], "")
        assert writer.style_problems(text) == [], e["kind"]
        assert P["intro"] in e["body"] and GOOD["line"] in e["body"] and "help" in e["body"].split("Thanks,")[0].split("\n\n")[-2]


def test_if_shortlisted_is_only_a_confirmation():
    m = {"id": "1", "subject": "We\u2019ve Received Your Application", "sender": "Hooli Talent Team <no-reply@ashbyhq.com>",
         "body": "We're glad to have received your application. If you\u2019re shortlisted, you\u2019ll receive an email about the interview."}
    assert ca._heuristic_result(m)[0] == cats.APPLIED
    assert ca._heuristic_result({**m, "body": "You are shortlisted for the interview."})[0] == cats.SHORTLISTED


# ── drafts ──
def test_save_draft_attaches_pdf_and_allows_empty_to(tmp_path):
    pdf = tmp_path / "R.pdf"
    pdf.write_bytes(b"%PDF")
    sent = {}

    class Svc:
        def users(self): return self
        def drafts(self): return self
        def create(self, userId, body): sent.update(body); return self
        def execute(self): return {"id": "d1"}
    assert gmail_tool.save_draft(Svc(), None, "Hi\r\nBcc: x@y.z", "body", attach=pdf) == "d1"
    m = pyemail.message_from_bytes(base64.urlsafe_b64decode(sent["message"]["raw"]), policy=policy.default)
    assert m["To"] is None and m["Bcc"] is None
    assert [a.get_filename() for a in m.iter_attachments()] == ["R.pdf"]


# ── company names ──
@pytest.mark.parametrize("subject,sender,want", [
    ("Umbrella Labs received your application!", "WorkdaySystem_DoNotReply <t@myworkday.com>", "Umbrella Labs"),
    ("Thank you for applying to Bluebird Health, Asha!", "Bluebird Health Hiring Team <n@ashbyhq.com>", "Bluebird Health"),
    ("We\u2019ve Received Your Application", "Hooli Talent Team <n@ashbyhq.com>", "Hooli"),
    ("Thank you for applying", "Stark Careers <r@stark.com>", "Stark"),
    ("Interview", "Priya Sharma <priya@acme.co.in>", "Acme"),
    ("Your application for the ML Engineer role", "Acme <x@greenhouse.io>", "Acme"),
    ("Application received", "Workday <x@myworkday.com>", None),
    ("Thank you for applying", "no-reply@greenhouse.io", None),
])
def test_company_of(subject, sender, want):
    assert js.company_of(subject, sender) == want


@pytest.mark.parametrize("text,want", [
    ("Send your resume to priya@acme.co.in today.", "priya@acme.co.in"), ("Contact: careers@acme.com.", "careers@acme.com"),
    ("If you need an accommodation to apply, email hr@acme.com", None), ("Report recruiting fraud to jobs@acme.com", None),
    ("Our founder ann@acme.com started in 2020.", None), (None, None)])
def test_posted_email(text, want):
    assert js.posted_email(text) == want


# ── tracker ──
def entry(i, status, subject="Thank you for applying to Acme", ts="2026-12-01T00:00:00", **kw):
    return {"email_id": str(i), "category": status, "subject": subject, "sender": "x@greenhouse.io", "ts": ts, **kw}


def test_tracker_latest_news_wins():
    apps, seen = {}, set()
    js.track(apps, [entry(1, "APPLIED")], {"acme": {"ML Engineer"}}, seen)
    assert (apps["acme"]["status"], apps["acme"]["role"]) == ("APPLIED", "ML Engineer")
    js.track(apps, [entry(2, "SHORTLISTED", ts="2026-12-03")], {}, seen)
    js.track(apps, [entry(3, "APPLIED", ts="2026-12-04")], {}, seen)
    assert apps["acme"]["status"] == "SHORTLISTED"
    js.track(apps, [entry(4, "REJECTED", ts="2026-12-05"), entry(5, "IRRELEVANT"), entry(6, "SHORTLISTED", ts="2026-12-06", dry_run=True)], {}, seen)
    assert apps["acme"]["status"] == "REJECTED" and len(apps) == 1
    assert "| Rejected | Acme |" in js.tracker_md(apps, {}, "now")


# ── the whole run, with a fake mailbox ──
NOW = datetime(2026, 12, 29, 12, tzinfo=js.IST)


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBHUNT_DIR", str(tmp_path))
    for d in ("data", "state"):
        (tmp_path / d).mkdir()
    (tmp_path / "data/profile.json").write_text(json.dumps(P))
    (tmp_path / "r.pdf").write_bytes(b"%PDF")
    job = {"id": "j1", "title": "ML Engineer", "company": "Bluebird Health", "url": "https://jobs/1", "description": JD, "attach": "r.pdf", "date": "2026-12-28"}
    (tmp_path / "state/outreach.json").write_text(json.dumps({"pending": [job]}))
    boxes = {"confirmed": [], "closed": []}
    monkeypatch.setattr(js, "headers", lambda s, q, limit=60: boxes["confirmed"] if q.startswith("older_than") else boxes["closed"] if q.startswith("newer_than") else [])
    monkeypatch.setattr(js, "body_of", lambda s, i: JD)
    drafts = []

    def save(service, to, subject, body, attach=None):
        drafts.append((to, subject, body, attach))
        return "d"

    def go(invoke, entries=(), answer=("", ""), save=save):
        s = js.Sync(tmp_path, None, NOW, invoke, save)
        return s.run(list(entries), answer)
    go.root, go.drafts, go.boxes = tmp_path, drafts, boxes
    return go


def test_job_drafts_made_once(world):
    out = world(model(GOOD))
    assert [d["kind"] for d in out["drafts"]] == ["recruiter", "referral"]
    assert all(d[3].name == "r.pdf" for d in world.drafts)
    assert world(model())["drafts"] == [] and len(world.drafts) == 2


def test_unknown_company_asks_once_then_uses_the_answer(world):
    none = {"quote": None, "line": None}
    out = world(model(none))
    assert out["drafts"] == [] and out["questions"][0]["company"] == "Bluebird Health"
    assert "Needs you" in (world.root / "reports/applications.md").read_text(encoding="utf-8")
    assert world(model())["questions"] == []
    world(model(), answer=("bluebird health", "I saw your talk on doctor matching"))
    assert len(world.drafts) == 2 and "I saw your talk on doctor matching." in world.drafts[0][2]


def test_tracker_uses_the_mail_date_not_the_processing_order():
    apps = {}
    newest_first = [entry(1, "REJECTED", ts="2026-12-29T10:00:00", email_date="Tue, 15 Dec 2026 10:00:00 +0530"),
                    entry(2, "APPLIED", ts="2026-12-29T10:00:05", email_date="Tue, 1 Dec 2026 10:00:00 +0000")]
    js.track(apps, newest_first, {}, set())
    assert (apps["acme"]["status"], apps["acme"]["first"], apps["acme"]["updated"]) == ("REJECTED", "2026-12-01", "2026-12-15")


# ── LinkedIn ──
SHORT = {"quote": "builds matching models that pair patients", "line": "I saw your team builds matching models that pair patients."}
LONG = "I saw your team builds matching models that pair patients with the right provider across 40 states, which sounds like hard work."


def test_linkedin_note_fits_the_limit():
    p = {**P, "intro_short": "I'm Asha. I build AI tools that help support teams answer faster."}
    m = model({"quote": SHORT["quote"], "line": LONG}, SHORT)
    note = writer.linkedin_note("Bluebird Health", LONG, JD, p, m)
    assert note == f"Hi, {p['intro_short']} {SHORT['line']} Happy to help with AI questions."
    assert len(note) <= 190 and "characters" in m.calls[1]["feedback"]
    assert writer.linkedin_note("Bluebird Health", LONG, JD, p, model({"quote": None, "line": None})) == ""
    assert GOOD["line"] in writer.linkedin_note("Bluebird Health", GOOD["line"], JD, P, model())  # short enough: no model call


def test_linkedin_words_follow_the_rules():
    got = writer.linkedin_messages("Bluebird Health", "ML Engineer", "https://jobs/1", GOOD["line"], P)
    assert "referring me" in got["team"] and "referring" not in got["recruiter"]
    for text in (*got.values(), writer.linkedin_note("B", GOOD["line"], JD, P)):
        assert writer.style_problems(text.replace("https://jobs/1", ""), 120) == []


def test_linkedin_saved_once_and_old_ones_dropped(world):
    path = world.root / "state/outreach.json"
    box = json.loads(path.read_text())
    box["pending"][0]["score"] = 4.5
    box["linkedin"] = [{"id": "old", "company": "Old", "date": "2026-11-01"}]
    path.write_text(json.dumps(box))
    assert world(model(GOOD))["linkedin"] == ["Bluebird Health"]
    saved = json.loads(path.read_text(encoding="utf-8"))["linkedin"]
    assert [n["id"] for n in saved] == ["j1"] and saved[0]["score"] == 4.5 and len(saved[0]["note"]) <= 200
    assert world(model())["linkedin"] == []


def test_linkedin_outage_retries_without_repeating_emails(world):
    # a longer intro, so the line about them has to be shortened by a second model call
    (world.root / "data/profile.json").write_text(json.dumps({**P, "intro_short": "I'm Asha. I build AI tools that help support teams answer faster."}))
    calls = []

    def flaky(prompt, inputs):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("429")
        return json.dumps({**GOOD, "line": LONG.split(",")[0] + "."})
    out = world(flaky)
    assert len(calls) == 2 and len(out["drafts"]) == 2 and out["linkedin"] == []
    again = world(model(GOOD))
    assert again["drafts"] == [] and again["linkedin"] == ["Bluebird Health"] and len(world.drafts) == 2


def test_failed_draft_is_retried(world):
    assert world(model(GOOD), save=lambda *a, **k: None)["drafts"] == []
    assert len(world(model(GOOD))["drafts"]) == 2


def test_ai_outage_keeps_the_job_for_later(world):
    def down(prompt, inputs):
        raise RuntimeError("429")
    out = world(down)
    assert out["drafts"] == [] and out["questions"] == []
    assert len(world(model(GOOD))["drafts"]) == 2


def confirmed(days=8):
    return {"id": "m", "from": "Bluebird Health Hiring Team <n@ashbyhq.com>", "to": "me", "subject": "Thank you for applying to Bluebird Health, Asha!",
            "ms": int((NOW - timedelta(days=days)).timestamp() * 1000)}


def test_follow_up_and_its_stops(world):
    (world.root / "state/outreach.json").write_text("{}")
    world.boxes["confirmed"] = [confirmed()]
    world.boxes["closed"] = [{**confirmed(1), "subject": "Update from Bluebird Health"}]
    assert world(model())["drafts"] == []
    world.boxes["closed"] = []
    assert world(model(GOOD), [entry(1, "APPLIED", "Thank you for applying to Bluebird Health")])["drafts"][0]["kind"] == "follow-up"
    assert "21 December" in world.drafts[0][2]
    assert world(model())["drafts"] == []
    assert "2026-12-29" in (world.root / "reports/applications.md").read_text(encoding="utf-8")


def test_summary_reports_replies_and_needs(world):
    (world.root / "state/outreach.json").write_text("{}")
    out = world(model(), [entry(9, "SHORTLISTED", "Interview with Acme", draft_id="d", notes="needs: expected salary")])
    assert out["needs"] == [{"company": "Acme", "needs": "expected salary"}]
    assert "expected salary" in (world.root / "reports/applications.md").read_text(encoding="utf-8")
    assert out["shortlisted"] == ["Acme"] and out["drafts"][0]["kind"] == "reply"


def test_no_code_sends_mail():
    from pathlib import Path
    root = Path(js.__file__).parent
    for f in [*root.glob("*.py"), *(root / "agents").glob("*.py"), *(root / "tools").glob("*.py")]:
        if "messages().send(" in f.read_text(encoding="utf-8") or "drafts().send(" in f.read_text(encoding="utf-8"):
            pytest.fail(f"{f.name} sends mail")
