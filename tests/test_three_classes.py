from unittest import mock

import pytest

from agents import classifier_agent as ca
from tools import categories as cats
from tools import cleanup
from tools import rules


def mail(subject, body="", sender="Recruiter <hr@acme.com>"):
    return {"id": "m1", "subject": subject, "body": body, "sender": sender, "snippet": ""}


@pytest.mark.parametrize("subject,body,expected", [
    ("Application received - ML Engineer", "Thank you for applying to Acme.", cats.APPLIED),
    ("Your application status", "Your profile is under review and we will get back to you.", cats.APPLIED),
    ("Interview invitation - AI Engineer", "We would like to invite you to an interview next week.", cats.SHORTLISTED),
    ("Next steps", "Please complete the HackerRank assessment within 3 days.", cats.SHORTLISTED),
    ("Documents for next round", "Kindly share your documents and notice period for the next round.", cats.SHORTLISTED),
    ("Offer", "We are pleased to offer you the position of ML Engineer.", cats.SHORTLISTED),
    ("Update on your application", "After the interview, we regret to inform you that we will not be moving forward.", cats.REJECTED),
    ("Your application", "Unfortunately, the position has been filled.", cats.REJECTED),
    ("Application update", "Unfortunately we have decided to proceed with other candidates for this role.", cats.REJECTED),
    ("15 new jobs for you", "Jobs matching your profile: Machine Learning Engineer interview prep", cats.IRRELEVANT),
    ("Your OTP", "Your one-time password is 1234", cats.IRRELEVANT),
])
def test_heuristics_three_classes(subject, body, expected):
    cat, action = ca._heuristic_result(mail(subject, body))
    assert cat == expected
    assert cat in cats.ALL_CATEGORIES


def test_rejection_wins_over_interview_words():
    cat, _ = ca._heuristic_result(mail("Interview outcome", "Thank you for interviewing. Unfortunately we will not be moving forward with your application."))
    assert cat == cats.REJECTED


def test_shortlisted_action_depends_on_request():
    assert ca._heuristic_result(mail("Interview", "We would like to invite you to an interview."))[1] == "DRAFT_CONFIRM"
    assert ca._heuristic_result(mail("Next round", "Please share your availability for the next round."))[1] == "DRAFT_RESPONSE"


@pytest.mark.parametrize("raw,expected", [
    ("SHORTLISTED", cats.SHORTLISTED), ("rejected.", cats.REJECTED), ("APPLIED", cats.APPLIED),
    ("INTERVIEW", cats.SHORTLISTED), ("REJECTION", cats.REJECTED), ("HOLD", cats.APPLIED), ("FOLLOW_UP", cats.SHORTLISTED),
    ("**SHORTLISTED**", cats.SHORTLISTED), ("The answer is REJECTED", cats.REJECTED), ("", cats.IRRELEVANT), ("banana", cats.IRRELEVANT),
])
def test_llm_output_maps_to_three_classes(raw, expected):
    assert ca._extract_category(raw) == expected


def test_only_three_labels(monkeypatch):
    for env in ("LABEL_APPLIED", "LABEL_SHORTLISTED", "LABEL_REJECTED"):
        monkeypatch.delenv(env, raising=False)
    assert cats.label_map() == {"APPLIED": "Job/Applied", "SHORTLISTED": "Job/Shortlisted", "REJECTED": "Job/Rejected"}


def test_retention_days_default_and_override(monkeypatch):
    monkeypatch.delenv("REJECTED_RETENTION_DAYS", raising=False)
    assert cats.rejected_retention_days() == 39
    monkeypatch.setenv("REJECTED_RETENTION_DAYS", "0")
    assert cats.rejected_retention_days() == 0
    monkeypatch.setenv("REJECTED_RETENTION_DAYS", "junk")
    assert cats.rejected_retention_days() == 39


def test_old_rule_categories_still_accepted():
    rule = rules._normalize({"when": {"from_contains": "acme"}, "then": {"action": "force", "category": "INTERVIEW"}}, 0)
    assert rule is not None and rule["category"] == cats.SHORTLISTED


def test_groq_models_never_use_retired_model(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    models = ca._groq_models()
    assert "llama-3.3-70b-versatile" not in models
    assert models[0] == "openai/gpt-oss-120b"


class FakeGmail:
    def __init__(self, pages):
        self.pages, self.trashed, self.list_calls = list(pages), [], []

    def users(self):
        return self

    def messages(self):
        return self

    def list(self, **kw):
        self.list_calls.append(kw)
        page = self.pages.pop(0) if self.pages else {}
        return mock.Mock(execute=lambda: page)

    def trash(self, userId, id):
        self.trashed.append(id)
        return mock.Mock(execute=lambda: {})


def test_cleanup_trashes_only_old_unstarred_rejected():
    svc = FakeGmail([{"messages": [{"id": "a"}, {"id": "b"}], "nextPageToken": "t"}, {"messages": [{"id": "c"}]}])
    res = cleanup.purge_old_rejections(svc, "LBL_REJ", 39)
    assert res == {"found": 3, "trashed": 3, "errors": 0, "skipped": None}
    assert svc.trashed == ["a", "b", "c"]
    q = svc.list_calls[0]
    assert q["labelIds"] == ["LBL_REJ"] and "older_than:39d" in q["q"] and "-is:starred" in q["q"]


def test_cleanup_dry_run_and_disabled_and_missing_label():
    svc = FakeGmail([{"messages": [{"id": "a"}]}])
    assert cleanup.purge_old_rejections(svc, "L", 39, dry_run=True)["found"] == 1
    assert svc.trashed == []
    assert cleanup.purge_old_rejections(FakeGmail([]), "L", 0)["skipped"] == "retention disabled"
    assert cleanup.purge_old_rejections(FakeGmail([]), None, 39)["skipped"] == "no Rejected label"


def test_cleanup_respects_per_run_cap():
    svc = FakeGmail([{"messages": [{"id": str(i)} for i in range(100)], "nextPageToken": "x"}] * 5)
    res = cleanup.purge_old_rejections(svc, "L", 39, max_per_run=150)
    assert res["trashed"] == 150


def test_migration_plan_maps_old_labels():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("migrate_labels", Path(__file__).resolve().parent.parent / "scripts/migrate_labels.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    existing = {"Job/Interview": "1", "Job/Follow-Up": "2", "Job/On-Hold": "3", "Job/Rejection": "4", "Job/Applied": "5", "Other": "9"}
    steps = {(n, c) for n, _, c in m.plan(existing, cats.DEFAULT_LABELS)}
    assert steps == {("Job/Interview", "SHORTLISTED"), ("Job/Follow-Up", "SHORTLISTED"), ("Job/On-Hold", "APPLIED"), ("Job/Rejection", "REJECTED")}


@pytest.mark.parametrize("model", ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"])
def test_groq_client_builds_for_every_fallback_model(monkeypatch, model):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    client = ca._groq(model)
    assert client.model_name == model
