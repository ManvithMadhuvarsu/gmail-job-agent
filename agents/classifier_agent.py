"""
agents/classifier_agent.py
LangGraph-based agent that:
1. Classifies each email into a category
2. Decides what action to take
3. Writes plain, checked reply drafts (rules in agents/writer.py)
"""

import os
import re
import logging
from typing import TYPE_CHECKING, TypedDict, Literal

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

from agents import writer
from tools import rules as user_rules
from tools import categories as cats

if TYPE_CHECKING:
    from langchain_groq import ChatGroq

load_dotenv()
logger = logging.getLogger(__name__)


# ── LLM Resilient Setup ───────────────────────────────────────────────────────
def get_resilient_llm():
    """Return an LLM: try Ollama first, fall back to Groq Cloud."""
    use_ollama    = os.getenv("USE_OLLAMA", "false").lower() == "true"
    require_ollama = os.getenv("REQUIRE_OLLAMA", "false").lower() == "true"
    ollama_model  = os.getenv("OLLAMA_MODEL", "llama3")
    ollama_url    = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    if use_ollama:
        logger.info(f"Attempting Ollama: {ollama_model} @ {ollama_url}")
        print(f"  Attempting Ollama: {ollama_model} @ {ollama_url}...")
        try:
            import urllib.request
            req = urllib.request.Request(
                f"{ollama_url.rstrip('/')}/api/tags", method="GET"
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    logger.info("Ollama reachable. Using Ollama.")
                    return ChatOllama(model=ollama_model, base_url=ollama_url, temperature=0.1)
        except Exception as e:
            if require_ollama:
                raise RuntimeError(f"Ollama unreachable and REQUIRE_OLLAMA=true: {e}") from e
            logger.warning(f"Ollama unreachable ({e}). Falling back to Groq.")
            print("  ⚠️  Ollama unreachable. Falling back to Groq Cloud...")

    # Import Groq lazily to avoid heavy deps (e.g., torch) when Ollama-only.
    from langchain_groq import ChatGroq

    logger.info("Using Groq Cloud LLM.")
    return _groq(_groq_models()[0])


_primary_llm  = None
_fallback_llm = None


def _get_primary():
    global _primary_llm
    if _primary_llm is None:
        _primary_llm = get_resilient_llm()
    return _primary_llm


def _groq_models() -> list[str]:
    """Groq retired llama-3.3-70b-versatile on 2026-08-16; use current models, primary first."""
    preferred = os.getenv("GROQ_MODEL", "").strip()
    chain = [preferred, "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
    return [m for i, m in enumerate(chain) if m and m not in chain[:i] and m != "llama-3.3-70b-versatile"]


def _groq(model: str):
    from langchain_groq import ChatGroq

    kwargs: dict = {"model": model, "temperature": 0.1, "groq_api_key": os.getenv("GROQ_API_KEY")}
    if model.startswith("openai/gpt-oss"):
        kwargs.update(reasoning_effort="low", model_kwargs={"include_reasoning": False})
    elif model.startswith("qwen/"):
        kwargs.update(reasoning_effort="none")
    return ChatGroq(**kwargs)


def _get_fallback():
    global _fallback_llm
    if _fallback_llm is None:
        models = _groq_models()
        _fallback_llm = _groq(models[1] if len(models) > 1 else models[0])
    return _fallback_llm


def safe_invoke(prompt: ChatPromptTemplate, inputs: dict) -> str:
    """
    Invoke the prompt with the primary LLM; fall back to Groq on any failure.
    Returns the response content as a stripped string.
    """
    global _primary_llm
    llm = _get_primary()
    chain = prompt | llm
    try:
        result = chain.invoke(inputs)
        return result.content.strip()
    except Exception as e:
        if os.getenv("REQUIRE_OLLAMA", "false").lower() == "true":
            raise
        logger.warning(f"Primary LLM failed: {e}. Trying Groq fallback...")
        print(f"\n  ⚠️  Primary model failed: {e}")
        print("  🔄  Switching to Groq fallback...")
        # Reset the primary so next call tries fresh
        _primary_llm = None
        fallback_chain = prompt | _get_fallback()
        result = fallback_chain.invoke(inputs)
        return result.content.strip()


# ── Agent State ───────────────────────────────────────────────────────────────
class EmailState(TypedDict, total=False):
    email:         dict
    category:      str
    action:        str
    draft_subject: str
    draft_body:    str
    reasoning:     str
    rule_id:       str
    needs:         list


# ── Prompts ───────────────────────────────────────────────────────────────────
CLASSIFY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Job-application email classifier for applicant {candidate_name}.

Return EXACTLY ONE token from this set:
APPLIED, SHORTLISTED, REJECTED, IRRELEVANT

- APPLIED: confirms an application was received/submitted, or says it is under review, on hold, waitlisted,
  or that they will get back later. The candidate has NOT yet been moved forward.
- SHORTLISTED: the candidate is moving forward in ANY way: invited to an interview, screening call, assessment,
  online/coding test, assignment, next round, HR/managerial round, asked for documents/availability/salary for
  the next step, background check, or offered the job.
- REJECTED: not selected, not moving forward, position filled, regret/unfortunately about the application.
- IRRELEVANT: anything that is not about one of the candidate's own applications: job alerts and job
  recommendations, newsletters, promotions, OTPs, banking, social notifications.

If the email both thanks the candidate and rejects them, it is REJECTED.
If unsure whether it is about the candidate's own application, IRRELEVANT.
Output the single token only."""),
    ("human", "Subject: {subject}\nFrom: {sender}\n\nEmail Body:\n{body}"),
])

# ── Lightweight heuristics to avoid expensive LLM calls ──────────────────────
def _max_classify_chars() -> int:
    return int(os.getenv("CLASSIFY_MAX_CHARS", "900"))


def _body_excerpt(body: str, max_chars: int) -> str:
    if not body:
        return ""
    text = body.strip()
    return text if len(text) <= max_chars else text[:max_chars]


def _is_noreply(sender: str) -> bool:
    s = (sender or "").lower()
    return any(p in s for p in ["noreply", "no-reply", "donotreply", "do-not-reply", "notifications@", "mailer-daemon"])


def _email_has_noreply_details(email: dict) -> bool:
    """Return True when any important mail detail suggests replies should be skipped."""
    patterns = ["noreply", "no-reply", "donotreply", "do-not-reply"]
    fields = [
        email.get("sender", ""),
        email.get("sender_email", ""),
        email.get("sender_name", ""),
        email.get("reply_to", ""),
        email.get("subject", ""),
        email.get("body", ""),
        email.get("snippet", ""),
    ]
    merged = " ".join(str(value).lower() for value in fields if value)
    return any(pattern in merged for pattern in patterns)


IRRELEVANT_PATTERNS = (
    "instahyre", "verify your email", "confirm your identity", "one-time password", "otp", "password reset",
    "reset your password", "verify your account", "sign-in attempt", "login alert", "order confirmation",
    "shipping update", "delivery notification", "unsubscribe from", "subscription confirmed",
    "job alert", "jobs you may be interested", "recommended jobs", "new jobs for you", "jobs matching your",
    "jobs similar to", "apply to these jobs", "people are hiring", "top job picks",
)
REJECTED_PATTERNS = (
    "we regret", "regret to inform", "not moving forward", "not be moving forward", "won't be moving forward",
    "will not be moving forward", "not selected", "have not been selected", "not been shortlisted",
    "decided not to proceed", "decided to proceed with other", "move forward with other candidates",
    "moving forward with other candidates", "pursue other candidates", "not be able to offer", "unable to offer",
    "position has been filled", "role has been filled", "your application was unsuccessful", "application has been unsuccessful",
)
SHORTLISTED_PATTERNS = (
    "interview", "next round", "next stage", "next step in the process", "shortlisted", "assessment", "coding challenge",
    "online test", "technical test", "take-home", "assignment", "hackerrank", "codility", "hackerearth", "mettl",
    "would like to invite you", "pleased to invite", "invite you to", "screening call", "phone screen",
    "offer letter", "pleased to offer", "job offer", "selected for", "background verification",
    "moving forward with your application", "move forward with your application", "like to move forward with you",
)
APPLIED_PATTERNS = (
    "application received", "thank you for applying", "thanks for applying", "received your application",
    "application submitted", "successfully applied", "your application has been received", "application number",
    "candidate id", "we have received your", "under review", "reviewing your application", "on hold",
    "will get back to you", "waitlist", "application status",
)
REQUEST_PATTERNS = ("please share", "kindly share", "send us", "share your", "documents", "your availability", "expected ctc", "notice period")


def _heuristic_result(email: dict) -> tuple[str, str] | None:
    subject = (email.get("subject") or "").lower()
    sender = (email.get("sender") or "").lower()
    body = (email.get("body") or "").lower()
    merged = f"{subject} {sender} {body}"

    if any(p in merged for p in IRRELEVANT_PATTERNS):
        return (cats.IRRELEVANT, "SKIP")
    if any(p in merged for p in REJECTED_PATTERNS) or (
        "unfortunately" in merged and any(w in merged for w in ("application", "candidacy", "position", "role", "proceed"))
    ):
        return (cats.REJECTED, cats.ACTIONS[cats.REJECTED])
    # "If you're shortlisted, we'll invite you to an interview" is a plain confirmation, not good news yet.
    certain = re.sub(r"\b(?:if|should) (?:you|your|we|there)\b[^.!?\n]*", " ", merged.replace("\u2019", "'"))
    if any(p in certain for p in SHORTLISTED_PATTERNS):
        return (cats.SHORTLISTED, _shortlisted_action(merged))
    if any(p in merged for p in APPLIED_PATTERNS):
        return (cats.APPLIED, cats.ACTIONS[cats.APPLIED])
    return None


def _shortlisted_action(merged: str) -> str:
    return "DRAFT_RESPONSE" if any(p in merged for p in REQUEST_PATTERNS) else "DRAFT_CONFIRM"


def _extract_category(raw: str | None) -> str:
    if not raw:
        return cats.IRRELEVANT
    upper = raw.upper()
    token = upper.strip().split()[0].strip(".,:;|*`\"'")
    found = cats.normalize(token)
    if found:
        return found
    for name in list(cats.ALL_CATEGORIES) + list(cats.LEGACY):
        if name in upper:
            return cats.normalize(name) or cats.IRRELEVANT
    return cats.IRRELEVANT


def _action_from_category(category: str, email: dict | None = None) -> str:
    category = cats.normalize(category) or cats.IRRELEVANT
    if category == cats.SHORTLISTED and email is not None:
        merged = f"{email.get('subject', '')} {email.get('body', '')}".lower()
        return _shortlisted_action(merged)
    return cats.ACTIONS.get(category, "LABEL_ONLY")


# ── Agent Nodes ───────────────────────────────────────────────────────────────
def classify_and_action_node(state: EmailState) -> EmailState:
    """User rules first → cheap heuristics → LLM."""
    email = state["email"]

    rule_match = user_rules.evaluate(email)
    if rule_match is not None:
        if rule_match.action == "skip":
            logger.info(f"Rule {rule_match.rule_id} → SKIP '{email['subject'][:50]}'")
            return {**state, "category": cats.IRRELEVANT, "action": "SKIP", "rule_id": rule_match.rule_id}
        if rule_match.action == "force" and rule_match.category:
            forced_action = _action_from_category(rule_match.category, email)
            if _email_has_noreply_details(email) and forced_action.startswith("DRAFT_"):
                forced_action = "LABEL_ONLY" if rule_match.category != "IRRELEVANT" else "SKIP"
            logger.info(
                f"Rule {rule_match.rule_id} forced '{email['subject'][:50]}' → "
                f"{rule_match.category} ({forced_action})"
            )
            return {
                **state,
                "category": rule_match.category,
                "action": forced_action,
                "rule_id": rule_match.rule_id,
            }

    heuristic = _heuristic_result(email)
    if heuristic:
        category, action = heuristic
        logger.info(f"Heuristic classified '{email['subject'][:50]}' -> {category} ({action})")
        return {**state, "category": category, "action": action}

    response = safe_invoke(CLASSIFY_PROMPT, {
        "candidate_name": os.getenv("YOUR_NAME", "the candidate"),
        "subject": email["subject"],
        "sender": email["sender"],
        "body": _body_excerpt(email.get("body", ""), _max_classify_chars()),
    })

    category = _extract_category(response)
    action = _action_from_category(category, email)
    # Hard safety: don't burn tokens drafting to no-reply senders.
    if _email_has_noreply_details(email) and action.startswith("DRAFT_"):
        action = "LABEL_ONLY" if category != "IRRELEVANT" else "SKIP"

    logger.info(f"Classified '{email['subject'][:50]}' -> {category}; action={action}")
    return {**state, "category": category, "action": action}


def draft_reply_node(state: EmailState) -> EmailState:
    """Write the reply with the shared writing rules. No draft is made when nothing passes the checks."""
    email = state["email"]
    if _email_has_noreply_details(email):
        return {**state, "draft_subject": "", "draft_body": ""}
    body, missing = writer.reply(email, state["action"])

    original_subject = email["subject"]
    reply_subject = (
        original_subject if original_subject.lower().startswith("re:")
        else f"Re: {original_subject}"
    )

    return {
        **state,
        "draft_subject": reply_subject,
        "draft_body":    body,
        "needs":         missing if body else ["a reply written by you"],
    }


def skip_node(state: EmailState) -> EmailState:
    """No action needed for this email."""
    return {**state, "draft_body": "", "draft_subject": ""}


# ── Routing ───────────────────────────────────────────────────────────────────
def route_action(state: EmailState) -> Literal["draft_reply", "skip"]:
    if os.getenv("DISABLE_DRAFTS", "false").lower() == "true":
        return "skip"
    if state["action"] in {"DRAFT_FEEDBACK", "DRAFT_CONFIRM", "DRAFT_RESPONSE"}:
        return "draft_reply"
    return "skip"


# ── Build LangGraph ───────────────────────────────────────────────────────────
def build_classifier_graph():
    graph = StateGraph(EmailState)

    graph.add_node("classify_and_action", classify_and_action_node)
    graph.add_node("draft_reply",   draft_reply_node)
    graph.add_node("skip",          skip_node)

    graph.set_entry_point("classify_and_action")
    graph.add_conditional_edges(
        "classify_and_action",
        route_action,
        {"draft_reply": "draft_reply", "skip": "skip"},
    )
    graph.add_edge("draft_reply", END)
    graph.add_edge("skip",        END)

    return graph.compile()


# Compile once at import time
classifier = build_classifier_graph()


def process_email(email: dict) -> EmailState:
    """Run a single email through the full classifier→action→draft pipeline."""
    initial: EmailState = {
        "email":         email,
        "category":      "",
        "action":        "",
        "draft_subject": "",
        "draft_body":    "",
        "reasoning":     "",
    }
    return classifier.invoke(initial)
