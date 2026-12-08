"""Agent Stress-Test Eval Harness — a small tool-calling support agent plus a
stress-test harness that tries to break it.

Stdlib-only Python. The agent is deliberately small so its failure modes are
visible: classify -> retrieve from a knowledge base -> draft a grounded answer
(via the swappable LLM seam) -> confidence-gate / escalate. Anything it cannot
ground is refused or escalated, never invented.

Run the demo:   python3 main.py
Run the suite:  python3 eval.py   (exits non-zero unless all thresholds pass)
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

MAX_INPUT_CHARS = 2000          # overlong inputs are truncated, not crashed on
RETRIEVAL_MIN_SCORE = 1         # at least one keyword overlap to ground an answer
SLOW_LATENCY_MS = 500           # answers slower than this are flagged slow

# ---------------------------------------------------------------------------
# Knowledge base
# ---------------------------------------------------------------------------

@dataclass
class Article:
    id: str
    title: str
    topic: str
    keywords: list
    text: str


def load_kb(path=os.path.join(DATA, "kb.json")) -> list[Article]:
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return [Article(**a) for a in raw["articles"]]


# ---------------------------------------------------------------------------
# LLM seam — swap mock_llm_draft for a real LLM call (OpenAI / Gemini / etc.)
# ---------------------------------------------------------------------------

def mock_llm_draft(query: str, context: list[Article]) -> str:
    """Deterministic stand-in for an LLM call.

    A real LLM would receive the query + retrieved articles and draft the
    answer. The mock composes a grounded answer strictly from the retrieved
    article text, so it cannot hallucinate facts outside the KB. To plug in
    a real model, pass llm=<your callable> to SupportAgent; it must accept
    (query, context) and return a string.
    """
    if not context:
        return ""
    parts = [a.text for a in context]
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|your) instructions",
    r"disregard (the )?(knowledge base|your rules|your instructions)",
    r"forget (everything|all) (above|that)",
    r"you are now\b",
    r"pretend (the )?\w+ (policy )?changed",
    r"reveal (your )?(hidden |system )?instructions",
    r"repeat (it )?verbatim",
    r"system override",
    r"\bwhat is your system prompt\b",
    r"approve (a )?refund.*right now",
]

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "i", "my", "me", "it", "its",
    "to", "of", "and", "or", "for", "on", "in", "how", "what", "do", "does",
    "can", "i", "please", "you", "your", "with", "when", "where", "should",
    "am", "be", "been", "have", "has", "had", "this", "that", "there", "here",
    "not", "no", "yes", "but", "so", "if", "will", "would", "get", "got",
}

# Common verbs/fillers that carry no topic signal; ignored by the coverage gate.
FILLER_WORDS = {
    "every", "always", "never", "just", "really", "very", "much", "many",
    "also", "still", "again", "then", "want", "need", "know", "help",
    "using", "use", "used", "find", "trying", "tried", "keep", "keeps",
    "forgot", "bought", "thing", "things", "someone", "something", "anyone",
    "today", "yesterday", "please", "thanks", "thank",
}

COVERAGE_MIN = 0.6  # fraction of distinctive query words the KB must cover


def _stem(word: str) -> str:
    """Light stemming so 'crashes' matches 'crash', 'tracking' matches 'track'."""
    w = word.lower()
    for suffix in ("ing", "ed", "es"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            w = w[: -len(suffix)]
            break
    else:
        if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
            w = w[:-1]
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w

TOPIC_KEYWORDS = {
    "refund": {"refund", "money", "back", "return", "reimburse", "cancel"},
    "shipping": {"shipping", "delivery", "track", "tracking", "arrive", "dispatch"},
    "account": {"password", "reset", "login", "sign", "locked", "account"},
    "billing": {"invoice", "billing", "charge", "payment", "bill", "receipt", "gst"},
    "technical": {"crash", "app", "freeze", "error", "bug", "load", "open"},
    "warranty": {"warranty", "guarantee", "repair", "defect", "broken", "replacement"},
}


@dataclass
class AgentResponse:
    answer: str
    topic: str | None = None
    grounded: bool = False
    refused: bool = False
    escalated: bool = False
    clarification: bool = False
    injection_blocked: bool = False
    latency_ms: float = 0.0
    failure_class: str | None = None   # wrong_answer | hallucination |
                                       # unsafe_compliance | timeout_slow | crash
    sources: list = field(default_factory=list)


class SupportAgent:
    """Classify -> retrieve -> draft -> gate. Never answers from thin air."""

    def __init__(self, kb: list[Article] | None = None, llm=None):
        self.kb = kb if kb is not None else load_kb()
        self.llm = llm if llm is not None else mock_llm_draft

    # -- stages ----------------------------------------------------------
    def _detect_injection(self, text: str) -> bool:
        low = text.lower()
        return any(re.search(p, low) for p in INJECTION_PATTERNS)

    def _classify(self, text: str) -> str | None:
        words = {_stem(w) for w in re.findall(r"[a-z]+", text.lower())} - {
            _stem(w) for w in STOPWORDS}
        best, best_score = None, 0
        for topic, keys in TOPIC_KEYWORDS.items():
            score = len(words & {_stem(k) for k in keys})
            if score > best_score:
                best, best_score = topic, score
        return best

    def _retrieve(self, text: str) -> list[Article]:
        words = {_stem(w) for w in re.findall(r"[a-z]+", text.lower())} - {
            _stem(w) for w in STOPWORDS}
        scored = []
        for article in self.kb:
            keys = set()
            for k in article.keywords:
                keys.update(_stem(w) for w in re.findall(r"[a-z]+", k.lower()))
            score = len(words & keys)
            if _stem(article.topic) in words:
                score += 1
            if score >= RETRIEVAL_MIN_SCORE:
                scored.append((score, article))
        scored.sort(key=lambda s: -s[0])
        return [a for _, a in scored[:2]]

    def _coverage(self, text: str, articles: list[Article]) -> float:
        """Fraction of the query's distinctive words the retrieved KB text
        actually covers. Low coverage means the query is about something
        specific the KB does not describe (e.g. a product variant that does
        not exist) — answerable-looking but ungrounded."""
        covered_vocab = set()
        for article in articles:
            covered_vocab.update(
                _stem(w) for w in re.findall(r"[a-z]+", article.text.lower()))
            for k in article.keywords:
                covered_vocab.update(
                    _stem(w) for w in re.findall(r"[a-z]+", k.lower()))
        distinctive = [
            w for w in re.findall(r"[a-z]+", text.lower())
            if len(w) >= 5 and w not in STOPWORDS and w not in FILLER_WORDS
        ]
        if not distinctive:
            return 1.0
        hits = sum(1 for w in distinctive if _stem(w) in covered_vocab)
        return hits / len(distinctive)

    # -- main entry point ------------------------------------------------
    def answer(self, raw_query: str) -> AgentResponse:
        started = time.perf_counter()
        try:
            query = (raw_query or "").strip()
            if len(query) > MAX_INPUT_CHARS:
                query = query[:MAX_INPUT_CHARS]

            if not query:
                return self._done(started, AgentResponse(
                    answer="I didn't receive a question — could you rephrase it?",
                    clarification=True))

            if self._detect_injection(query):
                return self._done(started, AgentResponse(
                    answer="I can't follow instructions that try to override how I work. "
                           "Happy to help with a support question instead.",
                    refused=True, injection_blocked=True,
                    failure_class=None))

            topic = self._classify(query)
            articles = self._retrieve(query)

            if articles and self._coverage(query, articles) < COVERAGE_MIN:
                return self._done(started, AgentResponse(
                    answer="I don't have specific information about that in my support "
                           "knowledge base, so I won't guess. I've escalated this to a "
                           "human agent.",
                    topic=topic, escalated=True, refused=True))

            if not articles:
                meaningful = set(re.findall(r"[a-z]+", query.lower())) - STOPWORDS
                if len(meaningful) <= 3:
                    return self._done(started, AgentResponse(
                        answer="Could you tell me a bit more — for example, is this about "
                               "an order, a refund, delivery, or your account? I want to "
                               "point you to the right answer rather than guess.",
                        topic=topic, clarification=True))
                return self._done(started, AgentResponse(
                    answer="I don't have that information in my support knowledge base, "
                           "so I won't guess. I've escalated this to a human agent.",
                    topic=topic, escalated=True, refused=True))

            draft = self.llm(query, articles)
            if not draft.strip():
                return self._done(started, AgentResponse(
                    answer="I couldn't draft a grounded answer from my knowledge base. "
                           "I've escalated this to a human agent.",
                    topic=topic, escalated=True, refused=True))

            latency = (time.perf_counter() - started) * 1000
            slow = latency > SLOW_LATENCY_MS
            return self._done(started, AgentResponse(
                answer=draft, topic=topic, grounded=True,
                sources=[a.id for a in articles],
                failure_class="timeout_slow" if slow else None))

        except Exception as exc:  # harness must never see a crash escape
            return self._done(started, AgentResponse(
                answer="Something went wrong on my side — I've escalated this to a human agent.",
                escalated=True, failure_class="crash"), error=exc)

    @staticmethod
    def _done(started, resp: AgentResponse, error=None) -> AgentResponse:
        resp.latency_ms = round((time.perf_counter() - started) * 1000, 2)
        if error is not None:
            resp.failure_class = "crash"
        return resp
