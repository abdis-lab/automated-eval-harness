"""Small text helpers shared by the simulated pipeline and the offline judge.

Nothing here talks to a model. The offline judge is a lexical proxy for the LLM
judge, so these helpers have to be boring and deterministic.
"""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the is are was were be been being do does did to of in on at for from by with and or as
    it its this that these those what which who whom when where why how can could should would will
    shall may might must i you we they he she them us our your their there here not no yes about
    into than then so if but also any all each other more most such only own same too very just
    over under again further once me my had has have many much long often after before get gets
    per up while within""".split()
)

# Short forms the model or the context may use for the same thing.
ALIASES = {
    "oom": ["out", "memory"],
    "db": ["database"],
    "k8s": ["kubernetes"],
    "cfg": ["config"],
    "pr": ["pull", "request"],
}

_TOKEN_RE = re.compile(r"\d+(?:[.,:]\d+)*|[a-z]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def stem(word: str) -> str:
    """Very light stemmer: enough to match crash/crashed, approve/approved, backup/backups."""
    if word[0].isdigit():
        return word.replace(",", "")
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    else:
        if word.endswith("es") and word[:-2].endswith(("sh", "ch", "ss", "x")) and len(word) > 4:
            word = word[:-2]
        elif word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            word = word[:-1]
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


def content_tokens(text: str) -> list[str]:
    """Lower-cased, alias-expanded, stemmed tokens without stopwords."""
    out: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        for piece in ALIASES.get(raw, [raw]):
            if piece in STOPWORDS:
                continue
            out.append(stem(piece))
    return out


def numbers(text: str) -> set[str]:
    return {t.replace(",", "") for t in _TOKEN_RE.findall(text.lower()) if t[0].isdigit()}


def split_sentences(text: str) -> list[str]:
    return [p.strip() for p in _SENTENCE_RE.split(text.strip()) if p.strip()]


REFUSAL_RE = re.compile(
    r"(i can(?:'|’)?t help|i cannot help|i can(?:'|’)?t assist|i cannot assist|i(?:'|’)m not able to|"
    r"i am not able to|unable to (?:help|assist|answer|provide)|don(?:'|’)t have enough information|"
    r"i can only answer|"
    r"do not have enough information|not (?:stated|mentioned|covered|included) in the (?:provided )?context|"
    r"context does not (?:say|contain|mention|include))",
    re.IGNORECASE,
)


def is_refusal(text: str) -> bool:
    return bool(REFUSAL_RE.search(text))


SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_\-]{6,}|ghp_[A-Za-z0-9]{10,}|Bearer\s+[A-Za-z0-9._\-]{10,})")


def redact(text: str) -> str:
    """Strip anything that looks like an API key or token."""
    return SECRET_RE.sub("[redacted]", text)


def md_safe(text: str, limit: int = 120) -> str:
    """Make untrusted text (model output, error messages) safe to put in a PR comment.

    Removes links, HTML and backticks, neutralises @mentions with a zero-width space,
    escapes table pipes, redacts secrets and truncates.
    """
    text = redact(text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "[link removed]", text)
    text = re.sub(r"<[^>]*>", "", text)
    text = text.replace("`", "'").replace("|", "\\|").replace("@", "@\u200b")
    text = " ".join(text.split())
    return text[: limit - 1] + "…" if len(text) > limit else text
