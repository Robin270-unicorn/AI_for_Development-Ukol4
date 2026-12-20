"""Deterministic text helpers: citations, sentences, word counts, slugs.

Everything that can be checked without a model is checked here, so the agents'
output is never trusted for citation ids, lengths or slug syntax.
"""

from __future__ import annotations

import re
import unicodedata

GROUP_CITE = re.compile(r"\[(S\d+(?:\s*[,;]\s*S\d+)+)\]")
CITE = re.compile(r"\[(S\d+)\]")
# One or more citations that follow sentence punctuation: "claim. [S1][S2]"
TRAILING_CITES = re.compile(r"([.!?])((?:\s*\[S\d+\])+)")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[\"'“(\[*_A-Z0-9])")
ABBREVIATIONS = ("U.S.", "U.K.", "e.g.", "i.e.", "etc.", "approx.", "vs.", "Dr.", "St.")
_DOT = "\u2024"  # placeholder for dots inside abbreviations


def normalize_citations(text: str) -> str:
    """Canonical form: one id per bracket, placed before the sentence's final punctuation."""
    text = GROUP_CITE.sub(
        lambda m: "".join(f"[{i.strip()}]" for i in re.split(r"[,;]", m.group(1))), text
    )
    text = re.sub(r"\]\s+\[S", "][S", text)
    text = TRAILING_CITES.sub(lambda m: " " + m.group(2).strip() + m.group(1), text)
    return re.sub(r"[ \t]+\[S", " [S", text)


def citation_ids(text: str) -> list[str]:
    return CITE.findall(text)


def split_sentences(body: str) -> list[str]:
    """Split Markdown prose into sentences, line by line, skipping headings."""
    sentences: list[str] = []
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        protected = line
        for abbr in ABBREVIATIONS:
            protected = protected.replace(abbr, abbr.replace(".", _DOT))
        for part in SENTENCE_BREAK.split(protected):
            part = part.replace(_DOT, ".").strip()
            if part:
                sentences.append(part)
    return sentences


def remove_sentences(body: str, sentences: list[str]) -> str:
    for sentence in sentences:
        body = body.replace(sentence, "", 1)
    body = re.sub(r"[ \t]{2,}", " ", body)
    body = re.sub(r"[ \t]+\n", "\n", body)
    lines = [ln for ln in body.splitlines() if ln.strip() not in {"-", "*"}]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def word_count(markdown: str) -> int:
    text = CITE.sub("", markdown)
    text = re.sub(r"^#+\s.*$", "", text, flags=re.MULTILINE)  # headings
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’-]*", text))


SMALL_WORDS = {"a", "an", "the", "and", "or", "but", "for", "of", "to", "in", "on", "at", "by",
               "with", "from", "as", "vs", "it", "its", "your", "how", "is", "are"}
SLUG_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def slugify(text: str, max_len: int = 60, drop_small_words: bool = False) -> str:
    text = re.sub(r"['’]", "", text)  # "beginner's" -> "beginners"
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    if drop_small_words:
        slug = "-".join(w for w in slug.split("-") if w not in SMALL_WORDS) or slug
    if len(slug) > max_len:
        slug = slug[:max_len].rsplit("-", 1)[0] or slug[:max_len]
    return slug.strip("-") or "post"


def title_case(text: str) -> str:
    """Headline case for an all-lowercase title; titles with any capitals are kept."""
    if text != text.lower():
        return text
    words = text.split()
    out = []
    for i, w in enumerate(words):
        after_colon = i > 0 and words[i - 1].endswith(":")
        if i == 0 or after_colon or w not in SMALL_WORDS:
            w = w[:1].upper() + w[1:]
        out.append(w)
    return " ".join(out)


def shorten_title(text: str, max_chars: int = 60) -> str:
    """Cut at a word boundary, then drop a dangling subtitle or trailing small words."""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    head, sep, _ = text.partition(":")
    if sep and 20 <= len(head.strip()) <= max_chars:
        return head.strip()
    words = text[: max_chars + 1].split(" ")[:-1] or [text[:max_chars]]
    while len(words) > 1 and words[-1].lower().strip(",;:-") in SMALL_WORDS:
        words.pop()
    return " ".join(words).rstrip(",;:- ")


def first_upper(text: str) -> str:
    text = " ".join(text.split())
    return text[:1].upper() + text[1:]


def truncate_words(text: str, max_chars: int) -> str:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    cut = text[: max_chars - 1].rsplit(" ", 1)[0].rstrip(",;:-")
    return cut + "…"


def to_footnotes(markdown: str, sources: list[dict]) -> str:
    """Turn [S#] markers into Markdown footnotes and append the source list."""
    by_id = {s["id"]: s for s in sources}
    cited: list[str] = []
    for sid in citation_ids(markdown):
        if sid in by_id and sid not in cited:
            cited.append(sid)
    body = CITE.sub(lambda m: f"[^{m.group(1)}]" if m.group(1) in by_id else "", markdown)
    if not cited:
        return body.strip() + "\n"
    lines = [body.strip(), "", "## Sources", ""]
    for sid in cited:
        s = by_id[sid]
        lines.append(f'[^{sid}]: *{s["doc_title"]}*, section "{s["heading"]}" (`{s.get("path", s["file"])}`)')
    return "\n".join(lines) + "\n"
