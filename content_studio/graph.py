"""The LangGraph pipeline: six agents, a fact-check loop and a human approval gate.

    researcher -> outliner -> writer -> fact_checker --passed--> editor -> seo -> human_approval -> publish
                                ^            |                     ^                   |
                                +--revise----+                     +----feedback-------+
                                             +--cap reached--> drop_unsupported --> editor

Every agent reads and writes one shared `StudioState`. Model output is never
trusted for anything that can be checked in code: source ids, removed
sentences, citation preservation, length, slug syntax.
"""

from __future__ import annotations

import json
import operator
import re
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .config import Settings
from .llm import Models
from .schemas import FactCheckReport, ResearchPlan, SeoMeta, outline_model
from .text import (
    SLUG_RE,
    citation_ids,
    first_upper,
    normalize_citations,
    remove_sentences,
    shorten_title,
    slugify,
    split_sentences,
    title_case,
    to_footnotes,
    truncate_words,
    word_count,
)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

# Used only with --inject-unsupported, to demonstrate that the fact-checker
# catches a fabricated claim and sends the draft back to the writer.
INJECTED_CLAIM = (
    "Independent studies show that this approach works for 100% of households "
    "within a single week [{sid}]."
)


class StudioState(TypedDict, total=False):
    # input
    topic: str
    brief: dict[str, Any]  # audience, target_words [min, max], tone
    inject_unsupported: bool
    # researcher
    queries: list[str]
    sources: list[dict[str, Any]]  # research corpus: {id, text, doc_title, heading, path, ...}
    # outliner
    outline: dict[str, Any]
    # writer
    draft_sections: list[dict[str, str]]  # {heading, body}
    draft: str
    revision: int  # writer revision passes completed (0 = first draft)
    # fact-checker
    fact_check: dict[str, Any]
    # every agent appends here; LangGraph merges the lists
    review_notes: Annotated[list[dict[str, Any]], operator.add]
    # editor / seo
    edited: str
    seo: dict[str, Any]
    # human gate / publish
    approval: dict[str, Any]
    approval_rounds: int
    final_post: str
    output_path: str
    status: str


def load_prompt(role: str) -> str:
    return (PROMPTS_DIR / f"{role}.md").read_text(encoding="utf-8").strip()


def _note(agent: str, kind: str, detail: str, **extra: Any) -> dict[str, Any]:
    return {"agent": agent, "kind": kind, "detail": detail, **extra}


def brief_text(state: StudioState) -> str:
    b = state.get("brief", {})
    lo, hi = b.get("target_words", [700, 1000])
    return (
        f"Topic: {state['topic']}\n"
        f"Audience: {b.get('audience', 'curious general readers')}\n"
        f"Tone: {b.get('tone', 'friendly, practical, plain English')}\n"
        f"Target length: {lo}-{hi} words for the whole post"
    )


def sources_text(sources: list[dict], ids: list[str] | None = None) -> str:
    chosen = [s for s in sources if ids is None or s["id"] in ids]
    return "\n\n".join(f"[{s['id']}] {s['doc_title']} — {s['heading']}\n{s['text']}" for s in chosen)


def assemble(title: str, sections: list[dict[str, str]]) -> str:
    parts = [f"# {title}"]
    for sec in sections:
        parts.append(f"## {sec['heading']}\n\n{sec['body']}".rstrip())
    return "\n\n".join(parts) + "\n"


def clean_markdown(text: str, keep_headings: bool) -> str:
    text = text.strip()
    fence = re.match(r"^```[a-zA-Z]*\n(.*)\n```$", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    lines = text.splitlines()
    if lines and re.match(r"^(here is|here's|sure)\b.*:\s*$", lines[0], flags=re.IGNORECASE):
        lines = lines[1:]
    if not keep_headings:
        lines = [ln for ln in lines if not ln.lstrip().startswith("#")]
    return normalize_citations("\n".join(lines).strip())


def build_graph(
    models: Models,
    search: Callable[[str, int], list[dict]],
    settings: Settings,
    output_dir: Path,
    corpus_label: str = "corpus",
    checkpointer: Any = None,
):
    """Wire the agents into a compiled LangGraph app.

    `search(query, k)` returns LangSmith-style documents from the RAG corpus.
    A checkpointer is required for the human approval interrupt.
    """

    # ------------------------------------------------------------- researcher
    def researcher(state: StudioState) -> dict:
        plan = models.structured(
            "researcher",
            ResearchPlan,
            load_prompt("researcher"),
            brief_text(state) + "\n\nWrite the search queries.",
        )
        queries: list[str] = []
        for q in [state["topic"], *plan.queries]:
            q = " ".join(q.split())
            if q and q.lower() not in {x.lower() for x in queries}:
                queries.append(q)

        best: dict[str, dict] = {}
        for q in queries:
            for doc in search(q, settings.top_k_per_query):
                meta = doc["metadata"]
                hit = best.get(meta["chunk_id"])
                if hit is None or meta["score"] > hit["score"]:
                    seen_by = hit["queries"] if hit else []
                    best[meta["chunk_id"]] = {**meta, "text": doc["page_content"], "queries": seen_by}
                best[meta["chunk_id"]]["queries"].append(q)
        if not best:
            raise RuntimeError("The corpus search returned no documents.")
        ranked = sorted(best.values(), key=lambda h: h["score"], reverse=True)[: settings.max_sources]
        sources = [
            {"id": f"S{i}", "path": f"{corpus_label}/{h['file']}", **h} for i, h in enumerate(ranked, start=1)
        ]
        return {
            "queries": queries,
            "sources": sources,
            "review_notes": [
                _note("researcher", "sources", f"{len(sources)} sources from {len(queries)} queries")
            ],
        }

    # --------------------------------------------------------------- outliner
    def outliner(state: StudioState) -> dict:
        sources = state["sources"]
        schema = outline_model([s["id"] for s in sources])
        outline = models.structured(
            "outliner",
            schema,
            load_prompt("outliner"),
            f"{brief_text(state)}\n\nSOURCES:\n\n{sources_text(sources)}\n\nWrite the outline.",
        ).model_dump()
        for sec in outline["sections"]:
            sec["heading"] = re.sub(r"^[#\d.\s]+", "", sec["heading"]).strip() or "Section"
            for claim in sec["key_claims"]:
                claim["source_ids"] = list(dict.fromkeys(claim["source_ids"]))
        return {"outline": outline}

    # ----------------------------------------------------------------- writer
    def _section_prompt(state: StudioState, idx: int, extra: str) -> str:
        outline = state["outline"]
        sections = outline["sections"]
        sec = sections[idx]
        lo, hi = state.get("brief", {}).get("target_words", [700, 1000])
        # Aim the first draft near the upper end: editing tends to shorten it.
        per_section = max(60, round((lo + 3 * hi) / 4 / len(sections)))
        ids = [i for c in sec["key_claims"] for i in c["source_ids"]]
        ids += citation_ids(extra)
        known = {s["id"] for s in state["sources"]}
        ids = [i for i in dict.fromkeys(ids) if i in known]
        claims = "\n".join(
            f"- {c['claim']} " + "".join(f"[{i}]" for i in c["source_ids"]) for c in sec["key_claims"]
        )
        overview = "\n".join(f"{n}. {s['heading']} — {s['purpose']}" for n, s in enumerate(sections, 1))
        return (
            f"{brief_text(state)}\n\nPOST TITLE: {outline['working_title']}\n"
            f"ANGLE: {outline['angle']}\n\nOUTLINE:\n{overview}\n\n"
            f"SECTION {idx + 1}: {sec['heading']}\nPurpose: {sec['purpose']}\n"
            f"Key claims to cover:\n{claims}\n"
            f"Target length for this section: about {per_section} words.\n\n"
            f"SOURCES:\n\n{sources_text(state['sources'], ids)}"
            f"{extra}"
        )

    def writer(state: StudioState) -> dict:
        outline = state["outline"]
        notes: list[dict] = []
        previous = state.get("draft_sections")
        if not previous:
            sections = []
            for idx, sec in enumerate(outline["sections"]):
                body = models.text(
                    "writer",
                    load_prompt("writer"),
                    _section_prompt(state, idx, "\n\nWrite the body of this section."),
                )
                sections.append({"heading": sec["heading"], "body": clean_markdown(body, keep_headings=False)})
            if state.get("inject_unsupported") and sections:
                sid = (citation_ids(sections[0]["body"]) or [state["sources"][0]["id"]])[0]
                claim = INJECTED_CLAIM.format(sid=sid)
                sections[0]["body"] = sections[0]["body"].rstrip() + " " + claim
                notes.append(_note("harness", "injected", "Fabricated claim injected for the demo", sentence=claim))
            revision = 0
        else:
            sections = [dict(s) for s in previous]
            flags_by_section: dict[int, list[dict]] = {}
            for flag in state["fact_check"]["flags"]:
                flags_by_section.setdefault(flag["section"], []).append(flag)
            for idx, flags in sorted(flags_by_section.items()):
                rejected = "\n".join(f'- "{f["sentence"]}" — {f["detail"]}' for f in flags)
                extra = (
                    f"\n\nCURRENT TEXT OF THE SECTION:\n{sections[idx]['body']}\n\n"
                    f"FACT-CHECKER NOTES (rejected sentences):\n{rejected}\n\n"
                    "Rewrite the body of this section so that no rejected sentence remains unsupported."
                )
                body = models.text("writer", load_prompt("writer"), _section_prompt(state, idx, extra))
                sections[idx]["body"] = clean_markdown(body, keep_headings=False)
            revision = state.get("revision", 0) + 1
            notes.append(
                _note("writer", "revised", f"Revision {revision}: rewrote {len(flags_by_section)} section(s)")
            )
        return {
            "draft_sections": sections,
            "draft": assemble(outline["working_title"], sections),
            "revision": revision,
            "review_notes": notes,
        }

    # ----------------------------------------------------------- fact-checker
    def fact_checker(state: StudioState) -> dict:
        sources = state["sources"]
        known = {s["id"] for s in sources}
        claim_ids = {
            n: [i for c in sec["key_claims"] for i in c["source_ids"]]
            for n, sec in enumerate(state["outline"]["sections"])
        }
        flags: list[dict] = []
        counts = {"supported": 0, "unsupported": 0, "not_a_claim": 0, "unchecked": 0}
        for idx, sec in enumerate(state["draft_sections"]):
            sentences = split_sentences(sec["body"])
            if not sentences:
                continue
            cited = [i for s in sentences for i in citation_ids(s)]
            ids = [i for i in dict.fromkeys(cited + claim_ids.get(idx, [])) if i in known]
            numbered = "\n".join(
                f"{n}. {s}\n   (judge against: {', '.join(citation_ids(s)) or 'no source cited'})"
                for n, s in enumerate(sentences, 1)
            )
            report = models.structured(
                "fact_checker",
                FactCheckReport,
                load_prompt("fact_checker"),
                f"SECTION: {sec['heading']}\n\nSENTENCES:\n{numbered}\n\n"
                f"SOURCES:\n\n{sources_text(sources, ids)}\n\nCheck every sentence.",
            )
            verdicts = {v.sentence_no: v for v in report.verdicts if 1 <= v.sentence_no <= len(sentences)}
            for n, sentence in enumerate(sentences, 1):
                own_ids = citation_ids(sentence)
                unknown = [i for i in own_ids if i not in known]
                v = verdicts.get(n)
                flag = None
                if unknown:
                    flag = ("unknown_source", f"cites source(s) that do not exist: {', '.join(unknown)}")
                elif v is None:
                    counts["unchecked"] += 1
                elif v.verdict == "unsupported":
                    flag = ("unsupported", v.evidence or "not supported by the cited sources")
                elif v.verdict == "supported" and not own_ids:
                    flag = ("missing_citation", "supported fact without a citation; add the source id")
                if v is not None:
                    counts[v.verdict] += 1
                if flag:
                    flags.append(
                        {"section": idx, "heading": sec["heading"], "sentence": sentence,
                         "kind": flag[0], "detail": flag[1]}
                    )
        report = {
            "round": state.get("revision", 0),
            "passed": not flags,
            "counts": counts,
            "flags": flags,
        }
        notes = [
            _note("fact_checker", f["kind"], f["detail"], round=report["round"], sentence=f["sentence"],
                  section=f["heading"])
            for f in flags
        ]
        notes.append(
            _note("fact_checker", "summary",
                  f"round {report['round']}: {'passed' if not flags else f'{len(flags)} flag(s)'}; {counts}")
        )
        return {"fact_check": report, "review_notes": notes}

    def route_after_fact_check(state: StudioState) -> str:
        if state["fact_check"]["passed"]:
            return "editor"
        if state.get("revision", 0) < settings.max_revisions:
            return "writer"
        return "drop_unsupported"

    def drop_unsupported(state: StudioState) -> dict:
        """Revision cap reached: delete sentences that are still unsupported."""
        sections = [dict(s) for s in state["draft_sections"]]
        notes = []
        for flag in state["fact_check"]["flags"]:
            if flag["kind"] in {"unsupported", "unknown_source"}:
                sections[flag["section"]]["body"] = remove_sentences(
                    sections[flag["section"]]["body"], [flag["sentence"]]
                )
                notes.append(_note("fact_checker", "removed", "deleted after the revision cap",
                                   sentence=flag["sentence"], section=flag["heading"]))
            else:
                notes.append(_note("fact_checker", "kept_uncited", "supported but uncited; kept",
                                   sentence=flag["sentence"], section=flag["heading"]))
        return {
            "draft_sections": sections,
            "draft": assemble(state["outline"]["working_title"], sections),
            "review_notes": notes,
        }

    # ----------------------------------------------------------------- editor
    def editor(state: StudioState) -> dict:
        feedback = (state.get("approval") or {}).get("feedback", "").strip()
        base = state["edited"] if feedback and state.get("edited") else state["draft"]
        lo, hi = state.get("brief", {}).get("target_words", [700, 1000])
        base_ids = set(citation_ids(base))
        words_now = word_count(base)
        length_hint = (
            f"It is shorter than the {lo}-{hi} word target: do not shorten it, expand the explanations."
            if words_now < lo
            else f"It is longer than the {lo}-{hi} word target: tighten it." if words_now > hi
            else "It is within the target length: keep roughly this length."
        )
        request = (
            f"{brief_text(state)}\n\nThe draft has {words_now} words. {length_hint}"
            + (f"\n\nREVIEWER FEEDBACK TO APPLY:\n{feedback}" if feedback else "")
            + f"\n\nDRAFT:\n\n{base}\n\nReturn the complete edited post."
        )
        notes: list[dict] = []
        result = base
        for attempt in (1, 2):
            out = clean_markdown(models.text("editor", load_prompt("editor"), request), keep_headings=True)
            out_ids = set(citation_ids(out))
            problems = []
            if not out.startswith("# "):
                problems.append("the post must start with the '# ' title line")
            if base_ids - out_ids:
                problems.append(f"citations removed: {', '.join(sorted(base_ids - out_ids))}")
            if out_ids - base_ids:
                problems.append(f"citations added: {', '.join(sorted(out_ids - base_ids))}")
            words = word_count(out)
            length_off = not (lo * 0.85 <= words <= hi * 1.15)
            if not problems and not length_off:
                result = out
                break
            if not problems and attempt == 2:
                result = out  # citations intact; accept despite the length
                notes.append(_note("editor", "length", f"{words} words, target {lo}-{hi}"))
                break
            issue = problems + ([f"length is {words} words, target {lo}-{hi}"] if length_off else [])
            notes.append(_note("editor", "retry" if attempt == 1 else "rejected", "; ".join(issue)))
            request += (
                "\n\nYour previous edit had problems: " + "; ".join(issue)
                + ". Edit the DRAFT again and fix them."
            )
        else:
            notes.append(_note("editor", "fallback", "kept the fact-checked draft unchanged"))
        notes.append(_note("editor", "summary", f"{word_count(result)} words after editing"))
        return {"edited": result, "review_notes": notes}

    # -------------------------------------------------------------------- seo
    def _seo_problems(meta: SeoMeta) -> list[str]:
        problems = []
        title = " ".join(meta.title.split())
        if not title:
            problems.append("the title is empty")
        elif len(title) > 60:
            problems.append(f"the title has {len(title)} characters; write a shorter one of at most 60")
        if not 100 <= len(meta.meta_description.strip()) <= 160:
            problems.append(
                f"the meta description has {len(meta.meta_description.strip())} characters; "
                "write one of 120 to 155"
            )
        if not SLUG_RE.match(meta.slug) or len(meta.slug) > 60:
            problems.append("the slug must be lowercase-words-joined-by-hyphens, at most 60 characters")
        return problems

    def seo(state: StudioState) -> dict:
        post = state["edited"]
        request = f"POST:\n\n{post}"
        notes = []
        meta = models.structured("seo", SeoMeta, load_prompt("seo"), request)
        problems = _seo_problems(meta)
        if problems:
            # One repair round: the model writes a better title than any truncation.
            notes.append(_note("seo", "retry", "; ".join(problems)))
            meta = models.structured(
                "seo", SeoMeta, load_prompt("seo"),
                request + "\n\nYour previous metadata had problems: " + "; ".join(problems)
                + f".\nPrevious title: {meta.title}\nReturn corrected metadata.",
            )
        title = title_case(" ".join(meta.title.split()) or state["outline"]["working_title"])
        if len(title) > 60:
            short = shorten_title(title, 60)
            notes.append(_note("seo", "fixed", f"title shortened from {len(title)} characters to '{short}'"))
            title = short
        description = truncate_words(first_upper(meta.meta_description), 160)
        slug = meta.slug if SLUG_RE.match(meta.slug) and len(meta.slug) <= 60 else ""
        if not slug:
            slug = slugify(title, drop_small_words=True)
            notes.append(_note("seo", "fixed", f"slug '{meta.slug}' replaced by '{slug}'"))
        tags = list(dict.fromkeys(t.strip().lower() for t in meta.tags if t.strip()))
        keywords = list(dict.fromkeys(k.strip() for k in meta.keywords if k.strip()))
        return {
            "seo": {"title": title, "meta_description": description, "tags": tags,
                    "keywords": keywords, "slug": slug},
            "review_notes": notes,
        }

    # ---------------------------------------------------------- human gate
    def human_approval(state: StudioState) -> dict:
        decision = interrupt(
            {
                "question": "Publish this post?",
                "seo": state["seo"],
                "words": word_count(state["edited"]),
                "fact_check": {k: state["fact_check"][k] for k in ("round", "passed", "counts")},
                "post": state["edited"],
            }
        )
        if isinstance(decision, bool):
            decision = {"approved": decision}
        decision = {
            "approved": bool(decision.get("approved")),
            "feedback": str(decision.get("feedback") or "").strip(),
        }
        verdict = "approved" if decision["approved"] else "rejected"
        return {
            "approval": decision,
            "approval_rounds": state.get("approval_rounds", 0) + 1,
            "review_notes": [_note("human", verdict, decision["feedback"] or verdict)],
        }

    def route_after_approval(state: StudioState) -> str:
        decision = state["approval"]
        if decision["approved"]:
            return "publish"
        if decision["feedback"] and state.get("approval_rounds", 0) < settings.max_approval_rounds:
            return "editor"
        return "rejected"

    def rejected(state: StudioState) -> dict:
        return {"status": "rejected"}

    # ---------------------------------------------------------------- publish
    def publish(state: StudioState) -> dict:
        meta = state["seo"]
        body = re.sub(r"^# .*$", f"# {meta['title']}", state["edited"], count=1, flags=re.MULTILINE)
        front = "\n".join(
            [
                "---",
                f"title: {json.dumps(meta['title'], ensure_ascii=False)}",
                f"description: {json.dumps(meta['meta_description'], ensure_ascii=False)}",
                f"slug: {meta['slug']}",
                f"date: {date.today().isoformat()}",
                f"tags: {json.dumps(meta['tags'], ensure_ascii=False)}",
                f"keywords: {json.dumps(meta['keywords'], ensure_ascii=False)}",
                "---",
                "",
            ]
        )
        final = front + to_footnotes(body, state["sources"])
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"{meta['slug']}.md"
        path.write_text(final, encoding="utf-8")
        return {"final_post": final, "output_path": str(path), "status": "published"}

    g = StateGraph(StudioState)
    for name, fn in [
        ("researcher", researcher),
        ("outliner", outliner),
        ("writer", writer),
        ("fact_checker", fact_checker),
        ("drop_unsupported", drop_unsupported),
        ("editor", editor),
        ("seo", seo),
        ("human_approval", human_approval),
        ("publish", publish),
        ("rejected", rejected),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "researcher")
    g.add_edge("researcher", "outliner")
    g.add_edge("outliner", "writer")
    g.add_edge("writer", "fact_checker")
    g.add_conditional_edges("fact_checker", route_after_fact_check, ["editor", "writer", "drop_unsupported"])
    g.add_edge("drop_unsupported", "editor")
    g.add_edge("editor", "seo")
    g.add_edge("seo", "human_approval")
    g.add_conditional_edges("human_approval", route_after_approval, ["publish", "editor", "rejected"])
    g.add_edge("publish", END)
    g.add_edge("rejected", END)
    return g.compile(checkpointer=checkpointer, name="content_studio")
