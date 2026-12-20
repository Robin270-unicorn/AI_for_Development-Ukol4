"""Content Studio command line: topic in, published Markdown blog post out.

    python studio.py briefs/composting.json
    python studio.py --topic "Home composting for beginners" --auto-approve
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from content_studio.config import Settings, load_dotenv  # noqa: E402
from content_studio.text import word_count  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-agent blog post pipeline (LangGraph + Ollama).")
    p.add_argument("brief", nargs="?", help="JSON brief: topic, audience, target_words, tone")
    p.add_argument("--topic", help="Topic prompt (overrides the brief file)")
    p.add_argument("--audience", help="Target audience")
    p.add_argument("--words", help="Target length as MIN-MAX, e.g. 700-1000")
    p.add_argument("--corpus", default="corpus", help="Folder with .md/.txt research documents")
    p.add_argument("--output", default="output", help="Folder for published posts")
    p.add_argument("--runs", default="runs", help="Folder for run records")
    p.add_argument("--auto-approve", action="store_true", help="Approve at the human gate without asking")
    p.add_argument(
        "--inject-unsupported",
        action="store_true",
        help="Insert one fabricated claim into the first draft to demonstrate the fact-check loop",
    )
    p.add_argument("--max-revisions", type=int, help="Writer revisions allowed after fact-checking")
    return p.parse_args(argv)


def build_brief(args: argparse.Namespace) -> tuple[str, dict]:
    data: dict = {}
    if args.brief:
        data = json.loads(Path(args.brief).read_text(encoding="utf-8"))
    topic = args.topic or data.get("topic")
    if not topic:
        raise SystemExit("Give a topic: a brief file or --topic.")
    brief = {
        "audience": args.audience or data.get("audience", "curious beginners"),
        "tone": data.get("tone", "friendly, practical, plain English"),
        "target_words": data.get("target_words", [700, 1000]),
    }
    if args.words:
        lo, hi = (int(x) for x in args.words.split("-", 1))
        brief["target_words"] = [lo, hi]
    return topic, brief


def summarize(node: str, update: dict) -> str:
    if node == "researcher":
        return f"{len(update['sources'])} sources from {len(update['queries'])} queries"
    if node == "outliner":
        secs = update["outline"]["sections"]
        return f"{len(secs)} sections: " + " | ".join(s["heading"] for s in secs)
    if node == "writer":
        return f"revision {update['revision']}, {word_count(update['draft'])} words"
    if node == "fact_checker":
        fc = update["fact_check"]
        return ("PASSED " if fc["passed"] else f"{len(fc['flags'])} flag(s) ") + json.dumps(fc["counts"])
    if node == "drop_unsupported":
        return f"removed {sum(n['kind'] == 'removed' for n in update['review_notes'])} sentence(s)"
    if node == "editor":
        return f"{word_count(update['edited'])} words"
    if node == "seo":
        return f"'{update['seo']['title']}' -> {update['seo']['slug']}"
    if node == "human_approval":
        return "approved" if update["approval"]["approved"] else "rejected"
    if node == "publish":
        return update["output_path"]
    return ""


def ask_human(payload: dict, auto: bool) -> dict:
    seo = payload["seo"]
    print("\n" + "=" * 72)
    print(payload["post"])
    print("=" * 72)
    print(f"Title: {seo['title']}\nSlug: {seo['slug']}\nDescription: {seo['meta_description']}")
    print(f"Tags: {', '.join(seo['tags'])}\nWords: {payload['words']}  Fact-check: {payload['fact_check']}")
    if auto:
        print("Human gate: auto-approved (--auto-approve)")
        return {"approved": True, "feedback": "auto-approved"}
    if not sys.stdin.isatty():
        raise SystemExit("The approval gate needs a terminal. Use --auto-approve for unattended runs.")
    while True:
        answer = input("\nPublish? [a]pprove / [e]dit with feedback / [r]eject: ").strip().lower()
        if answer in {"a", "approve", "y", "yes"}:
            return {"approved": True}
        if answer in {"r", "reject", "n", "no"}:
            return {"approved": False}
        if answer in {"e", "edit"}:
            feedback = input("Feedback for the editor: ").strip()
            if feedback:
                return {"approved": False, "feedback": feedback}


def langsmith_links(run_ids: list[str]) -> list[str]:
    if os.environ.get("LANGSMITH_TRACING", "").lower() != "true" or not os.environ.get("LANGSMITH_API_KEY"):
        return []
    import asyncio

    project = os.environ.get("LANGSMITH_PROJECT", "default")
    try:
        from langchain_core.tracers.langchain import wait_for_all_tracers
        from langsmith import Client

        wait_for_all_tracers()
        client = Client()
        project_id = str(client.read_project(project_name=project).id)
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"LangSmith: could not look up project '{project}' ({exc})", file=sys.stderr)
        return []

    async def url_for(rid: str) -> str:
        # Root runs are their own trace, so trace_id == run_id.
        for _ in range(5):
            try:
                return (await client.runs.get_url(rid, project_id=project_id, trace_id=rid)).url
            except Exception:
                await asyncio.sleep(2)
        return f"(run {rid} not found yet; open project '{project}')"

    async def all_urls() -> list[str]:
        return [await url_for(rid) for rid in run_ids]

    return asyncio.run(all_urls())


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_dotenv(ROOT / ".env")
    settings = Settings.from_env()
    if args.max_revisions is not None:
        settings.max_revisions = args.max_revisions
    topic, brief = build_brief(args)

    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from content_studio.corpus import CorpusIndex, OllamaEmbedder
    from content_studio.graph import build_graph
    from content_studio.llm import ModelError, OllamaModels, check_ollama

    problems = check_ollama(settings)
    if problems:
        print("Ollama is not ready:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    if os.environ.get("LANGSMITH_TRACING", "").lower() != "true":
        print("Note: LangSmith tracing is off (set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env).",
              file=sys.stderr)

    corpus_dir = Path(args.corpus).resolve()
    index = CorpusIndex(corpus_dir, OllamaEmbedder(settings.embed_model, settings.ollama_base_url, settings.num_gpu)).build()
    print(f"Corpus: {len(index.chunks)} chunks from {corpus_dir.name}/ (embeddings: {settings.embed_model})")
    print("Models: " + ", ".join(f"{r}={m}" for r, m in settings.models.items()))

    app = build_graph(
        OllamaModels(settings),
        index.search,
        settings,
        output_dir=Path(args.output),
        corpus_label=corpus_dir.name,
        checkpointer=InMemorySaver(),
    )
    thread_id = str(uuid.uuid4())
    started = datetime.now()
    timeline: list[dict] = []
    run_ids: list[str] = []

    def run(payload) -> dict | None:
        rid = str(uuid.uuid4())
        run_ids.append(rid)
        config = {
            "configurable": {"thread_id": thread_id},
            "run_id": rid,
            "run_name": "content_studio",
            "tags": ["content-studio", "hw4"],
            "metadata": {"topic": topic, "thread_id": thread_id},
            "recursion_limit": 50,
        }
        for chunk in app.stream(payload, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    return update[0].value
                t = (datetime.now() - started).total_seconds()
                line = summarize(node, update or {})
                timeline.append({"t_s": round(t, 1), "node": node, "summary": line})
                print(f"[{t:7.1f}s] {node:<16} {line}", flush=True)
        return None

    initial = {"topic": topic, "brief": brief, "inject_unsupported": args.inject_unsupported, "review_notes": []}
    print(f"\nTopic: {topic}\nBrief: {json.dumps(brief)}\n")
    try:
        pending = run(initial)
        while pending is not None:
            pending = run(Command(resume=ask_human(pending, args.auto_approve)))
    except ModelError as exc:
        print(f"Model error: {exc}", file=sys.stderr)
        return 1

    final = app.get_state({"configurable": {"thread_id": thread_id}}).values
    links = langsmith_links(run_ids)
    record_dir = Path(args.runs) / f"{started:%Y%m%d-%H%M%S}-{final.get('seo', {}).get('slug', 'run')}"
    record_dir.mkdir(parents=True, exist_ok=True)
    (record_dir / "state.json").write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    (record_dir / "run.json").write_text(
        json.dumps(
            {
                "topic": topic,
                "brief": brief,
                "thread_id": thread_id,
                "langsmith_run_ids": run_ids,
                "langsmith_urls": links,
                "models": settings.models,
                "embed_model": settings.embed_model,
                "max_revisions": settings.max_revisions,
                "inject_unsupported": args.inject_unsupported,
                "status": final.get("status"),
                "output_path": final.get("output_path"),
                "timeline": timeline,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nStatus: {final.get('status')}")
    if final.get("output_path"):
        print(f"Post: {final['output_path']}")
    print(f"Run record: {record_dir}")
    for link in links:
        print(f"LangSmith trace: {link}")
    return 0 if final.get("status") == "published" else 3


if __name__ == "__main__":
    sys.exit(main())
