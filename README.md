# Content Studio

Homework 4 for **AI for Software Development**. A multi-agent pipeline turns
one topic prompt into a publishable Markdown blog post with inline citations.
The orchestration uses LangGraph. Local Qwen models run through Ollama, the
research sources come from a RAG corpus, and every run is traced in LangSmith.

```powershell
python studio.py briefs/composting.json
```

## Agents

| # | Agent | What it does | Model (default) | Why this model |
|---|-------|--------------|-----------------|----------------|
| 1 | **Researcher** | Plans 2–5 search queries, searches the RAG corpus, keeps the 10 best-scoring chunks as sources `S1…S10` | `qwen2.5:3b` + `nomic-embed-text` | Query planning is a short structured task. Retrieval quality depends on the embedding model, not the chat model. |
| 2 | **Outliner** | Builds a structured outline: sections, purpose, key claims, each claim tied to source ids | `qwen2.5:7b` | Has to read all sources and plan the whole post. The JSON schema restricts source ids to the ones that exist. |
| 3 | **Writer** | Writes the post section by section against the outline, with `[S#]` after every factual sentence. On revision, it rewrites only the sections the fact-checker flagged. | `qwen2.5:7b` | Writes the longest output. Working one section at a time keeps each prompt short enough for a 7B model. |
| 4 | **Fact-checker** | Splits each section into numbered sentences and judges each one against the text of its cited sources. Flags unsupported claims, uncited facts and unknown source ids. | `qwen2.5:7b`, temperature 0 | Needs careful reading. Unknown-id checks and sentence splitting are done in code, not by the model. |
| 5 | **Editor** | Improves style and flow and enforces the audience and length brief, without touching citations. Applies human feedback. | `qwen2.5:7b` | Rewrites the full post, so it needs the larger context and language quality. |
| 6 | **SEO agent** | Writes the title (≤ 60 characters), meta description, tags, keywords and slug | `qwen2.5:3b` | Small structured output. Code validates lengths and slug syntax afterwards. |

Every role can use a different model. Set `MODEL_<ROLE>` in `.env`, or
`MODEL_DEFAULT` to change all roles at once. The run record stores the models
that were used. The system prompts are in [`prompts/`](prompts/), one file per
agent.

## Why LangGraph (not n8n)

- **The fact-check loop is a real cycle.** A conditional edge after the
  fact-checker sends the draft back to the writer. LangGraph supports cycles
  directly, while in n8n a loop has to be rebuilt from separate workflow nodes.
- **Shared state is one typed object** (`StudioState` in
  [`content_studio/graph.py`](content_studio/graph.py)). Every agent reads it
  and returns a partial update. `review_notes` is an append-only list that
  LangGraph merges from all agents.
- **Human-in-the-loop is built in.** `interrupt()` pauses the graph at the
  approval gate, a checkpointer keeps the state, and `Command(resume=…)`
  continues the run.
- **LangSmith tracing needs no extra code.** Every node and every model call
  shows up in the trace once the environment variables are set.
- **The pipeline is plain Python in Git.** It can be unit tested with a fake
  model, which a visual n8n workflow cannot.

## Architecture

```mermaid
flowchart TD
    T([Topic + brief]) --> R[Researcher]
    C[(RAG corpus<br/>corpus/*.md<br/>nomic-embed-text)] -.search.-> R
    R -->|sources S1..Sn| O[Outliner]
    O -->|outline + key claims| W[Writer]
    W -->|draft with S# citations| F{Fact-checker}
    F -->|flags and revisions left| W
    F -->|passed| E[Editor]
    F -->|flags and no revisions left| D[Drop unsupported sentences]
    D --> E
    E --> S[SEO agent]
    S --> H{{Human approval<br/>interrupt}}
    H -->|approve| P[Publish<br/>output/slug.md]
    H -->|feedback| E
    H -->|reject| X([Stop, nothing published])

    subgraph state [Shared StudioState]
      direction LR
      s1[sources] --- s2[outline] --- s3[draft] --- s4[review_notes] --- s5[edited / seo] --- s6[final_post]
    end
```

### Shared state

| Key | Written by | Content |
|-----|-----------|---------|
| `sources` | Researcher | The research corpus for this post: chunk text, document, section, file, score, matching queries |
| `outline` | Outliner | Title, angle, sections with key claims and source ids |
| `draft_sections`, `draft` | Writer, Drop unsupported | The draft section by section and assembled |
| `fact_check` | Fact-checker | Latest round: passed, verdict counts, flagged sentences |
| `review_notes` | every agent (append-only) | Flags, revisions, removals, editor retries, SEO fixes, human decisions |
| `edited`, `seo` | Editor, SEO | Edited post and metadata |
| `approval`, `final_post`, `output_path` | Human gate, Publish | Decision and the published Markdown |

### Fact-check loop

1. The fact-checker judges every sentence of every section. A sentence is
   flagged when it is **unsupported** by its cited sources, cites a
   **non-existent source id**, or states a supported fact **without a citation**.
2. If anything is flagged, the graph goes back to the **writer**. The writer
   receives the rejected sentences with the reasons and rewrites only those
   sections.
3. There are at most `MAX_REVISIONS` revision passes (default 2). After that,
   sentences that are still unsupported are **deleted in code**, so they cannot
   reach the post, and the deletion is recorded in `review_notes`.

A good first draft can pass the fact-checker on the first try, and then no loop
happens. For a reproducible demonstration, use `--inject-unsupported`. It adds a
fabricated sentence ("…works for 100% of households within a single week [S1].")
to the first draft and records the injection in `review_notes`. The
fact-checker should catch it and send the draft back.

### Guards in code (model output is not trusted)

- Source ids in the outline are a JSON-schema enum of the ids that exist.
- Citations are normalised to `[S1][S2]` before sentence punctuation.
  Citations to unknown ids are flagged and later dropped from the published post.
- The editor's output is rejected if it removes or adds citation ids or loses
  the title. It gets one retry with the problem described. If the retry also
  fails, the fact-checked draft is kept. Length outside the brief (±15 %) also
  triggers a retry.
- The SEO title is cut to 60 characters, the description to 160, and the slug
  is regenerated if it is not `lowercase-words-with-hyphens`.
- `[S#]` markers become Markdown footnotes (`[^S3]`). A **Sources** section
  lists the document, section and file for each cited source.

## Setup (Windows)

1. Install **Python 3.12+** (tested with 3.14) and [Ollama](https://ollama.com/download).
2. Pull the models (about 7 GB in total; the 7B model needs about 6 GB of free RAM):

   ```powershell
   ollama pull qwen2.5:7b
   ollama pull qwen2.5:3b
   ollama pull nomic-embed-text
   ```

3. Create the environment:

   ```powershell
   py -3 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

4. Tracing: create a free account at [smith.langchain.com](https://smith.langchain.com),
   create an API key, then `copy .env.example .env` and put the key into
   `LANGSMITH_API_KEY`. Without the key the pipeline still runs, but nothing is
   traced. Set `LANGSMITH_ENDPOINT` to the API host of the instance your
   account is on (see `.env.example`). For example, an account at
   `aws.smith.langchain.com` needs `https://aws.api.smith.langchain.com`. A key
   sent to the wrong host gets `403 Forbidden`.

## Running

```powershell
# interactive: the human gate shows the post and asks approve / edit with feedback / reject
.\.venv\Scripts\python.exe studio.py briefs/composting.json

# demonstrate the fact-check loop, no prompt at the gate
.\.venv\Scripts\python.exe studio.py briefs/composting.json --inject-unsupported --auto-approve

# any topic covered by your own corpus
.\.venv\Scripts\python.exe studio.py --topic "Worm bins for apartments" --words 500-700 --corpus corpus
```

Each node prints one progress line. The published post goes to
`output/<slug>.md`. A run record goes to `runs/<time>-<slug>/`:
`run.json` holds the timeline, models, LangSmith run ids and URLs, and
`state.json` holds the full final state including all review notes. The
LangSmith trace links are printed at the end. Every answer at the human gate
resumes the graph, so a run has one trace up to the first gate plus one trace
per answer, all in the same thread.

On a laptop CPU (i7-12700H) a run took about 30–40 minutes. Most of that is
the 7B calls, and each revision round adds about 8 minutes. If Ollama fails with
`llama-server process has terminated: exit status 0xe06d7363`, its GPU backend
crashed: set `LLM_NUM_GPU=0` in `.env` to run on the CPU only.

Exit codes: `0` published, `3` rejected at the gate, `1` error (Ollama not
running, model missing, model failure).

## Observability

With `LANGSMITH_TRACING=true`, LangSmith shows for every run:

- the graph as a tree of node runs (`researcher`, `outliner`, `writer`,
  `fact_checker`, … including the repeated `writer`/`fact_checker` pair of the loop);
- every model call (`<role>_llm`) with prompt, output, model name, tags
  `agent:<role>` / `model:<name>`, latency and token counts;
- every corpus search as a `corpus_search` retriever run with the returned chunks
  and scores;
- the `__interrupt__` at the human gate and the resumed run.

## Deliverables

| Deliverable | Where |
|-------------|-------|
| Pipeline code | [`content_studio/`](content_studio/), [`studio.py`](studio.py) |
| Agent prompts | [`prompts/`](prompts/) |
| RAG corpus | [`corpus/`](corpus/) |
| Example post + trace | [`examples/run-2-submitted/`](examples/run-2-submitted/): the published post, `run.json`, `state.json`; public LangSmith links in [`examples/README.md`](examples/README.md) ([whole thread](https://aws.smith.langchain.com/public/b78bfeb6-8e29-47cb-a540-1206e3c5c466/t)); screenshots in [`examples/screenshots/`](examples/screenshots/) |
| Tests | [`tests/`](tests/) |

GitHub repository: [Robin270-unicorn/AI_for_Development-Ukol4](https://github.com/Robin270-unicorn/AI_for_Development-Ukol4).
Earlier homework: [Homework 2](https://github.com/Robin270-unicorn/AI_for_Development-Ukol2),
[Homework 3](https://github.com/Robin270-unicorn/BAIS-Ukol-3).

```powershell
git clone https://github.com/Robin270-unicorn/AI_for_Development-Ukol4.git
cd AI_for_Development-Ukol4
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -t . -v
```

The 19 tests use a scripted fake model and a fake embedder, so they need no
Ollama. They cover:

- the fact-check loop and the routing back to the writer;
- the revision cap and deletion of unsupported sentences;
- `--inject-unsupported`;
- the editor's citation guard and fallback;
- the SEO repair round and its fallback;
- human feedback followed by rejection;
- the full CLI run with its run record;
- the text, citation, title, slug, corpus and cache helpers.

They test the orchestration and the code checks, **not** the quality of real
model output.

## Project layout

```text
studio.py                   CLI: preflight, streaming progress, human gate, run record, LangSmith links
content_studio/graph.py     StudioState, the six agents, routing, drop_unsupported, publish
content_studio/corpus.py    corpus loading, section chunking, cached embeddings, cosine search
content_studio/llm.py       ChatOllama wrapper (structured output + retries), Ollama preflight
content_studio/schemas.py   Pydantic schemas for structured agent output
content_studio/text.py      citations, sentence splitting, word count, slug, footnotes
content_studio/config.py    per-role models and limits from .env
prompts/                    one system prompt per agent
corpus/                     sample RAG corpus (home composting, 7 documents, 33 chunks)
briefs/composting.json      example topic and brief
tests/                      unit and end-to-end tests with fakes
```

## Retrospective

Based on two real runs on 2026-12-20, both on a CPU with local Qwen 2.5
models (details and data in [`examples/`](examples/)).

**What worked**

- **The loop does its job.** In both runs the fact-checker caught the injected
  fabricated claim ("…works for 100% of households…") in round 0, and the
  writer removed it in its first revision. Flags dropped with every pass (run 1:
  17 → 4 → 1; run 2: 32 → 19 → 11). The revision cap ended the loop as
  designed instead of letting it run forever.
- **Checks in code caught what the models got wrong.** The SEO model returned a
  69-character lowercase title in both runs. In run 1 code cut it mid-phrase
  ("home composting for beginners: choosing a method and"). After a repair
  round was added, the model was told the exact problem and returned "Home
  Composting Basics: Choosing a Method". Citation ids, front matter and
  footnotes were correct in every output.
- **Small prompts.** Writing and checking one section at a time kept every call
  well within the 8k context of a 7B model. Numbered sentences let the
  fact-checker flags map onto the draft exactly.
- **Observability paid off immediately.** `review_notes` plus the LangSmith
  traces made every problem below visible within minutes. Without the traces
  it would have been guesswork which agent introduced an error.
- **The human gate is a real control point.** In run 2 the reviewer rejected the
  first version with feedback. The graph resumed from the checkpoint, re-ran
  only editor and SEO, and stopped at the gate again.

**What didn't work**

- **A 7B fact-checker is either too lenient or too strict.** In run 1 it let
  through list items that were not in the cited source (eggshells and leaves
  cited to a source that mentions neither). The stricter prompt for run 2 fixed
  that but swung the other way: of the 10 sentences deleted after the revision
  cap, several were correct, for example "Smaller pieces decompose faster
  because microbes have more surface area to work on [S10]", which is nearly a
  verbatim quote of S10. The "What to leave out" section lost four true
  sentences and ended up thin.
- **The editor's output is not re-checked, and it adds embellishments.** The
  final post contains sourced-looking but unsupported phrases that the editor
  introduced after fact-checking: "reducing the need for frequent watering",
  "stronger and more vibrant plants", "a great choice for beginners". Only
  citations and length are verified after editing.
- **The 7B model follows human feedback only partly.** Asked to delete four
  specific phrases and one repeated sentence, it removed the repetition and one
  phrase, kept three, and added a new one ("providing essential nutrients").
- **The run is slow on a CPU.** A run takes about 30–40 minutes. Each 7B call
  takes 2–5 minutes, and two revision rounds double the writer and
  fact-checker time. Every prompt change therefore costs half an hour to
  verify.
- **The environment cost more time than the code.** Ollama's Vulkan GPU backend
  crashed on the Intel Arc laptop GPU (`exit status 0xe06d7363`) and had to be
  disabled (`LLM_NUM_GPU=0`). The LangSmith account lived on a third host
  (`aws.smith.langchain.com`), and the other hosts answered `403` until
  `LANGSMITH_ENDPOINT` matched.

**What I would change next**

1. Run the fact-checker once more after the editor, deleting (not looping on)
   any new unsupported sentence. That would remove the editor's embellishments.
2. Ask the fact-checker for a quote and verify in code that the quote really
   occurs in the cited source. A sentence would then be supported only when its
   quote exists, which would stop both the lenient and the over-strict errors.
3. Use a larger or hosted model for the fact-checker and editor roles only. The
   per-role model setting already supports this. The 3B researcher and SEO
   roles were fine.
4. Give human feedback a route back to the writer, not only the editor, so a
   reviewer can ask for missing content.
