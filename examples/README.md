# Example runs

Both runs used the same brief ([`briefs/composting.json`](../briefs/composting.json)),
the sample corpus, `--inject-unsupported`, and local Qwen models on the CPU
(Intel i7-12700H, `LLM_NUM_GPU=0`) on 2026-12-20.

## Run 2: the submitted example

Folder [`run-2-submitted/`](run-2-submitted/):

- [`home-composting-basics-choosing-method.md`](run-2-submitted/home-composting-basics-choosing-method.md):
  the published post (front matter, inline footnote citations, Sources list)
- [`run.json`](run-2-submitted/run.json): timeline, models, LangSmith run ids and URLs
- [`state.json`](run-2-submitted/state.json): the final shared state, including
  all sources, the outline, every review note and both editor versions

LangSmith traces. The run has three root traces in one thread, because each
answer at the human gate resumes the graph:

1. [Researcher → … → first human gate](https://aws.smith.langchain.com/o/8c95a604-9a57-4f20-924d-4cd14c5c0a99/projects/p/bf91bb38-fc5d-4c0e-afca-4270061719bf/trace/4b0395ab-c88b-4d33-afff-dff2427fca1c/run/4b0395ab-c88b-4d33-afff-dff2427fca1c):
   two writer ↔ fact-checker revision loops, then deletion of unsupported sentences
2. [Human feedback → editor → SEO → second gate](https://aws.smith.langchain.com/o/8c95a604-9a57-4f20-924d-4cd14c5c0a99/projects/p/bf91bb38-fc5d-4c0e-afca-4270061719bf/trace/f5d996a1-7ff2-47c1-a725-2eeb9b69ae4b/run/f5d996a1-7ff2-47c1-a725-2eeb9b69ae4b)
3. [Approval → publish](https://aws.smith.langchain.com/o/8c95a604-9a57-4f20-924d-4cd14c5c0a99/projects/p/bf91bb38-fc5d-4c0e-afca-4270061719bf/trace/ec1e4026-ba06-46f5-bd90-0a6e3aa91539/run/ec1e4026-ba06-46f5-bd90-0a6e3aa91539)

The links open only for members of the LangSmith workspace. To let a reviewer
open them, share the traces in LangSmith; otherwise rely on the screenshots in
[`screenshots/`](screenshots/).

### Why two of the traces show an error

In the LangSmith trace list, traces 1 and 2 are marked red with
`GeneratorExit()`. Trace 3 is green. This is not a failure of the pipeline.

- Each of traces 1 and 2 ends where the graph pauses at the human gate
  (`interrupt()` in `human_approval`). When `studio.py` sees the
  `__interrupt__` event, it leaves the `app.stream(...)` loop early to ask the
  reviewer.
- Leaving the loop closes the stream generator before LangGraph finishes it,
  and LangSmith records that as `GeneratorExit`.
- The graph state is saved by the checkpointer before the pause, and the next
  trace resumes from it. All agents in traces 1 and 2 completed successfully,
  as the child runs and the published post show.
- Trace 3 ends with `publish` and no pause, so its stream runs to the end and
  the trace is green.

The latencies match the timeline below: 30.28 min for trace 1 (the SEO agent
finished at 1 817 s) and 2.75 min for trace 2. Run 1 shows the same pattern:
its first trace (24.73 min) is red and its second is green.

The fix is to keep reading the stream until it ends and only remember the
interrupt payload, instead of returning from the loop.

### Sharing a trace

In LangSmith, open the trace, click **Share** in the top-right corner of the
trace view, and copy the public link (`…/public/<id>/r`). Anyone with the link
can then open the trace read-only, without an account. Sharing can be turned
off again in the same place.

Timeline (seconds from start):

| t | node | result |
|---|------|--------|
| 9 | researcher | 10 sources from 6 queries |
| 138 | outliner | 6 sections |
| 301 | writer | first draft, 855 words (fabricated claim injected) |
| 632 | fact_checker | 32 flags: 24 unsupported (including the injected claim), 8 supported but uncited |
| 842 | writer | revision 1, rewrote 6 sections; injected claim gone |
| 1161 | fact_checker | 19 flags: 12 unsupported, 7 uncited |
| 1299 | writer | revision 2, rewrote 5 sections |
| 1640 | fact_checker | 11 flags: 10 unsupported, revision cap reached |
| 1640 | drop_unsupported | 10 sentences deleted, 1 supported-but-uncited sentence kept |
| 1786 | editor | 679 words |
| 1817 | seo | first answer rejected (69-character title, invalid slug), retry accepted |
| 2142 | human_approval | rejected with feedback |
| 2282 | editor | 641 words |
| 2307 | seo | retry again, same title |
| 2362 | human_approval → publish | approved, published |

## Run 1: before the fixes

Folder [`run-1-before-fixes/`](run-1-before-fixes/) holds the first real run,
kept for the retrospective in the main README. Its SEO step cut the title
mid-phrase ("home composting for beginners: choosing a method and"), and the
fact-checker was too lenient (it accepted list items that were missing from the
cited source). The SEO repair round, the per-sentence "judge against" hint and
the stricter fact-checker prompt were added after this run.
