import tempfile
import unittest
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from content_studio.config import Settings
from content_studio.graph import build_graph
from tests.fakes import FakeModels, fake_search

BRIEF = {"audience": "beginners", "tone": "friendly", "target_words": [10, 200]}


class GraphTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.models = FakeModels()
        self.settings = Settings(max_revisions=2)
        self.cfg = {"configurable": {"thread_id": "t1"}}

    def tearDown(self):
        self.tmp.cleanup()

    def app(self):
        return build_graph(self.models, fake_search, self.settings, self.out, checkpointer=InMemorySaver())

    def start(self, app, **extra):
        state = {"topic": "home composting", "brief": BRIEF, "review_notes": [], **extra}
        return app.invoke(state, self.cfg)

    def test_fact_check_loop_then_publish(self):
        app = self.app()
        result = self.start(app)
        # Paused at the human gate with the edited post.
        self.assertIn("__interrupt__", result)
        payload = result["__interrupt__"][0].value
        self.assertNotIn("magic", payload["post"])
        self.assertTrue(payload["fact_check"]["passed"])

        final = app.invoke(Command(resume={"approved": True}), self.cfg)
        self.assertEqual(final["status"], "published")
        self.assertEqual(final["revision"], 1)
        # First draft: 3 sections. Revision: only the flagged "Heat" section.
        self.assertEqual(self.models.count("writer"), 4)
        self.assertEqual(self.models.count("fact_checker"), 6)
        kinds = [(n["agent"], n["kind"]) for n in final["review_notes"]]
        self.assertIn(("fact_checker", "unsupported"), kinds)
        self.assertIn(("writer", "revised"), kinds)
        self.assertIn(("human", "approved"), kinds)

        post = Path(final["output_path"]).read_text(encoding="utf-8")
        # The model's slug "Home Composting Guide!" is invalid, so it is rebuilt from the title.
        self.assertEqual(Path(final["output_path"]).name, "home-composting-beginners-guide.md")
        self.assertTrue(post.startswith("---\ntitle: \"Home Composting: A Beginner's Guide\""))
        self.assertIn("# Home Composting: A Beginner's Guide", post)
        self.assertIn("## What goes in", post)  # numbering stripped from outline heading
        self.assertIn("[^S", post)
        self.assertIn("## Sources", post)
        self.assertNotIn("[S", post.replace("[^S", ""))
        self.assertIn('tags: ["composting", "garden"]', post)

    def test_revision_cap_removes_unsupported_sentence(self):
        self.models.writer_fix = False
        self.settings.max_revisions = 1
        app = self.app()
        result = self.start(app)
        final = app.invoke(Command(resume=True), self.cfg)
        self.assertEqual(final["status"], "published")
        self.assertEqual(final["revision"], 1)
        self.assertNotIn("magic", final["final_post"])
        self.assertIn("A hot pile can reach 55 to 65 degrees Celsius", final["final_post"])
        removed = [n for n in final["review_notes"] if n["kind"] == "removed"]
        self.assertEqual(len(removed), 1)
        self.assertIn("magic", removed[0]["sentence"])
        self.assertIn("__interrupt__", result)

    def test_inject_unsupported_triggers_loop(self):
        self.models.writer_fix = True
        app = self.app()
        result = self.start(app, inject_unsupported=True)
        injected = [n for n in result["review_notes"] if n["kind"] == "injected"]
        self.assertEqual(len(injected), 1)
        flagged = [n["sentence"] for n in result["review_notes"] if n["kind"] == "unsupported"]
        self.assertTrue(any("100%" in s for s in flagged))
        self.assertNotIn("100%", result["__interrupt__"][0].value["post"])

    def test_editor_that_drops_citations_falls_back_to_draft(self):
        self.models.editor = lambda user: FakeModels.draft_from(user).replace("[S", "(S")
        app = self.app()
        result = self.start(app)
        state = app.get_state(self.cfg).values
        self.assertEqual(state["edited"], state["draft"])
        kinds = [n["kind"] for n in result["review_notes"] if n["agent"] == "editor"]
        self.assertEqual(kinds[:3], ["retry", "rejected", "fallback"])
        self.assertEqual(self.models.count("editor"), 2)

    BAD_SEO = {
        "title": "home composting for beginners: choosing a method and getting it right",
        "meta_description": "learn how to start home composting.",
        "tags": ["composting", "garden", "soil"],
        "keywords": ["home composting", "compost", "hot compost"],
        "slug": "home-composting-for-beginners-choosing-a-method-and-getting-it-right",
    }

    def test_seo_retries_once_with_the_problems(self):
        good = {**self.BAD_SEO, "title": "Home Composting for Beginners",
                "meta_description": "A" * 130, "slug": "home-composting-beginners"}
        self.models.seo_answers = [self.BAD_SEO, good]
        app = self.app()
        result = self.start(app)
        seo = result["__interrupt__"][0].value["seo"]
        self.assertEqual(seo["title"], "Home Composting for Beginners")
        self.assertEqual(seo["slug"], "home-composting-beginners")
        self.assertEqual(self.models.count("seo"), 2)
        retry_prompt = [u for r, u in self.models.calls if r == "seo"][1]
        self.assertIn("the title has 69 characters", retry_prompt)
        self.assertIn("meta description has 35 characters", retry_prompt)

    def test_seo_fallback_keeps_a_clean_title_and_slug(self):
        self.models.seo_answers = [self.BAD_SEO, self.BAD_SEO]
        app = self.app()
        result = self.start(app)
        seo = result["__interrupt__"][0].value["seo"]
        self.assertEqual(seo["title"], "Home Composting for Beginners")
        self.assertEqual(seo["slug"], "home-composting-beginners")
        self.assertEqual(seo["meta_description"], "Learn how to start home composting.")

    def test_fact_checker_is_told_which_sources_each_sentence_cites(self):
        self.start(self.app())
        prompt = self.models.fact_check_prompts[0]
        self.assertRegex(prompt, r"\(judge against: S\d+\)")
        self.assertIn("(judge against: no source cited)", prompt)  # "Let's begin."

    def test_human_feedback_reedits_then_reject_stops(self):
        seen = []

        def editor(user):
            seen.append(user)
            return FakeModels.draft_from(user)

        self.models.editor = editor
        app = self.app()
        self.start(app)
        again = app.invoke(Command(resume={"approved": False, "feedback": "Shorter intro"}), self.cfg)
        self.assertIn("__interrupt__", again)
        self.assertEqual(len(seen), 2)
        self.assertIn("REVIEWER FEEDBACK TO APPLY:\nShorter intro", seen[1])
        final = app.invoke(Command(resume={"approved": False}), self.cfg)
        self.assertEqual(final["status"], "rejected")
        self.assertNotIn("output_path", final)
        self.assertEqual(list(self.out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
