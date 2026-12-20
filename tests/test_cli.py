import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import studio
from tests.fakes import FakeModels
from tests.test_text_and_corpus import WordEmbedder

ROOT = Path(__file__).resolve().parent.parent


class CliTest(unittest.TestCase):
    def test_end_to_end_with_fakes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shutil.copytree(ROOT / "corpus", tmp / "corpus")
            out = io.StringIO()
            with (
                mock.patch("content_studio.llm.check_ollama", return_value=[]),
                mock.patch("content_studio.llm.OllamaModels", lambda settings: FakeModels()),
                mock.patch("content_studio.corpus.OllamaEmbedder", lambda *a: WordEmbedder()),
                mock.patch.dict(os.environ, {"LANGSMITH_TRACING": "false"}),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                code = studio.main(
                    [str(ROOT / "briefs" / "composting.json"), "--words", "10-200",
                     "--corpus", str(tmp / "corpus"), "--output", str(tmp / "output"),
                     "--runs", str(tmp / "runs"), "--auto-approve", "--inject-unsupported"]
                )
            self.assertEqual(code, 0, out.getvalue())
            log = out.getvalue()
            self.assertIn("fact_checker", log)
            self.assertIn("Human gate: auto-approved", log)
            posts = list((tmp / "output").glob("*.md"))
            self.assertEqual(len(posts), 1)
            record = json.loads(next((tmp / "runs").glob("*/run.json")).read_text(encoding="utf-8"))
            self.assertEqual(record["status"], "published")
            nodes = [e["node"] for e in record["timeline"]]
            # The loop is visible in the timeline: writer -> fact_checker -> writer -> fact_checker.
            self.assertEqual(nodes.count("writer"), 2)
            self.assertEqual(nodes[-1], "publish")
            self.assertEqual(len(record["langsmith_run_ids"]), 2)  # first run + resume after the gate


if __name__ == "__main__":
    unittest.main()
