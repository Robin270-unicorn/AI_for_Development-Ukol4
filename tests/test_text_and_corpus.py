import re
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from content_studio.corpus import CorpusIndex, load_corpus
from content_studio.schemas import outline_model
from content_studio.text import (
    citation_ids,
    normalize_citations,
    remove_sentences,
    shorten_title,
    slugify,
    title_case,
    split_sentences,
    to_footnotes,
    word_count,
)

ROOT = Path(__file__).resolve().parent.parent


class TextTest(unittest.TestCase):
    def test_normalize_citations(self):
        self.assertEqual(normalize_citations("Damp pile. [S2]"), "Damp pile [S2].")
        self.assertEqual(normalize_citations("Hot [S1, S3]."), "Hot [S1][S3].")
        self.assertEqual(normalize_citations("A [S1] [S2]."), "A [S1][S2].")
        self.assertEqual(citation_ids("x [S1][S12] y [S1]"), ["S1", "S12", "S1"])

    def test_split_sentences_keeps_abbreviations_and_skips_headings(self):
        body = "## Head\nThe U.S. EPA says so [S1]. Next one [S2]!\n- A bullet item."
        self.assertEqual(
            split_sentences(body), ["The U.S. EPA says so [S1].", "Next one [S2]!", "- A bullet item."]
        )

    def test_remove_sentences(self):
        body = "Keep this [S1]. Drop this [S2]. Keep that."
        self.assertEqual(remove_sentences(body, ["Drop this [S2]."]), "Keep this [S1]. Keep that.")

    def test_word_count_ignores_citations_and_headings(self):
        self.assertEqual(word_count("# Title\n\nOne two [S1] three."), 3)

    def test_slugify(self):
        self.assertEqual(slugify("Home Composting: A Beginner’s Guide!"), "home-composting-a-beginners-guide")
        self.assertEqual(slugify("Kompostování v bytě"), "kompostovani-v-byte")
        self.assertLessEqual(len(slugify("word " * 40)), 60)

    def test_title_helpers(self):
        self.assertEqual(title_case("home composting for beginners: a guide"),
                         "Home Composting for Beginners: A Guide")
        self.assertEqual(title_case("Keep iPhone Case"), "Keep iPhone Case")
        self.assertEqual(
            shorten_title("Home Composting for Beginners: Choosing a Method and Getting It Right"),
            "Home Composting for Beginners",
        )
        long_plain = "Everything you need to know about building and keeping a compost pile at home"
        short = shorten_title(long_plain)
        self.assertLessEqual(len(short), 60)
        self.assertFalse(short.split()[-1] in {"and", "a", "at"})
        self.assertEqual(slugify("Home Composting for Beginners", drop_small_words=True),
                         "home-composting-beginners")

    def test_footnotes_list_only_cited_known_sources(self):
        sources = [
            {"id": "S1", "doc_title": "Basics", "heading": "Moisture", "file": "a.md", "path": "corpus/a.md"},
            {"id": "S2", "doc_title": "Hot", "heading": "Size", "file": "b.md", "path": "corpus/b.md"},
        ]
        out = to_footnotes("Damp [S1]. Bogus [S9].", sources)
        self.assertIn("Damp [^S1].", out)
        self.assertNotIn("S9", out)
        self.assertIn('[^S1]: *Basics*, section "Moisture" (`corpus/a.md`)', out)
        self.assertNotIn("[^S2]:", out)

    def test_outline_schema_rejects_unknown_source(self):
        model = outline_model(["S1", "S2"])
        section = {"heading": "h", "purpose": "p", "key_claims": [{"claim": "c", "source_ids": ["S7"]}]}
        with self.assertRaises(ValidationError):
            model.model_validate({"working_title": "t", "angle": "a", "sections": [section] * 3})


class WordEmbedder:
    """Bag-of-words vectors over a fixed vocabulary; counts calls."""

    name = "fake-bow"

    def __init__(self):
        self.document_calls = 0
        self.vocab = ["worm", "bokashi", "temperature", "hot", "smell", "brown", "green", "moisture"]

    def _vec(self, text):
        words = re.findall(r"[a-z]+", text.lower())
        return [sum(w.startswith(v) for w in words) + 0.01 for v in self.vocab]

    def embed_documents(self, texts):
        self.document_calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class CorpusTest(unittest.TestCase):
    def test_sample_corpus_chunks_by_section(self):
        chunks = load_corpus(ROOT / "corpus")
        self.assertGreaterEqual(len(chunks), 25)
        self.assertNotIn("README.md", {c.file for c in chunks})
        moisture = [c for c in chunks if c.heading == "Moisture"]
        self.assertEqual(moisture[0].file, "02-composting-basics.md")
        self.assertIn("wrung-out sponge", moisture[0].text)

    def test_search_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            emb = WordEmbedder()
            index_path = Path(tmp) / "index.json"
            index = CorpusIndex(ROOT / "corpus", emb, index_path).build()
            hits = index.search("worm worms bin", k=2)
            self.assertEqual(hits[0]["metadata"]["file"], "05-vermicomposting.md")
            self.assertEqual(len(hits), 2)
            CorpusIndex(ROOT / "corpus", emb, index_path).build()
            self.assertEqual(emb.document_calls, 1)  # second build used the cache


if __name__ == "__main__":
    unittest.main()
