"""Test doubles: a scripted model and a fixed search function.

They exercise the graph's routing, state handling and deterministic checks
without Ollama. They say nothing about the quality of real model output.
"""

from __future__ import annotations

import re

from content_studio.schemas import ResearchPlan, SeoMeta

DOCS = [
    ("basics.md#1", "basics.md", "Composting basics", "Greens and browns",
     "Greens are rich in nitrogen and browns are rich in carbon."),
    ("basics.md#2", "basics.md", "Composting basics", "Moisture",
     "A pile should feel as damp as a wrung-out sponge."),
    ("hot.md#1", "hot.md", "Hot composting", "Temperature",
     "A hot pile can reach 55 to 65 degrees Celsius."),
]


def fake_search(query: str, k: int) -> list[dict]:
    words = set(re.findall(r"\w+", query.lower()))
    scored = []
    for chunk_id, file, title, heading, text in DOCS:
        overlap = len(words & set(re.findall(r"\w+", (heading + " " + text).lower())))
        scored.append((overlap + 0.1, chunk_id, file, title, heading, text))
    scored.sort(reverse=True)
    return [
        {"page_content": text,
         "metadata": {"chunk_id": cid, "file": file, "doc_title": title, "heading": heading, "score": score}}
        for score, cid, file, title, heading, text in scored[:k]
    ]


def section_name(user: str) -> str:
    return re.search(r"^SECTION \d+: (.+)$", user, flags=re.MULTILINE).group(1)


class FakeModels:
    """Scripted agents. Override attributes to change one agent's behaviour."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []
        self.writer_fix = True  # whether a revision removes the bad sentence
        self.editor = self.echo_editor
        self.seo_answers: list[dict] = []  # scripted SEO outputs, used in order
        self.fact_check_prompts: list[str] = []

    # --- structured agents -------------------------------------------------
    def structured(self, role, schema, system, user):
        self.calls.append((role, user))
        if role == "researcher":
            return ResearchPlan(queries=["greens and browns", "hot compost temperature"])
        if role == "outliner":
            ids = re.findall(r"^\[(S\d+)\]", user, flags=re.MULTILINE)
            return schema.model_validate(
                {
                    "working_title": "Composting at home",
                    "angle": "Start simple.",
                    "sections": [
                        {"heading": "1. What goes in", "purpose": "materials",
                         "key_claims": [{"claim": "greens and browns", "source_ids": [ids[0]]}]},
                        {"heading": "Heat", "purpose": "temperature",
                         "key_claims": [{"claim": "55 to 65 C", "source_ids": [ids[-1]]}]},
                        {"heading": "Next steps", "purpose": "wrap up",
                         "key_claims": [{"claim": "damp pile", "source_ids": [ids[1]]}]},
                    ],
                }
            )
        if role == "fact_checker":
            verdicts = []
            self.fact_check_prompts.append(user)
            for n, sentence in re.findall(r"^(\d+)\. (.+)$", user, flags=re.MULTILINE):
                if "magic" in sentence or "100%" in sentence:
                    v = "unsupported"
                elif "[S" in sentence:
                    v = "supported"
                else:
                    v = "not_a_claim"
                verdicts.append({"sentence_no": int(n), "evidence": "fake", "verdict": v})
            return schema.model_validate({"verdicts": verdicts})
        if role == "seo":
            if self.seo_answers:
                return SeoMeta(**self.seo_answers.pop(0))
            return SeoMeta(
                title="Home Composting: A Beginner's Guide",
                meta_description="Learn how to balance greens and browns, keep a pile damp and get it hot "
                "enough to work, with sources for every claim.",
                tags=["Composting", "garden", "composting"],
                keywords=["home composting", "compost for beginners", "hot compost"],
                slug="Home Composting Guide!",
            )
        raise AssertionError(f"unexpected structured role {role}")

    # --- text agents -------------------------------------------------------
    def text(self, role, system, user):
        self.calls.append((role, user))
        if role == "writer":
            name = section_name(user)
            revising = "FACT-CHECKER NOTES" in user
            ids = re.findall(r"^\[(S\d+)\]", user.split("SOURCES:", 1)[1], flags=re.MULTILINE)
            if name == "Heat":
                good = f"A hot pile can reach 55 to 65 degrees Celsius [{ids[0]}]."
                if revising and self.writer_fix:
                    return good
                return f"{good} Turning it adds magic energy [{ids[0]}]."
            return f"## {name}\nThis part is about {name.lower()} [{ids[0]}]. Let's begin."
        if role == "editor":
            return self.editor(user)
        raise AssertionError(f"unexpected text role {role}")

    @staticmethod
    def draft_from(user: str) -> str:
        return user.split("DRAFT:\n\n", 1)[1].split("\n\nReturn the complete edited post.", 1)[0]

    def echo_editor(self, user: str) -> str:
        return self.draft_from(user)

    def count(self, role: str) -> int:
        return sum(1 for r, _ in self.calls if r == role)
