"""Structured outputs requested from the agents.

The JSON Schema of each model is sent to Ollama's `format` field, so decoding is
constrained to valid JSON of the right shape. Source ids are an enum built from
the ids the Researcher actually found, so an agent cannot cite a source that
does not exist.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, create_model


class ResearchPlan(BaseModel):
    queries: list[str] = Field(
        min_length=2, max_length=5, description="Distinct search queries for the corpus"
    )


def outline_model(source_ids: list[str]) -> type[BaseModel]:
    source_id = Literal[tuple(source_ids)]  # type: ignore[valid-type]
    claim = create_model(
        "OutlineClaim",
        claim=(str, Field(description="One factual claim the section will make")),
        source_ids=(list[source_id], Field(min_length=1, max_length=3)),
    )
    section = create_model(
        "OutlineSection",
        heading=(str, Field(description="Section heading, without #")),
        purpose=(str, Field(description="What this section does for the reader")),
        key_claims=(list[claim], Field(min_length=1, max_length=4)),
    )
    return create_model(
        "Outline",
        working_title=(str, ...),
        angle=(str, Field(description="The post's angle in one sentence")),
        sections=(list[section], Field(min_length=3, max_length=6)),
    )


class SentenceVerdict(BaseModel):
    sentence_no: int
    evidence: str = Field(
        description="Short quote from the cited source that supports the sentence, or why none does"
    )
    verdict: Literal["supported", "unsupported", "not_a_claim"]


class FactCheckReport(BaseModel):
    verdicts: list[SentenceVerdict]


class SeoMeta(BaseModel):
    title: str = Field(description="SEO title, at most 60 characters")
    meta_description: str = Field(description="Meta description, 120 to 155 characters")
    tags: list[str] = Field(min_length=3, max_length=6)
    keywords: list[str] = Field(min_length=3, max_length=8)
    slug: str = Field(description="lowercase-words-joined-by-hyphens")
