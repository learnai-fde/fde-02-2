"""Pydantic schemas for evidence chunks, cited claims, grounded responses, and evals."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _require_finite(value: float, field_name: str) -> float:
    """Reject NaN and infinite floating-point values."""
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    return value


def _require_non_blank(value: str, field_name: str) -> str:
    """Reject strings containing only whitespace."""
    if not value.strip():
        raise ValueError(f"{field_name} must not be blank")
    return value


class EvidenceChunk(BaseModel):
    """Retrieved evidence passage available to ground an answer."""

    model_config = ConfigDict(extra="forbid", strict=True)

    chunk_id: str = Field(min_length=1)
    source_title: str = Field(min_length=1)
    text: str = Field(min_length=1)

    @field_validator("chunk_id", "source_title", "text")
    @classmethod
    def _validate_non_blank_fields(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)


class CitedClaim(BaseModel):
    """Single factual claim linked to one or more retrieved chunk IDs."""

    model_config = ConfigDict(extra="forbid", strict=True)

    statement: str = Field(min_length=1)
    citation_ids: list[str] = Field(min_length=1)

    @field_validator("statement")
    @classmethod
    def _validate_statement(cls, value: str) -> str:
        return _require_non_blank(value, "statement")

    @field_validator("citation_ids")
    @classmethod
    def _validate_citation_ids(cls, values: list[str]) -> list[str]:
        if any(not cid.strip() for cid in values):
            raise ValueError("citation_ids must not contain empty strings")
        if len(values) != len(set(values)):
            raise ValueError("citation_ids must be unique")
        return values


class GroundedResponse(BaseModel):
    """Structured answer with inline citations or explicit abstention."""

    model_config = ConfigDict(extra="forbid", strict=True)

    abstained: bool
    answer_text: str = Field(min_length=1)
    claims: list[CitedClaim] = Field(default_factory=list)
    abstention_reason: str | None = None

    @field_validator("answer_text")
    @classmethod
    def _validate_answer_text(cls, value: str) -> str:
        return _require_non_blank(value, "answer_text")

    @model_validator(mode="after")
    def _validate_abstention_state(self) -> "GroundedResponse":
        if self.abstained:
            if self.claims:
                raise ValueError("Abstained responses must not include claims")
            if not self.abstention_reason or not self.abstention_reason.strip():
                raise ValueError("Abstained responses must include abstention_reason")
        else:
            if not self.claims:
                raise ValueError("Non-abstained responses must include at least one claim")
            if self.abstention_reason is not None:
                raise ValueError("Non-abstained responses must not set abstention_reason")
        return self


class GroundingReport(BaseModel):
    """Verification report checking citation existence, claim support, and answer text."""

    model_config = ConfigDict(extra="forbid", strict=True)

    is_grounded: bool
    unverified_claims: list[str]
    missing_citation_ids: list[str]


class AbstentionEvalCase(BaseModel):
    """Evaluation case labeled as answerable or unanswerable from provided chunks."""

    model_config = ConfigDict(extra="forbid", strict=True)

    case_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    chunks: list[EvidenceChunk]
    answerable: bool

    @field_validator("case_id", "query")
    @classmethod
    def _validate_non_blank(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)


class AbstentionMetrics(BaseModel):
    """Aggregated abstention precision, recall, hallucination, and citation validity metrics."""

    model_config = ConfigDict(extra="forbid", strict=True)

    total_cases: int = Field(ge=0)
    answerable_cases: int = Field(ge=0)
    unanswerable_cases: int = Field(ge=0)
    abstention_precision: float = Field(ge=0.0, le=1.0)
    abstention_recall: float = Field(ge=0.0, le=1.0)
    hallucinated_answer_rate: float = Field(ge=0.0, le=1.0)
    citation_validity_rate: float = Field(ge=0.0, le=1.0)

    @field_validator(
        "abstention_precision",
        "abstention_recall",
        "hallucinated_answer_rate",
        "citation_validity_rate",
    )
    @classmethod
    def _validate_finite_metrics(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Metric values must be finite")
        return value

    @model_validator(mode="after")
    def _validate_consistency(self) -> "AbstentionMetrics":
        if self.total_cases != self.answerable_cases + self.unanswerable_cases:
            raise ValueError("total_cases must equal answerable_cases + unanswerable_cases")
        if self.unanswerable_cases == 0:
            if not math.isclose(self.abstention_recall, 1.0):
                raise ValueError("abstention_recall must be 1.0 when unanswerable_cases == 0")
            if not math.isclose(self.hallucinated_answer_rate, 0.0):
                raise ValueError(
                    "hallucinated_answer_rate must be 0.0 when unanswerable_cases == 0"
                )
        if self.answerable_cases == 0:
            if not math.isclose(self.abstention_precision, 1.0):
                raise ValueError("abstention_precision must be 1.0 when answerable_cases == 0")
        if self.total_cases == 0:
            if not math.isclose(self.abstention_precision, 1.0):
                raise ValueError("abstention_precision must be 1.0 when total_cases == 0")
            if not math.isclose(self.citation_validity_rate, 1.0):
                raise ValueError("citation_validity_rate must be 1.0 when total_cases == 0")
        return self
