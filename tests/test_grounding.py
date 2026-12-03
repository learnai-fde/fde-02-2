"""Tests for inline citations, grounding verification, and abstention behavior."""

import math
import pytest
from pydantic import ValidationError

from fde_02_2.grounding import (
    answer_with_grounding,
    render_abstention_text,
    verify_response_grounding,
)
from fde_02_2.schemas import (
    AbstentionMetrics,
    CitedClaim,
    EvidenceChunk,
    GroundedResponse,
)


def test_answer_with_grounding_preserves_full_chunk_text_and_citations() -> None:
    chunks = [
        EvidenceChunk(
            chunk_id="sec-1",
            source_title="Security Policy",
            text="TLS v1.3 is required; tokens expire every 24 hours.",
        ),
        EvidenceChunk(
            chunk_id="bill-1",
            source_title="Billing FAQ",
            text="Invoices are generated on the first day of each month.",
        ),
    ]

    response = answer_with_grounding("When do TLS tokens expire?", chunks)
    assert response.abstained is False
    assert response.abstention_reason is None
    assert "[sec-1]" in response.answer_text
    assert len(response.claims) == 1
    assert response.claims[0].statement == "TLS v1.3 is required; tokens expire every 24 hours."
    assert response.claims[0].citation_ids == ["sec-1"]

    report = verify_response_grounding(response, chunks)
    assert report.is_grounded is True
    assert report.missing_citation_ids == []
    assert report.unverified_claims == []


def test_answer_with_grounding_abstains_and_verifies_consistent_abstention_text() -> None:
    chunks = [
        EvidenceChunk(
            chunk_id="bill-1",
            source_title="Billing FAQ",
            text="Invoices are generated on the first day of each month.",
        )
    ]

    response = answer_with_grounding("What is the SOC2 audit retention period?", chunks)
    assert response.abstained is True
    assert response.claims == []
    assert response.abstention_reason is not None
    assert "Billing FAQ" in response.answer_text

    report = verify_response_grounding(response, chunks)
    assert report.is_grounded is True

    mismatched_abstention = GroundedResponse(
        abstained=True,
        answer_text="Abstaining for an unrelated reason.",
        claims=[],
        abstention_reason=response.abstention_reason,
    )
    bad_report = verify_response_grounding(mismatched_abstention, chunks)
    assert bad_report.is_grounded is False
    assert bad_report.unverified_claims == ["Abstaining for an unrelated reason."]
    assert render_abstention_text("Missing policy", chunks).startswith("Abstaining (Missing policy")


def test_verify_grounding_detects_fabricated_citations_unsupported_and_extra_text() -> None:
    chunks = [
        EvidenceChunk(
            chunk_id="doc-1",
            source_title="Runbook",
            text="Restart the worker queue when memory usage exceeds 85 percent.",
        )
    ]

    fabricated = GroundedResponse(
        abstained=False,
        answer_text="Worker queue restarts automatically [doc-99].",
        claims=[
            CitedClaim(
                statement="Worker queue restarts automatically",
                citation_ids=["doc-99"],
            )
        ],
    )
    rep_fab = verify_response_grounding(fabricated, chunks)
    assert rep_fab.is_grounded is False
    assert rep_fab.missing_citation_ids == ["doc-99"]

    unsupported = GroundedResponse(
        abstained=False,
        answer_text="Database backups run every Sunday at midnight [doc-1].",
        claims=[
            CitedClaim(
                statement="Database backups run every Sunday at midnight",
                citation_ids=["doc-1"],
            )
        ],
    )
    rep_unsup = verify_response_grounding(unsupported, chunks)
    assert rep_unsup.is_grounded is False
    assert rep_unsup.missing_citation_ids == []
    assert "Database backups run every Sunday at midnight" in rep_unsup.unverified_claims

    extra_prose = GroundedResponse(
        abstained=False,
        answer_text=(
            "Restart the worker queue when memory usage exceeds 85 percent [doc-1]. "
            "Unverified extra note."
        ),
        claims=[
            CitedClaim(
                statement="Restart the worker queue when memory usage exceeds 85 percent",
                citation_ids=["doc-1"],
            )
        ],
    )
    rep_extra = verify_response_grounding(extra_prose, chunks)
    assert rep_extra.is_grounded is False
    assert extra_prose.answer_text in rep_extra.unverified_claims


def test_verify_grounding_rejects_duplicate_evidence_ids() -> None:
    dup_chunks = [
        EvidenceChunk(chunk_id="c-1", source_title="Doc A", text="First text."),
        EvidenceChunk(chunk_id="c-1", source_title="Doc B", text="Second text."),
    ]
    resp = GroundedResponse(
        abstained=False,
        answer_text="First text [c-1].",
        claims=[CitedClaim(statement="First text", citation_ids=["c-1"])],
    )
    with pytest.raises(ValueError):
        verify_response_grounding(resp, dup_chunks)


def test_schema_invariants_and_metric_consistency() -> None:
    with pytest.raises(ValidationError):
        GroundedResponse(
            abstained=True,
            answer_text="Cannot answer.",
            claims=[CitedClaim(statement="Fact", citation_ids=["c-1"])],
            abstention_reason="Missing evidence",
        )
    with pytest.raises(ValidationError):
        GroundedResponse(
            abstained=False,
            answer_text="Answered.",
            claims=[],
        )
    with pytest.raises(ValidationError):
        CitedClaim(statement="   ", citation_ids=["c-1"])
    with pytest.raises(ValidationError):
        CitedClaim(statement="Duplicate tag", citation_ids=["c-1", "c-1"])
    with pytest.raises(ValidationError):
        AbstentionMetrics(
            total_cases=2,
            answerable_cases=1,
            unanswerable_cases=0,
            abstention_precision=1.0,
            abstention_recall=1.0,
            hallucinated_answer_rate=0.0,
            citation_validity_rate=1.0,
        )
    with pytest.raises(ValidationError):
        AbstentionMetrics(
            total_cases=10,
            answerable_cases=10,
            unanswerable_cases=0,
            abstention_precision=1.0,
            abstention_recall=0.2,
            hallucinated_answer_rate=0.0,
            citation_validity_rate=1.0,
        )
    for bad_val in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValidationError):
            AbstentionMetrics(
                total_cases=0,
                answerable_cases=0,
                unanswerable_cases=0,
                abstention_precision=bad_val,
                abstention_recall=1.0,
                hallucinated_answer_rate=0.0,
                citation_validity_rate=1.0,
            )
