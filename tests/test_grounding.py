"""Tests for inline citations, grounding verification, and abstention behavior."""

import pytest
from pydantic import ValidationError

from fde_02_2.grounding import answer_with_grounding, verify_response_grounding
from fde_02_2.schemas import CitedClaim, EvidenceChunk, GroundedResponse


def test_answer_with_grounding_emits_citations_and_passes_verification() -> None:
    chunks = [
        EvidenceChunk(
            chunk_id="sec-1",
            source_title="Security Policy",
            text="API tokens expire every 24 hours and require rotation.",
        ),
        EvidenceChunk(
            chunk_id="bill-1",
            source_title="Billing FAQ",
            text="Invoices are generated on the first day of each month.",
        ),
    ]

    response = answer_with_grounding("When do API tokens expire?", chunks)
    assert response.abstained is False
    assert response.abstention_reason is None
    assert "[sec-1]" in response.answer_text
    assert len(response.claims) == 1
    assert response.claims[0].citation_ids == ["sec-1"]

    report = verify_response_grounding(response, chunks)
    assert report.is_grounded is True
    assert report.missing_citation_ids == []
    assert report.unverified_claims == []


def test_answer_with_grounding_abstains_when_evidence_is_missing() -> None:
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

    report = verify_response_grounding(response, chunks)
    assert report.is_grounded is True


def test_verify_grounding_detects_fabricated_citations_and_unsupported_claims() -> None:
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
    assert rep_unsup.unverified_claims == [
        "Database backups run every Sunday at midnight"
    ]


def test_grounded_response_schema_invariants() -> None:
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
        CitedClaim(statement="Duplicate tag", citation_ids=["c-1", "c-1"])
