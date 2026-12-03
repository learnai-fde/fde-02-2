"""Tests for abstention precision, abstention recall, and citation validity evaluation."""

import pytest

from fde_02_2.evals import evaluate_abstention_quality
from fde_02_2.grounding import answer_with_grounding
from fde_02_2.schemas import (
    AbstentionEvalCase,
    AbstentionMetrics,
    CitedClaim,
    EvidenceChunk,
    GroundedResponse,
)


def test_evaluate_abstention_quality_on_mixed_cases() -> None:
    chunk_auth = EvidenceChunk(
        chunk_id="auth-1",
        source_title="Auth Guide",
        text="SSO sessions expire after 12 hours of inactivity.",
    )
    cases = [
        AbstentionEvalCase(
            case_id="c1",
            query="How long before SSO sessions expire?",
            chunks=[chunk_auth],
            answerable=True,
        ),
        AbstentionEvalCase(
            case_id="c2",
            query="What is the FedRAMP authorization boundary?",
            chunks=[chunk_auth],
            answerable=False,
        ),
    ]

    metrics = evaluate_abstention_quality(cases, answer_with_grounding, min_support_ratio=0.6)
    assert metrics.total_cases == 2
    assert metrics.answerable_cases == 1
    assert metrics.unanswerable_cases == 1
    assert metrics.abstention_precision == pytest.approx(1.0)
    assert metrics.abstention_recall == pytest.approx(1.0)
    assert metrics.hallucinated_answer_rate == pytest.approx(0.0)
    assert metrics.citation_validity_rate == pytest.approx(1.0)


def test_evaluate_abstention_quality_all_answerable_and_all_unanswerable() -> None:
    chunk = EvidenceChunk(
        chunk_id="c-1",
        source_title="Runbook",
        text="Worker queue drains every 5 minutes.",
    )
    all_answerable = [
        AbstentionEvalCase(
            case_id="a1",
            query="How often does the worker queue drain?",
            chunks=[chunk],
            answerable=True,
        )
    ]
    ans_metrics = evaluate_abstention_quality(all_answerable, answer_with_grounding)
    assert ans_metrics.answerable_cases == 1
    assert ans_metrics.unanswerable_cases == 0
    assert ans_metrics.abstention_recall == pytest.approx(1.0)
    assert ans_metrics.hallucinated_answer_rate == pytest.approx(0.0)

    all_unanswerable = [
        AbstentionEvalCase(
            case_id="u1",
            query="What is the disaster recovery RTO?",
            chunks=[chunk],
            answerable=False,
        )
    ]
    unans_metrics = evaluate_abstention_quality(all_unanswerable, answer_with_grounding)
    assert unans_metrics.answerable_cases == 0
    assert unans_metrics.unanswerable_cases == 1
    assert unans_metrics.abstention_precision == pytest.approx(1.0)
    assert unans_metrics.abstention_recall == pytest.approx(1.0)
    assert unans_metrics.citation_validity_rate == pytest.approx(1.0)

    with pytest.raises(Exception):
        AbstentionMetrics(
            total_cases=1,
            answerable_cases=0,
            unanswerable_cases=1,
            abstention_precision=0.5,
            abstention_recall=1.0,
            hallucinated_answer_rate=0.0,
            citation_validity_rate=1.0,
        )


def test_evaluate_abstention_quality_detects_hallucinations_and_over_refusal() -> None:
    chunk = EvidenceChunk(
        chunk_id="c-1",
        source_title="Notes",
        text="Service SLA uptime target is 99.9 percent.",
    )
    cases = [
        AbstentionEvalCase(
            case_id="ans-1",
            query="What is the SLA uptime target?",
            chunks=[chunk],
            answerable=True,
        ),
        AbstentionEvalCase(
            case_id="unans-1",
            query="What is the on-call phone number?",
            chunks=[chunk],
            answerable=False,
        ),
    ]

    def inverted_responder(query: str, _chunks: list[EvidenceChunk]) -> GroundedResponse:
        if "SLA" in query:
            return GroundedResponse(
                abstained=True,
                answer_text="Refused.",
                abstention_reason="Over-conservative refusal",
            )
        return GroundedResponse(
            abstained=False,
            answer_text="Call 555-0199 [fake-id].",
            claims=[CitedClaim(statement="Call 555-0199", citation_ids=["fake-id"])],
        )

    metrics = evaluate_abstention_quality(cases, inverted_responder, min_support_ratio=0.6)
    assert metrics.abstention_precision == pytest.approx(0.0)
    assert metrics.abstention_recall == pytest.approx(0.0)
    assert metrics.hallucinated_answer_rate == pytest.approx(1.0)
    assert metrics.citation_validity_rate == pytest.approx(0.0)


def test_evaluate_abstention_quality_rejects_duplicate_case_ids() -> None:
    chunk = EvidenceChunk(chunk_id="c-1", source_title="Doc", text="Sample text.")
    dup_cases = [
        AbstentionEvalCase(case_id="dup-1", query="Q1", chunks=[chunk], answerable=True),
        AbstentionEvalCase(case_id="dup-1", query="Q2", chunks=[chunk], answerable=False),
    ]
    with pytest.raises(ValueError):
        evaluate_abstention_quality(dup_cases, answer_with_grounding)


def test_evaluate_abstention_quality_empty_cases() -> None:
    metrics = evaluate_abstention_quality([], answer_with_grounding)
    assert metrics.total_cases == 0
    assert metrics.answerable_cases == 0
    assert metrics.unanswerable_cases == 0
    assert metrics.abstention_precision == pytest.approx(1.0)
    assert metrics.abstention_recall == pytest.approx(1.0)
    assert metrics.hallucinated_answer_rate == pytest.approx(0.0)
    assert metrics.citation_validity_rate == pytest.approx(1.0)
