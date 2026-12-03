"""Abstention precision/recall, hallucination rate, and citation validity evaluation."""

from __future__ import annotations

from typing import Callable

from fde_02_2.grounding import verify_response_grounding
from fde_02_2.schemas import (
    AbstentionEvalCase,
    AbstentionMetrics,
    EvidenceChunk,
    GroundedResponse,
)

GroundedResponder = Callable[[str, list[EvidenceChunk]], GroundedResponse]


def validate_eval_cases(cases: list[AbstentionEvalCase]) -> None:
    """Ensure evaluation case_id values are unique."""
    seen_ids: set[str] = set()
    for case in cases:
        if case.case_id in seen_ids:
            raise ValueError(f"Duplicate case_id in evaluation cases: {case.case_id}")
        seen_ids.add(case.case_id)


def evaluate_abstention_quality(
    cases: list[AbstentionEvalCase],
    responder: GroundedResponder,
    min_support_ratio: float = 0.6,
) -> AbstentionMetrics:
    """Measure abstention precision/recall, hallucination rate, and citation validity."""
    validate_eval_cases(cases)

    total_cases = len(cases)
    answerable_cases = sum(1 for c in cases if c.answerable)
    unanswerable_cases = total_cases - answerable_cases

    predicted_abstentions = 0
    true_abstentions = 0
    hallucinated_answers = 0
    non_abstained_responses = 0
    valid_grounded_responses = 0

    for case in cases:
        response = responder(case.query, case.chunks)
        if response.abstained:
            predicted_abstentions += 1
            if not case.answerable:
                true_abstentions += 1
        else:
            non_abstained_responses += 1
            if not case.answerable:
                hallucinated_answers += 1
            report = verify_response_grounding(
                response,
                case.chunks,
                min_support_ratio=min_support_ratio,
            )
            if report.is_grounded:
                valid_grounded_responses += 1

    abstention_precision = (
        true_abstentions / predicted_abstentions if predicted_abstentions > 0 else 1.0
    )
    abstention_recall = (
        true_abstentions / unanswerable_cases if unanswerable_cases > 0 else 1.0
    )
    hallucinated_answer_rate = (
        hallucinated_answers / unanswerable_cases if unanswerable_cases > 0 else 0.0
    )
    citation_validity_rate = (
        valid_grounded_responses / non_abstained_responses
        if non_abstained_responses > 0
        else 1.0
    )

    return AbstentionMetrics(
        total_cases=total_cases,
        answerable_cases=answerable_cases,
        unanswerable_cases=unanswerable_cases,
        abstention_precision=abstention_precision,
        abstention_recall=abstention_recall,
        hallucinated_answer_rate=hallucinated_answer_rate,
        citation_validity_rate=citation_validity_rate,
    )
