"""Module 02.2: Citations, Grounding & Abstention."""

from fde_02_2.evals import evaluate_abstention_quality
from fde_02_2.grounding import (
    answer_with_grounding,
    claim_support_ratio,
    render_inline_citations,
    verify_response_grounding,
)
from fde_02_2.schemas import (
    AbstentionEvalCase,
    AbstentionMetrics,
    CitedClaim,
    EvidenceChunk,
    GroundedResponse,
    GroundingReport,
)

__all__ = [
    "AbstentionEvalCase",
    "AbstentionMetrics",
    "CitedClaim",
    "EvidenceChunk",
    "GroundedResponse",
    "GroundingReport",
    "answer_with_grounding",
    "claim_support_ratio",
    "evaluate_abstention_quality",
    "render_inline_citations",
    "verify_response_grounding",
]
