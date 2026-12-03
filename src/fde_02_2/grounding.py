"""Grounded answering with inline citations, abstention, and grounding verification."""

from __future__ import annotations

import math
import re

from fde_02_2.schemas import (
    CitedClaim,
    EvidenceChunk,
    GroundedResponse,
    GroundingReport,
)

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "with",
}


def _content_tokens(text: str) -> set[str]:
    """Extract normalized non-stopword alphanumeric/underscore tokens."""
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    return {tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1}


def claim_support_ratio(statement: str, evidence_texts: list[str]) -> float:
    """Return fraction of statement content tokens present in the cited evidence texts."""
    claim_tokens = _content_tokens(statement)
    if not claim_tokens:
        return 0.0
    evidence_tokens: set[str] = set()
    for text in evidence_texts:
        evidence_tokens.update(_content_tokens(text))
    if not evidence_tokens:
        return 0.0
    supported = claim_tokens.intersection(evidence_tokens)
    return len(supported) / len(claim_tokens)


def render_inline_citations(claims: list[CitedClaim]) -> str:
    """Format cited claims into prose with inline [chunk_id] citations."""
    rendered_parts: list[str] = []
    for claim in claims:
        tags = "".join(f"[{cid}]" for cid in claim.citation_ids)
        clean_stmt = claim.statement.rstrip(". ")
        rendered_parts.append(f"{clean_stmt} {tags}.")
    return " ".join(rendered_parts)


def verify_response_grounding(
    response: GroundedResponse,
    chunks: list[EvidenceChunk],
    min_support_ratio: float = 0.6,
) -> GroundingReport:
    """Verify citation existence and claim-level lexical support against retrieved chunks."""
    if not math.isfinite(min_support_ratio) or not (0.0 <= min_support_ratio <= 1.0):
        raise ValueError("min_support_ratio must be finite and within [0.0, 1.0]")

    if response.abstained:
        return GroundingReport(
            is_grounded=True,
            unverified_claims=[],
            missing_citation_ids=[],
        )

    chunk_map = {chunk.chunk_id: chunk for chunk in chunks}
    missing_ids: list[str] = []
    unverified: list[str] = []

    for claim in response.claims:
        claim_missing = [cid for cid in claim.citation_ids if cid not in chunk_map]
        if claim_missing:
            for cid in claim_missing:
                if cid not in missing_ids:
                    missing_ids.append(cid)
            unverified.append(claim.statement)
            continue

        cited_texts = [chunk_map[cid].text for cid in claim.citation_ids]
        ratio = claim_support_ratio(claim.statement, cited_texts)
        if ratio < min_support_ratio:
            unverified.append(claim.statement)

    return GroundingReport(
        is_grounded=(len(missing_ids) == 0 and len(unverified) == 0),
        unverified_claims=unverified,
        missing_citation_ids=missing_ids,
    )


def answer_with_grounding(
    query: str,
    chunks: list[EvidenceChunk],
    min_query_support: float = 0.5,
    max_claims: int = 2,
) -> GroundedResponse:
    """Generate a source-linked response or abstain when retrieved chunks lack evidence."""
    if not query.strip():
        raise ValueError("query must not be empty")
    if not math.isfinite(min_query_support) or not (0.0 <= min_query_support <= 1.0):
        raise ValueError("min_query_support must be finite and within [0.0, 1.0]")
    if max_claims < 1:
        raise ValueError("max_claims must be at least 1")

    seen_ids: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk_id in retrieved chunks: {chunk.chunk_id}")
        seen_ids.add(chunk.chunk_id)

    scored_chunks: list[tuple[float, str, EvidenceChunk]] = []
    for chunk in chunks:
        ratio = claim_support_ratio(query, [chunk.text])
        if ratio >= min_query_support:
            scored_chunks.append((ratio, chunk.chunk_id, chunk))

    if not scored_chunks:
        return GroundedResponse(
            abstained=True,
            answer_text="Insufficient evidence in retrieved documents to answer this query.",
            claims=[],
            abstention_reason="No retrieved chunk met the minimum query support threshold.",
        )

    scored_chunks.sort(key=lambda item: (-item[0], item[1]))
    selected = [item[2] for item in scored_chunks[:max_claims]]

    claims: list[CitedClaim] = []
    for chunk in selected:
        first_sentence = chunk.text.split(".")[0].strip() or chunk.text.strip()
        claims.append(
            CitedClaim(
                statement=first_sentence,
                citation_ids=[chunk.chunk_id],
            )
        )

    return GroundedResponse(
        abstained=False,
        answer_text=render_inline_citations(claims),
        claims=claims,
        abstention_reason=None,
    )
