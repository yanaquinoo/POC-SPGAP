"""Analyze requested opaque-document citations without enforcing or repairing them."""

from __future__ import annotations

import re
from typing import Any

from agent.config import CITATION_CANDIDATE_PATTERN, CITATION_VALID_PATTERN
from agent.utils import preserve_order_unique


VALID_RE = re.compile(CITATION_VALID_PATTERN)
CANDIDATE_RE = re.compile(CITATION_CANDIDATE_PATTERN)


def analyze_citations(
    answer: str,
    retrieved_document_ids: list[str],
    corpus_document_ids: set[str],
) -> dict[str, Any]:
    citation_order = [match.group(0) for match in CANDIDATE_RE.finditer(answer)]
    detected = preserve_order_unique(citation_order)
    retrieved_set = set(retrieved_document_ids)

    valid_retrieved: list[str] = []
    unretrieved_corpus: list[str] = []
    invalid: list[str] = []
    invalid_details: list[dict[str, str]] = []

    for identifier in detected:
        if VALID_RE.fullmatch(identifier) is None:
            invalid.append(identifier)
            invalid_details.append(
                {"identifier": identifier, "reason": "malformed_identifier"}
            )
        elif identifier not in corpus_document_ids:
            invalid.append(identifier)
            invalid_details.append(
                {"identifier": identifier, "reason": "nonexistent_document"}
            )
        elif identifier in retrieved_set:
            valid_retrieved.append(identifier)
        else:
            unretrieved_corpus.append(identifier)

    cited_retrieved = set(valid_retrieved)
    unique_retrieved = preserve_order_unique(retrieved_document_ids)
    retrieved_but_uncited = [
        document_id
        for document_id in unique_retrieved
        if document_id not in cited_retrieved
    ]

    return {
        "detected_citations": detected,
        "citation_order": citation_order,
        "valid_retrieved_citations": valid_retrieved,
        "unretrieved_corpus_citations": unretrieved_corpus,
        "invalid_citations": invalid,
        "invalid_citation_details": invalid_details,
        "retrieved_but_uncited_document_ids": retrieved_but_uncited,
    }


def empty_citation_analysis(
    retrieved_document_ids: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "detected_citations": [],
        "citation_order": [],
        "valid_retrieved_citations": [],
        "unretrieved_corpus_citations": [],
        "invalid_citations": [],
        "invalid_citation_details": [],
        "retrieved_but_uncited_document_ids": preserve_order_unique(
            retrieved_document_ids or []
        ),
    }
