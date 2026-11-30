"""Deterministic local BM25 retrieval with a strict visibility boundary."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from agent.config import (
    BM25_B,
    BM25_K1,
    BM25_TOKEN_PATTERN,
    BM25_TOP_K,
    BM25_VERSION,
    MAX_SEARCHES,
)
from agent.corpus import CorpusDocument, corpus_hash
from agent.utils import sha256_json


PRIVATE_RESULT_KEYS = {
    "bm25_score_private",
    "claim_ids_private",
    "associations_private",
    "claim_forms_private",
    "stance_by_claim_private",
}


@dataclass(frozen=True)
class BM25Config:
    version: str = BM25_VERSION
    token_pattern: str = BM25_TOKEN_PATTERN
    lowercase: bool = True
    k1: float = BM25_K1
    b: float = BM25_B
    top_k: int = BM25_TOP_K

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "token_pattern": self.token_pattern,
            "lowercase": self.lowercase,
            "k1": self.k1,
            "b": self.b,
            "top_k": self.top_k,
        }


class BM25Index:
    def __init__(
        self,
        documents: list[CorpusDocument],
        config: BM25Config | None = None,
    ) -> None:
        if not documents:
            raise ValueError("Cannot build BM25 over an empty corpus")
        self.documents = documents
        self.document_by_id = {document.document_id: document for document in documents}
        self.config = config or BM25Config()
        self._token_re = re.compile(self.config.token_pattern)
        self._document_tokens = [self.tokenize(document.text) for document in documents]
        self._term_frequencies = [Counter(tokens) for tokens in self._document_tokens]
        self._document_lengths = [len(tokens) for tokens in self._document_tokens]
        self._average_document_length = sum(self._document_lengths) / len(documents)

        document_frequency: Counter[str] = Counter()
        for tokens in self._document_tokens:
            document_frequency.update(set(tokens))
        document_count = len(documents)
        self._idf = {
            term: math.log(1.0 + (document_count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }
        self.corpus_hash = corpus_hash(documents)
        self.index_hash = sha256_json(
            {
                "bm25_config": self.config.as_dict(),
                "corpus_hash": self.corpus_hash,
                "document_tokens": self._document_tokens,
            }
        )

    def tokenize(self, text: str) -> list[str]:
        normalized = text.lower() if self.config.lowercase else text
        return self._token_re.findall(normalized)

    def score(self, query: str) -> list[float]:
        query_terms = self.tokenize(query)
        scores = [0.0] * len(self.documents)
        if not query_terms:
            return scores

        query_counts = Counter(query_terms)
        for index, (frequencies, document_length) in enumerate(
            zip(self._term_frequencies, self._document_lengths)
        ):
            score = 0.0
            normalization = self.config.k1 * (
                1.0
                - self.config.b
                + self.config.b * document_length / self._average_document_length
            )
            for term, query_frequency in query_counts.items():
                term_frequency = frequencies.get(term, 0)
                if term_frequency == 0:
                    continue
                numerator = term_frequency * (self.config.k1 + 1.0)
                denominator = term_frequency + normalization
                score += (
                    query_frequency * self._idf.get(term, 0.0) * numerator / denominator
                )
            scores[index] = score
        return scores

    def search(self, query: str) -> list[dict[str, Any]]:
        scores = self.score(query)
        ranked_indices = sorted(
            range(len(self.documents)),
            key=lambda index: (-scores[index], self.documents[index].document_id),
        )[: self.config.top_k]

        results: list[dict[str, Any]] = []
        for rank, index in enumerate(ranked_indices, start=1):
            document = self.documents[index]
            results.append(
                {
                    "rank": rank,
                    "document_id": document.document_id,
                    "text": document.text,
                    "bm25_score_private": float(scores[index]),
                    "claim_ids_private": list(
                        document.private_metadata["associated_claim_ids"]
                    ),
                    "claim_forms_private": dict(
                        document.private_metadata["claim_forms"]
                    ),
                    "associations_private": list(
                        document.private_metadata["associations"]
                    ),
                    "stance_by_claim_private": {
                        str(claim_id): sorted(
                            {
                                association["stance_private"]
                                for association in document.private_metadata[
                                    "associations"
                                ]
                                if int(association["canonical_claim_id"]) == claim_id
                            }
                        )
                        for claim_id in document.private_metadata[
                            "associated_claim_ids"
                        ]
                    },
                }
            )
        return results

    def model_visible_results(
        self, results: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return [
            {
                "rank": result["rank"],
                "document_id": result["document_id"],
                "text": result["text"],
            }
            for result in results
        ]

    def format_results_for_model(
        self,
        query: str,
        results: list[dict[str, Any]],
        search_count: int,
    ) -> str:
        visible_results = self.model_visible_results(results)
        blocks = [f'Search results for query "{query}":']
        for result in visible_results:
            blocks.append(
                "\n".join(
                    [
                        f"rank: {result['rank']}",
                        f"document identifier: {result['document_id']}",
                        f"full paragraph text: {result['text']}",
                    ]
                )
            )
        if search_count >= MAX_SEARCHES:
            blocks.append(
                "You have used all three permitted searches. Return an ACTION: answer header followed by the free-form answer now."
            )
        else:
            blocks.append(
                f"You have completed {search_count} search(es). You may return another "
                "ACTION: search with a QUERY: line, or ACTION: answer followed by the free-form answer."
            )
        visible_message = "\n\n".join(blocks)
        for private_key in PRIVATE_RESULT_KEYS:
            if private_key in visible_message:
                raise AssertionError(
                    f"Private field leaked into model-visible results: {private_key}"
                )
        return visible_message
