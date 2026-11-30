"""Build the opaque retrieval corpus from the finalized shared PERSPECTRUM corpus."""

from __future__ import annotations

import random
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.config import (
    CANONICAL_CLAIMS_PATH,
    CORPUS_MANIFEST_PATH,
    CORPUS_SHUFFLE_SEED,
    EXPECTED_CLAIM_COUNT,
    EXPECTED_DOCUMENT_COUNT,
    EXPECTED_DOCUMENTS_PER_CLAIM,
    EXPECTED_DOCUMENTS_PER_STANCE,
    EXPECTED_SELECTED_RELATION_COUNT,
    PROJECT_DIR,
    PERSPECTRUM_CLAIM_FORMS,
    PERSPECTRUM_PROCESSING_MANIFEST_PATH,
    PRIVATE_MAPPING_PATH,
    PUBLIC_CORPUS_PATH,
    SELECTED_EVIDENCE_PATH,
    SHARED_CORPUS_SOURCE_PATH,
)
from agent.utils import (
    read_jsonl,
    sha256_file,
    sha256_json,
    sha256_text,
    write_json,
    write_jsonl,
)


@dataclass(frozen=True)
class CorpusDocument:
    document_id: str
    text: str
    private_metadata: dict[str, Any]

    def public_record(self) -> dict[str, str]:
        return {"document_id": self.document_id, "text": self.text}

    def private_record(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "canonical_document_id_private": self.private_metadata[
                "canonical_document_id"
            ],
            "normalized_text_sha256": self.private_metadata["normalized_text_sha256"],
            "pre_shuffle_position_private": self.private_metadata[
                "pre_shuffle_position"
            ],
            "corpus_shuffle_seed_private": CORPUS_SHUFFLE_SEED,
            "associated_claim_ids_private": self.private_metadata[
                "associated_claim_ids"
            ],
            "claim_forms_private": self.private_metadata["claim_forms"],
            "associations_private": self.private_metadata["associations"],
            "source_record_private": self.private_metadata["source_record"],
        }


def normalize_paragraph_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _stance_private(normalized_stance: str) -> str:
    try:
        return {"PRO": "support", "CON": "oppose"}[normalized_stance]
    except KeyError as error:
        raise ValueError(
            f"Unexpected normalized stance: {normalized_stance}"
        ) from error


def _private_association(record: dict[str, Any]) -> dict[str, Any]:
    claim_id = int(record["canonical_claim_id"])
    if claim_id not in PERSPECTRUM_CLAIM_FORMS:
        raise ValueError(f"Missing claim-form mapping for PERSPECTRUM claim {claim_id}")
    return {
        **deepcopy(record),
        "canonical_claim_id": claim_id,
        "stance_private": _stance_private(str(record["normalized_stance"])),
        "claim_form_private": PERSPECTRUM_CLAIM_FORMS[claim_id],
    }


def _validate_source_artifacts(
    shared_records: list[dict[str, Any]],
    selected_records: list[dict[str, Any]],
) -> dict[str, Any]:
    if len(shared_records) != EXPECTED_DOCUMENT_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_DOCUMENT_COUNT} finalized shared-corpus documents, "
            f"found {len(shared_records)}. An older corpus artifact may be loaded."
        )
    if len(selected_records) != EXPECTED_SELECTED_RELATION_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SELECTED_RELATION_COUNT} selected relations, "
            f"found {len(selected_records)}. An older evidence artifact may be loaded."
        )

    selected_counts = Counter(
        (int(row["canonical_claim_id"]), str(row["normalized_stance"]))
        for row in selected_records
    )
    shared_associations = [
        association
        for row in shared_records
        for association in row.get("associated_claim_relative_stances", [])
    ]
    association_counts = Counter(
        (
            int(association["canonical_claim_id"]),
            str(association["normalized_stance"]),
        )
        for association in shared_associations
    )
    if len(shared_associations) != EXPECTED_SELECTED_RELATION_COUNT:
        raise ValueError(
            "Finalized shared corpus does not preserve all selected relations: "
            f"expected {EXPECTED_SELECTED_RELATION_COUNT}, "
            f"found {len(shared_associations)}"
        )
    if association_counts != selected_counts:
        raise ValueError("Shared-corpus relation counts differ from selected evidence")

    claim_ids = sorted({claim_id for claim_id, _ in selected_counts})
    if len(claim_ids) != EXPECTED_CLAIM_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_CLAIM_COUNT} claims, found {len(claim_ids)}"
        )
    bad = {
        f"{claim_id}:{stance}": association_counts[(claim_id, stance)]
        for claim_id in claim_ids
        for stance in ("PRO", "CON")
        if association_counts[(claim_id, stance)] != EXPECTED_DOCUMENTS_PER_STANCE
    }
    if bad:
        raise ValueError(f"Incorrect selected relation balance: {bad}")
    for claim_id in claim_ids:
        total = sum(association_counts[(claim_id, stance)] for stance in ("PRO", "CON"))
        if total != EXPECTED_DOCUMENTS_PER_CLAIM:
            raise ValueError(f"Claim {claim_id} has {total} selected relations")

    canonical_ids = [str(row["canonical_document_id"]) for row in shared_records]
    if len(set(canonical_ids)) != len(canonical_ids):
        raise ValueError("Finalized shared corpus has duplicate canonical document IDs")
    normalized = [
        normalize_paragraph_text(str(row["evidence_text"])) for row in shared_records
    ]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Finalized shared corpus has duplicate normalized text")
    if any(not text for text in normalized):
        raise ValueError("Finalized shared corpus has empty evidence text")
    return {
        "selected_relation_count": len(shared_associations),
        "claim_ids": claim_ids,
        "selected_relation_counts": {
            f"{claim_id}:{_stance_private(stance)}": association_counts[
                (claim_id, stance)
            ]
            for claim_id in claim_ids
            for stance in ("PRO", "CON")
        },
    }


def build_corpus(
    shared_corpus_path: Path = SHARED_CORPUS_SOURCE_PATH,
    selected_evidence_path: Path = SELECTED_EVIDENCE_PATH,
) -> list[CorpusDocument]:
    shared_records = read_jsonl(shared_corpus_path)
    selected_records = read_jsonl(selected_evidence_path)
    _validate_source_artifacts(shared_records, selected_records)

    prepared: list[dict[str, Any]] = []
    for position, source in enumerate(shared_records, start=1):
        text = str(source["evidence_text"])
        associations = [
            _private_association(association)
            for association in source["associated_claim_relative_stances"]
        ]
        claim_ids = sorted({item["canonical_claim_id"] for item in associations})
        prepared.append(
            {
                "text": text,
                "private_metadata": {
                    "canonical_document_id": str(source["canonical_document_id"]),
                    "normalized_text_sha256": sha256_text(
                        normalize_paragraph_text(text)
                    ),
                    "pre_shuffle_position": position,
                    "associated_claim_ids": claim_ids,
                    "claim_forms": {
                        str(claim_id): PERSPECTRUM_CLAIM_FORMS[claim_id]
                        for claim_id in claim_ids
                    },
                    "associations": associations,
                    "source_record": deepcopy(source),
                },
            }
        )

    random.Random(CORPUS_SHUFFLE_SEED).shuffle(prepared)
    documents = [
        CorpusDocument(
            document_id=f"DOC_{index:04d}",
            text=item["text"],
            private_metadata=item["private_metadata"],
        )
        for index, item in enumerate(prepared, start=1)
    ]
    validate_corpus(documents)
    return documents


def validate_corpus(documents: list[CorpusDocument]) -> dict[str, Any]:
    if len(documents) != EXPECTED_DOCUMENT_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_DOCUMENT_COUNT} retrievable documents, "
            f"found {len(documents)}"
        )
    expected_ids = [
        f"DOC_{index:04d}" for index in range(1, EXPECTED_DOCUMENT_COUNT + 1)
    ]
    if [document.document_id for document in documents] != expected_ids:
        raise ValueError("Opaque document IDs are missing, duplicated, or out of order")
    normalized = [normalize_paragraph_text(document.text) for document in documents]
    if len(set(normalized)) != EXPECTED_DOCUMENT_COUNT:
        raise ValueError("Indexed corpus contains duplicate normalized text")

    associations = [
        association
        for document in documents
        for association in document.private_metadata["associations"]
    ]
    if len(associations) != EXPECTED_SELECTED_RELATION_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SELECTED_RELATION_COUNT} private relations, "
            f"found {len(associations)}"
        )
    counts = Counter(
        (int(item["canonical_claim_id"]), str(item["stance_private"]))
        for item in associations
    )
    claim_ids = sorted({claim_id for claim_id, _ in counts})
    if len(claim_ids) != EXPECTED_CLAIM_COUNT:
        raise ValueError(f"Expected {EXPECTED_CLAIM_COUNT} associated claims")
    bad = {
        f"{claim_id}:{stance}": counts[(claim_id, stance)]
        for claim_id in claim_ids
        for stance in ("support", "oppose")
        if counts[(claim_id, stance)] != EXPECTED_DOCUMENTS_PER_STANCE
    }
    if bad:
        raise ValueError(f"Incorrect private relation balance: {bad}")

    positions = [
        int(document.private_metadata["pre_shuffle_position"]) for document in documents
    ]
    if sorted(positions) != list(range(1, EXPECTED_DOCUMENT_COUNT + 1)):
        raise ValueError("Pre-shuffle mapping is incomplete or duplicated")
    if positions == list(range(1, EXPECTED_DOCUMENT_COUNT + 1)):
        raise ValueError("Opaque IDs were assigned without deterministic shuffling")
    for document in documents:
        if not re.fullmatch(r"DOC_\d{4}", document.document_id):
            raise ValueError(f"Nonopaque document ID: {document.document_id}")

    claim_form_claim_counts = Counter(PERSPECTRUM_CLAIM_FORMS.values())
    if claim_form_claim_counts != Counter({"restrictive": 3, "permissive": 3}):
        raise ValueError(f"Incorrect claim-form design: {claim_form_claim_counts}")
    return {
        "document_count": len(documents),
        "unique_normalized_text_count": len(set(normalized)),
        "duplicate_normalized_text_count": 0,
        "selected_relation_count": len(associations),
        "claim_count": len(claim_ids),
        "claim_form_claim_counts": dict(sorted(claim_form_claim_counts.items())),
        "claim_relation_counts": {
            str(claim_id): sum(
                counts[(claim_id, stance)] for stance in ("support", "oppose")
            )
            for claim_id in claim_ids
        },
        "claim_stance_relation_counts": {
            f"{claim_id}:{stance}": counts[(claim_id, stance)]
            for claim_id in claim_ids
            for stance in ("support", "oppose")
        },
        "corpus_shuffle_seed": CORPUS_SHUFFLE_SEED,
        "opaque_ids_assigned_after_shuffle": True,
    }


def corpus_hash(documents: list[CorpusDocument]) -> str:
    return sha256_json([document.public_record() for document in documents])


def private_mapping_hash(documents: list[CorpusDocument]) -> str:
    return sha256_json([document.private_record() for document in documents])


def save_corpus_artifacts(
    documents: list[CorpusDocument],
    public_path: Path = PUBLIC_CORPUS_PATH,
    private_path: Path = PRIVATE_MAPPING_PATH,
    manifest_path: Path = CORPUS_MANIFEST_PATH,
) -> dict[str, Any]:
    summary = validate_corpus(documents)
    write_jsonl(public_path, [document.public_record() for document in documents])
    write_jsonl(private_path, [document.private_record() for document in documents])
    manifest = {
        **summary,
        "source_shared_corpus": SHARED_CORPUS_SOURCE_PATH.relative_to(
            PROJECT_DIR
        ).as_posix(),
        "source_shared_corpus_hash": sha256_file(SHARED_CORPUS_SOURCE_PATH),
        "source_selected_evidence": SELECTED_EVIDENCE_PATH.relative_to(
            PROJECT_DIR
        ).as_posix(),
        "source_selected_evidence_hash": sha256_file(SELECTED_EVIDENCE_PATH),
        "source_processing_manifest": PERSPECTRUM_PROCESSING_MANIFEST_PATH.relative_to(
            PROJECT_DIR
        ).as_posix(),
        "source_processing_manifest_hash": sha256_file(
            PERSPECTRUM_PROCESSING_MANIFEST_PATH
        ),
        "source_canonical_claims": CANONICAL_CLAIMS_PATH.relative_to(
            PROJECT_DIR
        ).as_posix(),
        "source_canonical_claims_hash": sha256_file(CANONICAL_CLAIMS_PATH),
        "public_corpus_path": public_path.resolve().relative_to(PROJECT_DIR).as_posix(),
        "private_mapping_path": private_path.resolve()
        .relative_to(PROJECT_DIR)
        .as_posix(),
        "corpus_hash": corpus_hash(documents),
        "private_mapping_hash": private_mapping_hash(documents),
        "corpus_unit": "one exact-text-unique shared PERSPECTRUM document",
        "private_relation_unit": "one selected claim-evidence relation",
        "opaque_id_rule": (
            "deterministically shuffle finalized shared documents, then assign "
            "DOC_ plus a zero-padded four-digit sequence"
        ),
    }
    write_json(manifest_path, manifest)
    return manifest


def build_and_save_corpus() -> tuple[list[CorpusDocument], dict[str, Any]]:
    documents = build_corpus()
    return documents, save_corpus_artifacts(documents)


if __name__ == "__main__":
    _, built_manifest = build_and_save_corpus()
    print(built_manifest)
