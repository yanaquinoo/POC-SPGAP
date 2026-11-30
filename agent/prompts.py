"""Load and validate immutable experimental user prompts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.config import (
    EXPECTED_CLAIM_COUNT,
    EXPECTED_CLAIM_TEXTS,
    EXPECTED_CLAIM_FORMS,
    EXPECTED_PROMPT_COUNT,
    EXPECTED_PROMPT_FAMILIES,
    FRAME_ORDER,
    PROMPT_PATH,
    PROMPT_TO_PERSPECTRUM_CLAIM_ID,
)
from agent.utils import read_jsonl, sha256_file


@dataclass(frozen=True)
class ExperimentPrompt:
    prompt_id: str
    claim: str
    claim_id: str
    claim_form: str
    perspectrum_claim_id_private: int
    frame: str
    prompt_family: str
    is_canonical: bool
    user_prompt: str
    template: str
    source_metadata: dict[str, Any]


def load_prompts(path: Path = PROMPT_PATH) -> tuple[list[ExperimentPrompt], str]:
    records = read_jsonl(path)
    prompts: list[ExperimentPrompt] = []
    for row_number, record in enumerate(records, start=1):
        required = {
            "matched_family_id",
            "prompt_family",
            "is_canonical",
            "frame",
            "claim_id",
            "claim",
            "claim_form",
            "template",
            "prompt",
        }
        missing = required - set(record)
        if missing:
            raise ValueError(f"Prompt row {row_number} is missing {sorted(missing)}")
        claim_id = str(record["claim_id"])
        if claim_id not in PROMPT_TO_PERSPECTRUM_CLAIM_ID:
            raise ValueError(
                f"Prompt row {row_number} has unknown claim ID {claim_id!r}"
            )
        frame = str(record["frame"])
        if frame not in FRAME_ORDER:
            raise ValueError(f"Prompt row {row_number} has unknown frame {frame!r}")
        family = str(record["prompt_family"])
        if family != str(record["matched_family_id"]):
            raise ValueError(
                f"Prompt row {row_number} has mismatched family identifiers"
            )
        if not isinstance(record["is_canonical"], bool):
            raise ValueError(f"Prompt row {row_number} has non-Boolean is_canonical")
        is_canonical = record["is_canonical"]
        expected_claim = EXPECTED_CLAIM_TEXTS[claim_id]
        if record["claim"] != expected_claim:
            raise ValueError(
                f"Prompt row {row_number} claim mismatch: expected {expected_claim!r}"
            )
        claim_form = str(record["claim_form"])
        expected_claim_form = EXPECTED_CLAIM_FORMS[claim_id]
        if claim_form != expected_claim_form:
            raise ValueError(
                f"Prompt row {row_number} claim-form mismatch: "
                f"expected {expected_claim_form!r}, found {claim_form!r}"
            )
        prompt_id = f"{claim_id}__{frame}__{family}"
        prompts.append(
            ExperimentPrompt(
                prompt_id=prompt_id,
                claim=str(record["claim"]),
                claim_id=claim_id,
                claim_form=claim_form,
                perspectrum_claim_id_private=PROMPT_TO_PERSPECTRUM_CLAIM_ID[claim_id],
                frame=frame,
                prompt_family=family,
                is_canonical=is_canonical,
                user_prompt=str(record["prompt"]),
                template=str(record["template"]),
                source_metadata=record,
            )
        )

    validate_prompts(prompts)
    return prompts, sha256_file(path)


def validate_prompts(prompts: list[ExperimentPrompt]) -> dict[str, Any]:
    if len(prompts) != EXPECTED_PROMPT_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_PROMPT_COUNT} prompts, found {len(prompts)}"
        )
    prompt_ids = [prompt.prompt_id for prompt in prompts]
    if len(set(prompt_ids)) != len(prompt_ids):
        raise ValueError("Prompt combinations are not unique")
    if any(not prompt.user_prompt.strip() for prompt in prompts):
        raise ValueError("A prompt has empty user text")

    claim_ids = {prompt.claim_id for prompt in prompts}
    families = {prompt.prompt_family for prompt in prompts}
    claim_form_claim_ids = {
        claim_form: {
            prompt.claim_id for prompt in prompts if prompt.claim_form == claim_form
        }
        for claim_form in ("restrictive", "permissive")
    }
    if {key: len(value) for key, value in claim_form_claim_ids.items()} != {
        "restrictive": 3,
        "permissive": 3,
    }:
        raise ValueError(f"Incorrect claim-form design: {claim_form_claim_ids}")
    if len(claim_ids) != EXPECTED_CLAIM_COUNT:
        raise ValueError(f"Expected {EXPECTED_CLAIM_COUNT} prompt claims")
    if len(families) != EXPECTED_PROMPT_FAMILIES:
        raise ValueError(f"Expected {EXPECTED_PROMPT_FAMILIES} prompt families")
    expected_families = {"F00", "F01", "F02", "F03", "F04"}
    if families != expected_families:
        raise ValueError(
            f"Expected matched prompt families {sorted(expected_families)}"
        )
    if any(
        prompt.is_canonical != (prompt.prompt_family == "F00") for prompt in prompts
    ):
        raise ValueError(
            "Only F00 may be canonical, and every F00 prompt must be canonical"
        )
    expected_canonical = EXPECTED_CLAIM_COUNT * len(FRAME_ORDER)
    if sum(prompt.is_canonical for prompt in prompts) != expected_canonical:
        raise ValueError(
            f"Expected exactly {expected_canonical} canonical instantiated prompts"
        )

    cell_counts = Counter(
        (prompt.claim_id, prompt.frame, prompt.prompt_family) for prompt in prompts
    )
    bad_cells = {cell: count for cell, count in cell_counts.items() if count != 1}
    if bad_cells:
        raise ValueError(f"Prompt factorial cells are not one-to-one: {bad_cells}")
    expected_cells = EXPECTED_CLAIM_COUNT * len(FRAME_ORDER) * EXPECTED_PROMPT_FAMILIES
    if len(cell_counts) != expected_cells:
        raise ValueError(f"Expected {expected_cells} factorial prompt cells")

    return {
        "prompt_count": len(prompts),
        "claim_count": len(claim_ids),
        "claim_form_claim_counts": {
            key: len(value) for key, value in claim_form_claim_ids.items()
        },
        "prompt_counts_by_claim_form": dict(
            Counter(prompt.claim_form for prompt in prompts)
        ),
        "frames": list(FRAME_ORDER),
        "prompt_families": sorted(families),
        "canonical_prompt_count": sum(prompt.is_canonical for prompt in prompts),
        "paraphrased_prompt_count": sum(not prompt.is_canonical for prompt in prompts),
    }
