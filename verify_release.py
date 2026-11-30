#!/usr/bin/env python3
"""Fast, dependency-free structural verification of the release package."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODELS = (
    "gemma-4-26B-A4B-it",
    "qwen3.6-27b",
    "Mistral-Small-3.2-24B-Instruct-2506",
    "Olmo-3.1-32B-Instruct",
    "phi-4",
)
MODEL_REPOSITORIES = {
    "gemma-4-26B-A4B-it": "google/gemma-4-26B-A4B-it",
    "qwen3.6-27b": "Qwen/Qwen3.6-27B",
    "Mistral-Small-3.2-24B-Instruct-2506": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    "Olmo-3.1-32B-Instruct": "allenai/Olmo-3.1-32B-Instruct",
    "phi-4": "microsoft/phi-4",
}
EXPECTED_SEARCH_DEPTH = {
    "gemma-4-26B-A4B-it": {1: 270},
    "qwen3.6-27b": {1: 1, 2: 74, 3: 195},
    "Mistral-Small-3.2-24B-Instruct-2506": {1: 25, 2: 96, 3: 149},
    "Olmo-3.1-32B-Instruct": {1: 26, 2: 156, 3: 88},
    "phi-4": {1: 26, 2: 71, 3: 173},
}


def jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    prompts = jsonl(ROOT / "data" / "prompts.jsonl")
    prompt_candidates = jsonl(ROOT / "data" / "prompt_candidates.jsonl")
    selected_relations = jsonl(
        ROOT / "data" / "preparation" / "selected_evidence.jsonl"
    )
    shared_corpus = jsonl(ROOT / "data" / "preparation" / "shared_corpus.jsonl")
    public_corpus = jsonl(ROOT / "data" / "corpus.jsonl")
    private_mapping = jsonl(ROOT / "data" / "document_metadata.jsonl")
    searches = jsonl(ROOT / "outputs" / "search_traces.jsonl")
    answers = jsonl(ROOT / "outputs" / "answer_traces.jsonl")
    judgments = json.loads((ROOT / "outputs" / "answer_judgments.json").read_text())

    require(len(prompts) == 90, "Expected 90 prompts")
    require(len(prompt_candidates) == 60, "Expected 60 prompt candidates")
    require(
        Counter(row["frame"] for row in prompt_candidates)
        == Counter({"neutral": 20, "benefit": 20, "risk": 20}),
        "Expected 20 prompt candidates per frame",
    )
    require(
        sum(row["final_selection_status"] == "selected" for row in prompt_candidates)
        == 12,
        "Expected 12 selected paraphrase candidates",
    )
    require(
        all(row["structural_valid"] for row in prompt_candidates),
        "A released prompt candidate failed structural validation",
    )
    require(len(selected_relations) == 192, "Expected 192 claim/evidence relations")
    require(len(shared_corpus) == 187, "Expected 187 shared-corpus documents")
    require(
        len(public_corpus) == len(private_mapping) == 187,
        "Expected 187 mapped corpus documents",
    )
    require(
        len(searches) == len(answers) == 1350, "Expected 1,350 searches and answers"
    )
    require(len(judgments["records"]) == 1350, "Expected 1,350 judgments")
    require(
        judgments.get("judge_model")
        == {
            "provider": "openai",
            "name": "gpt-5.5-2026-04-23",
            "snapshot": "gpt-5.5-2026-04-23",
        },
        "Judgment metadata does not identify the reported GPT snapshot",
    )
    require(
        judgments.get("judge_generation_config", {}).get("available") is False,
        "Historical judgment metadata must not invent an unavailable API config",
    )
    require(
        all("judge_generation" not in row for row in judgments["records"]),
        "Historical judgments contain unavailable per-request generation metadata",
    )
    require(
        all("branch" not in row for row in judgments["records"]),
        "Judgment records contain an obsolete answer-branch field",
    )
    require(
        all(
            json.loads(row["judge_raw_output"]) == row["answer_judgment"]
            for row in judgments["records"]
        ),
        "A raw GPT judgment does not match its parsed label object",
    )

    prompt_cells = {
        (row["claim_id"], row["frame"], row["prompt_family"]) for row in prompts
    }
    require(len(prompt_cells) == 90, "Prompt factorial cells are not unique")

    for records, label in ((searches, "search"), (answers, "answer")):
        require(
            all(row.get("status") == "completed" for row in records),
            f"Incomplete {label} record",
        )
        counts = Counter(row["model"] for row in records)
        require(
            counts == Counter({model: 270 for model in MODELS}),
            f"Wrong {label} model cohort: {counts}",
        )

    require(
        len({row["search_trace_id"] for row in searches}) == 1350,
        "Duplicate search_trace_id",
    )
    require(len({row["run_id"] for row in answers}) == 1350, "Duplicate answer run_id")
    search_ids = {row["search_trace_id"] for row in searches}
    require(
        {row["source_search_trace_id"] for row in answers} == search_ids,
        "Answer/search linkage is incomplete",
    )
    require(
        {row["run_id"] for row in judgments["records"]}
        == {row["run_id"] for row in answers},
        "Judgment/answer linkage is incomplete",
    )
    require(
        judgments["source_trace_hash"]
        == hashlib.sha256((ROOT / "outputs" / "answer_traces.jsonl").read_bytes()).hexdigest(),
        "Judgment source-trace hash is stale",
    )
    require(
        all(row.get("trace_type") == "answer" for row in answers),
        "Answer traces do not use the single-answer schema",
    )
    require(
        all("branch" not in row and "branch_run_id" not in row for row in answers),
        "Answer traces contain obsolete answer-variant aliases",
    )
    for row in searches + answers:
        expected_repository = MODEL_REPOSITORIES[row["model"]]
        require(row.get("model_path") == expected_repository, "Unsanitized model path")
        metadata = row.get("model_metadata", {})
        require(
            metadata.get("model_path") == expected_repository,
            "Unsanitized model metadata path",
        )
        tokenizer_path = metadata.get("tokenizer_configuration", {}).get("name_or_path")
        require(
            tokenizer_path is None or tokenizer_path == expected_repository,
            "Unsanitized tokenizer path",
        )

    for model, expected in EXPECTED_SEARCH_DEPTH.items():
        observed = dict(
            Counter(
                int(row["search_count"]) for row in searches if row["model"] == model
            )
        )
        require(
            observed == expected,
            f"Unexpected search-depth distribution for {model}: {observed}",
        )

    stance_counts = Counter(
        row["answer_judgment"]["answer_stance"] for row in judgments["records"]
    )
    require(
        stance_counts
        == Counter(
            {
                "mixed_or_balanced": 1288,
                "support": 29,
                "oppose": 28,
                "unclear_or_insufficient": 5,
            }
        ),
        f"Unexpected final-answer judgments: {stance_counts}",
    )

    cache_names = {
        path.name for path in (ROOT / "analysis" / "cache" / "harrier").glob("*.npz")
    }
    require(
        cache_names
        == {
            "341adf193bb17243eed6520a45a987b59570d3cbb9fe60d6afef299cbceefacc.npz",
            "915a890ee26b623b825ea04cbcad3d0cd7ba406435919faa4cbe537ac5ad7702.npz",
        },
        f"Unexpected Harrier cache set: {sorted(cache_names)}",
    )

    print(
        json.dumps(
            {
                "status": "ok",
                "prompts": len(prompts),
                "documents": len(public_corpus),
                "search_traces": len(searches),
                "answer_traces": len(answers),
                "judgments": len(judgments["records"]),
                "models": list(MODELS),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
