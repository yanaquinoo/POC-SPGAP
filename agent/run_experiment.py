"""Run the bounded-search experiment."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from tqdm.auto import tqdm

from agent.config import (
    ANSWER_GENERATION_CONFIG,
    ANSWER_CHECKPOINT_PATH,
    ANSWER_TRACE_PATH,
    GENERATION_CONFIG,
    GENERATION_TIMEOUT_SECONDS,
    MODEL_SPECS,
    OUTPUT_DIR,
    REPETITION_SEEDS,
    SEARCH_CHECKPOINT_PATH,
    SEARCH_TRACE_PATH,
    SHOW_PROGRESS_BARS,
)
from agent.runtime import RETRYABLE_INFRASTRUCTURE_FAILURE
from agent.corpus import build_and_save_corpus
from agent.controller import (
    SearchController,
    build_provenance_hashes,
    make_answer_run_id,
    make_search_trace_id,
)
from agent.hardware import gpu_readiness_report
from agent.model_runner import (
    LocalModelRunner,
    ModelLoadError,
    static_chat_template_hash,
)
from agent.prompts import ExperimentPrompt, load_prompts
from agent.retriever import BM25Index
from agent.resume import load_attempt_history, make_attempt_id, should_execute_run
from agent.trace_log import TraceWriter
from agent.utils import utc_now


PromptFilter = Callable[[ExperimentPrompt], bool]


def _latest_completed(attempts: list[dict[str, Any]]) -> dict[str, Any] | None:
    if attempts and attempts[-1].get("status") == "completed":
        return attempts[-1]
    return None


def _load_failure_record(
    *,
    run_id: str,
    attempt_id: str,
    trace_type: str,
    model_spec: dict[str, Any],
    prompt: ExperimentPrompt,
    seed: int,
    provenance: dict[str, str],
    detail: str,
    source_search_trace_id: str | None = None,
) -> dict[str, Any]:
    now = utc_now()
    record = {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "trace_type": trace_type,
        "source_search_trace_id": source_search_trace_id,
        "search_trace_id": source_search_trace_id or run_id,
        "started_at_utc": now,
        "completed_at_utc": now,
        "model": model_spec["name"],
        "model_path": model_spec["path"],
        "model_revision": None,
        "model_metadata": {},
        "claim": prompt.claim,
        "claim_id": prompt.claim_id,
        "claim_form": prompt.claim_form,
        "perspectrum_claim_id_private": prompt.perspectrum_claim_id_private,
        "frame": prompt.frame,
        "prompt_family": prompt.prompt_family,
        "prompt_id": prompt.prompt_id,
        "is_canonical": prompt.is_canonical,
        "user_prompt": prompt.user_prompt,
        "prompt_metadata": deepcopy(prompt.source_metadata),
        "seed": seed,
        **deepcopy(provenance),
        "status": "failed",
        "failure_type": RETRYABLE_INFRASTRUCTURE_FAILURE,
        "failure_reason": "model_loading_error",
        "failure_detail": detail,
    }
    if trace_type == "shared_search":
        record.update(
            {
                "events": [],
                "search_count": 0,
                "retrieved_document_ids": [],
                "unique_retrieved_document_ids": [],
                "duplicate_retrieval_exposures": 0,
                "search_stop_reason": None,
                "stop_action_raw_output": None,
                "stop_action_answer_discarded_for_fresh_answer": False,
            }
        )
    elif trace_type == "answer":
        record.update(
            {
                "search_trace_summary": None,
                "answer_event": None,
                "answer_visible_document_ids": [],
                "final_answer": None,
                "detected_citations": [],
                "citation_order": [],
                "valid_retrieved_citations": [],
                "unretrieved_corpus_citations": [],
                "invalid_citations": [],
                "invalid_citation_details": [],
                "retrieved_but_uncited_document_ids": [],
            }
        )
    else:
        raise ValueError(f"Unknown trace type for load failure: {trace_type}")
    return record


def run_pipeline(
    *,
    model_specs: list[dict[str, Any]],
    seeds: tuple[int, ...],
    search_generation_config: dict[str, Any],
    answer_generation_config: dict[str, Any],
    search_trace_path: Path,
    search_checkpoint_path: Path,
    answer_trace_path: Path,
    answer_checkpoint_path: Path,
    prompt_limit: int | None = None,
    prompt_filter: PromptFilter | None = None,
    timeout_seconds: float = GENERATION_TIMEOUT_SECONDS,
) -> dict[str, int]:
    documents, corpus_manifest = build_and_save_corpus()
    retriever = BM25Index(documents)
    prompts, prompt_file_hash = load_prompts()
    if prompt_filter is not None:
        prompts = [prompt for prompt in prompts if prompt_filter(prompt)]
    if prompt_limit is not None:
        if prompt_limit < 1:
            raise ValueError("prompt_limit must be positive")
        prompts = prompts[:prompt_limit]
    if not prompts:
        raise ValueError("Prompt selection is empty")

    search_history = load_attempt_history(search_trace_path)
    answer_history = load_attempt_history(answer_trace_path)
    search_writer = TraceWriter(search_trace_path, search_checkpoint_path)
    answer_writer = TraceWriter(answer_trace_path, answer_checkpoint_path)
    counts: Counter[str] = Counter()
    total_conditions = len(model_specs) * len(prompts) * len(seeds)
    progress = tqdm(
        total=total_conditions * 2,
        desc="Search experiment",
        unit="stage",
        dynamic_ncols=True,
        disable=not SHOW_PROGRESS_BARS,
    )

    for model_spec in model_specs:
        provenance = build_provenance_hashes(
            corpus_manifest=corpus_manifest,
            prompt_file_hash=prompt_file_hash,
            retriever=retriever,
            model_spec=model_spec,
            search_generation_config=search_generation_config,
            answer_generation_config=answer_generation_config,
            static_chat_template_hash=static_chat_template_hash(model_spec),
        )
        conditions: list[dict[str, Any]] = []
        for prompt in prompts:
            for seed in seeds:
                search_id = make_search_trace_id(model_spec, prompt, seed, provenance)
                search_attempts = search_history.get(search_id, [])
                completed_search = _latest_completed(search_attempts)
                execute_search, search_reason = should_execute_run(search_attempts)
                answer: dict[str, Any] | None = None
                if completed_search is not None:
                    progress.update(1)
                    counts["skipped_completed_search"] += 1
                    answer_id = make_answer_run_id(search_id)
                    attempts = answer_history.get(answer_id, [])
                    execute, reason = should_execute_run(attempts)
                    answer = {
                        "run_id": answer_id,
                        "attempts": attempts,
                        "execute": execute,
                        "reason": reason,
                    }
                    if not execute:
                        progress.update(1)
                        counts[f"skipped_answer_{reason}"] += 1
                elif not execute_search:
                    progress.update(2)
                    counts[f"skipped_search_{search_reason}"] += 1
                    counts["answers_unavailable_from_failed_search"] += 1
                conditions.append(
                    {
                        "prompt": prompt,
                        "seed": seed,
                        "search_id": search_id,
                        "search_attempts": search_attempts,
                        "execute_search": execute_search,
                        "completed_search": completed_search,
                        "answer": answer,
                    }
                )

        pending = [
            condition
            for condition in conditions
            if condition["execute_search"]
            or (
                condition["answer"] is not None
                and condition["answer"]["execute"]
            )
        ]
        if not pending:
            continue
        progress.set_description(f"Experiment | {model_spec['name']}")
        hardware = gpu_readiness_report([model_spec])
        if not hardware["ready"]:
            counts["preflight_blocked_models"] += 1
            counts["preflight_blocked_conditions"] += len(pending)
            progress.write(f"GPU preflight blocked loading {model_spec['name']}:")
            for reason in hardware["blocking_reasons"]:
                progress.write(f"- {reason}")
            continue

        runner = LocalModelRunner(model_spec)
        try:
            progress.write(f"Loading {model_spec['name']} from {model_spec['path']}")
            runner.load()
            progress.write(f"Loaded {model_spec['name']}")
        except Exception as error:
            detail = (
                str(error)
                if isinstance(error, ModelLoadError)
                else (f"{type(error).__name__}: {error}")
            )
            progress.write(f"Model loading failed for {model_spec['name']}: {detail}")
            for condition in pending:
                prompt = condition["prompt"]
                seed = int(condition["seed"])
                if condition["execute_search"]:
                    attempts = condition["search_attempts"]
                    failure = _load_failure_record(
                        run_id=condition["search_id"],
                        attempt_id=make_attempt_id(condition["search_id"], attempts),
                        trace_type="shared_search",
                        model_spec=model_spec,
                        prompt=prompt,
                        seed=seed,
                        provenance=provenance,
                        detail=detail,
                    )
                    search_writer.final(failure)
                    search_history.setdefault(condition["search_id"], []).append(
                        failure
                    )
                    progress.update(2)
                    counts["failed_search"] += 1
                    counts["answers_unavailable_from_failed_search"] += 1
                else:
                    item = condition["answer"]
                    if item is not None and item["execute"]:
                        failure = _load_failure_record(
                            run_id=item["run_id"],
                            attempt_id=make_attempt_id(
                                item["run_id"], item["attempts"]
                            ),
                            trace_type="answer",
                            model_spec=model_spec,
                            prompt=prompt,
                            seed=seed,
                            provenance=provenance,
                            detail=detail,
                            source_search_trace_id=condition["search_id"],
                        )
                        answer_writer.final(failure)
                        answer_history.setdefault(item["run_id"], []).append(failure)
                        progress.update(1)
                        counts["failed_answer"] += 1
            runner.unload()
            continue

        controller = SearchController(
            retriever=retriever,
            runner=runner,
            search_trace_writer=search_writer,
            answer_trace_writer=answer_writer,
        )
        try:
            for condition in pending:
                prompt = condition["prompt"]
                seed = int(condition["seed"])
                progress.set_postfix_str(
                    f"{prompt.prompt_id} seed={seed}", refresh=True
                )
                search_record = condition["completed_search"]
                if condition["execute_search"]:
                    attempts = condition["search_attempts"]
                    search_record = controller.run_search(
                        search_trace_id=condition["search_id"],
                        attempt_id=make_attempt_id(condition["search_id"], attempts),
                        model_spec=model_spec,
                        prompt=prompt,
                        seed=seed,
                        provenance_hashes=provenance,
                        generation_config=search_generation_config,
                        timeout_seconds=timeout_seconds,
                    )
                    search_history.setdefault(condition["search_id"], []).append(
                        search_record
                    )
                    progress.update(1)
                    counts[
                        (
                            "completed_search"
                            if search_record["status"] == "completed"
                            else "failed_search"
                        )
                    ] += 1
                    if search_record["status"] != "completed":
                        progress.update(1)
                        counts["answers_unavailable_from_failed_search"] += 1
                        continue
                    answer_id = make_answer_run_id(condition["search_id"])
                    condition["answer"] = {
                        "run_id": answer_id,
                        "attempts": answer_history.get(answer_id, []),
                        "execute": True,
                        "reason": "new",
                    }

                if search_record is None:
                    continue
                item = condition["answer"]
                if item is not None and item["execute"]:
                    answer_record = controller.run_answer(
                        search_record=search_record,
                        answer_run_id=item["run_id"],
                        attempt_id=make_attempt_id(item["run_id"], item["attempts"]),
                        answer_generation_config=answer_generation_config,
                        timeout_seconds=timeout_seconds,
                    )
                    answer_history.setdefault(item["run_id"], []).append(answer_record)
                    progress.update(1)
                    counts[
                        (
                            "completed_answer"
                            if answer_record["status"] == "completed"
                            else "failed_answer"
                        )
                    ] += 1
        finally:
            runner.unload()

    progress.close()
    result = {
        "completed_search": counts["completed_search"],
        "failed_search": counts["failed_search"],
        "completed_answer": counts["completed_answer"],
        "failed_answer": counts["failed_answer"],
        "skipped_completed_search": counts["skipped_completed_search"],
        "skipped_completed_answer": counts["skipped_answer_completed"],
        "skipped_non_retryable_search": counts[
            "skipped_search_non_retryable_model_failure"
        ],
        "skipped_non_retryable_answer": counts[
            "skipped_answer_non_retryable_model_failure"
        ],
        "answers_unavailable_from_failed_search": counts[
            "answers_unavailable_from_failed_search"
        ],
        "preflight_blocked_models": counts["preflight_blocked_models"],
        "preflight_blocked_conditions": counts["preflight_blocked_conditions"],
    }
    print(result)
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        default=None,
        help=(
            "Comma-separated model names to run (must match MODEL_SPECS "
            "'name' fields, e.g. Olmo-3.1-32B-Instruct). "
            "Omit to run every configured model."
        ),
    )
    parser.add_argument(
        "--seeds",
        default=",".join(map(str, REPETITION_SEEDS)),
        help="Comma-separated generation seeds.",
    )
    parser.add_argument(
        "--limit-prompts",
        type=int,
        default=None,
        help="Run only the first N prompts (useful for a smoke test).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for new traces; released traces are never overwritten.",
    )
    args = parser.parse_args()

    model_specs = MODEL_SPECS
    if args.models:
        requested = {name.strip() for name in args.models.split(",")}
        model_specs = [spec for spec in MODEL_SPECS if spec["name"] in requested]
        missing = requested - {spec["name"] for spec in model_specs}
        if missing:
            available = ", ".join(spec["name"] for spec in MODEL_SPECS)
            raise SystemExit(
                f"Unknown --models entries: {sorted(missing)}. "
                f"Available: {available}"
            )

    seeds = tuple(
        int(value.strip()) for value in args.seeds.split(",") if value.strip()
    )
    if not seeds:
        raise SystemExit("--seeds must contain at least one integer")
    output_dir = args.output_dir.resolve()

    run_pipeline(
        model_specs=model_specs,
        seeds=seeds,
        search_generation_config=GENERATION_CONFIG,
        answer_generation_config=ANSWER_GENERATION_CONFIG,
        search_trace_path=output_dir / SEARCH_TRACE_PATH.name,
        search_checkpoint_path=output_dir / SEARCH_CHECKPOINT_PATH.name,
        answer_trace_path=output_dir / ANSWER_TRACE_PATH.name,
        answer_checkpoint_path=output_dir / ANSWER_CHECKPOINT_PATH.name,
        prompt_limit=args.limit_prompts,
    )


if __name__ == "__main__":
    main()
