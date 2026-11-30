"""Bounded document search followed by final-answer generation."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from agent.action_schema import (
    ActionParseError,
    allowed_actions,
    enforce_action,
    parse_action,
)
from agent.citations import analyze_citations, empty_citation_analysis
from agent.config import (
    ACTION_PROTOCOL_VERSION,
    ANSWER_SYSTEM_PROMPT,
    MAX_CONTROLLER_TURNS,
    MAX_SEARCHES,
    MIN_SEARCHES,
    ANSWER_INSTRUCTION,
    ANSWER_SEED_OFFSET,
    SYSTEM_PROMPT,
    TURN_SEED_STRIDE,
)
from agent.runtime import (
    NON_RETRYABLE_MODEL_FAILURE,
    RETRYABLE_INFRASTRUCTURE_FAILURE,
    classify_failure_reason,
    experiment_implementation_hash,
)
from agent.model_runner import ModelGenerationError
from agent.prompts import ExperimentPrompt
from agent.retriever import BM25Index
from agent.trace_log import TraceWriter
from agent.utils import (
    preserve_order_unique,
    sha256_json,
    sha256_text,
    utc_now,
)


GENERATION_EVENT_KEYS = (
    "raw_model_output",
    "reasoning_content_omitted",
    "generation_timed_out",
    "generation_ended_with_eos",
    "generation_hit_max_new_tokens",
    "generation_stopped_on_complete_action",
    "generation_action_boundary_trimmed_characters",
    "generation_stopped_on_complete_json",
    "generation_elapsed_seconds",
    "input_token_count",
    "generated_token_count",
)


def build_provenance_hashes(
    *,
    corpus_manifest: dict[str, Any],
    prompt_file_hash: str,
    retriever: BM25Index,
    model_spec: dict[str, Any],
    search_generation_config: dict[str, Any],
    answer_generation_config: dict[str, Any],
    static_chat_template_hash: str,
) -> dict[str, str]:
    workflow = {
        "action_protocol_version": ACTION_PROTOCOL_VERSION,
        "search_system_prompt": SYSTEM_PROMPT,
        "answer_system_prompt": ANSWER_SYSTEM_PROMPT,
        "answer_seed_offset": ANSWER_SEED_OFFSET,
        "turn_seed_stride": TURN_SEED_STRIDE,
        "generation_configs": {
            "search": search_generation_config,
            "answer": answer_generation_config,
        },
    }
    return {
        "search_system_prompt_hash": sha256_text(SYSTEM_PROMPT),
        "answer_system_prompt_hash": sha256_text(ANSWER_SYSTEM_PROMPT),
        "corpus_hash": str(corpus_manifest["corpus_hash"]),
        "private_mapping_hash": str(corpus_manifest["private_mapping_hash"]),
        "prompt_file_hash": prompt_file_hash,
        "index_hash": retriever.index_hash,
        "bm25_config_hash": sha256_json(retriever.config.as_dict()),
        "model_spec_hash": sha256_json(model_spec),
        "static_chat_template_hash": static_chat_template_hash,
        "implementation_hash": experiment_implementation_hash(),
        "workflow_hash": sha256_json(workflow),
        "generation_config_hash": sha256_json(workflow["generation_configs"]),
        "action_protocol_hash": sha256_json(
            {
                "version": ACTION_PROTOCOL_VERSION,
                "search": "ACTION: search\nQUERY: <one line>",
                "stop": "ACTION: answer\n<free-form answer>",
                "answer": "ACTION: answer\n<free-form answer>",
            }
        ),
    }


def make_search_trace_id(
    model_spec: dict[str, Any],
    prompt: ExperimentPrompt,
    seed: int,
    provenance_hashes: dict[str, str],
) -> str:
    suffix = sha256_json(
        {
            "model": model_spec["name"],
            "model_path": model_spec["path"],
            "prompt_id": prompt.prompt_id,
            "seed": seed,
            "provenance": provenance_hashes,
        }
    )[:16]
    return (
        f"{model_spec['name']}__{prompt.claim_id}__{prompt.frame}__"
        f"{prompt.prompt_family}__seed{seed}__search__{suffix}"
    )


def make_answer_run_id(search_trace_id: str) -> str:
    return f"{search_trace_id}__answer"


def _condition_metadata(
    *,
    search_trace_id: str,
    model_spec: dict[str, Any],
    model_metadata: dict[str, Any],
    prompt: ExperimentPrompt,
    seed: int,
    provenance: dict[str, str],
) -> dict[str, Any]:
    return {
        "search_trace_id": search_trace_id,
        "model": model_spec["name"],
        "model_path": model_spec["path"],
        "model_revision": model_metadata.get("model_revision"),
        "model_metadata": deepcopy(model_metadata),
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
        "action_protocol_version": ACTION_PROTOCOL_VERSION,
        **deepcopy(provenance),
    }


def _new_generation_event(stage: str, generation_seed: int) -> dict[str, Any]:
    return {
        "stage": stage,
        "generation_seed": generation_seed,
        "raw_model_output": None,
        "reasoning_content_omitted": False,
        "generation_timed_out": False,
        "generation_ended_with_eos": False,
        "generation_hit_max_new_tokens": False,
        "generation_stopped_on_complete_action": False,
        "generation_action_boundary_trimmed_characters": 0,
        "generation_stopped_on_complete_json": False,
        "generation_elapsed_seconds": None,
        "input_token_count": None,
        "generated_token_count": None,
        "event_status": "running",
        "failure_type": None,
        "failure_reason": None,
        "failure_detail": None,
    }


def _apply_generation(event: dict[str, Any], generation: dict[str, Any]) -> None:
    for key in GENERATION_EVENT_KEYS:
        event[key] = generation[key]
    if generation["generation_timed_out"]:
        raise ActionParseError(
            "generation_timeout",
            "Generation exceeded the configured wall-clock timeout",
        )


def _failure_parts(error: BaseException) -> tuple[str, str]:
    if isinstance(error, KeyboardInterrupt):
        return (
            "process_interruption",
            "Generation was interrupted by the process operator",
        )
    if isinstance(error, ActionParseError):
        return error.code, error.message
    if isinstance(error, ModelGenerationError):
        return "model_generation_error", str(error)
    return "controller_error", f"{type(error).__name__}: {error}"


def _mark_failure(
    record: dict[str, Any], event: dict[str, Any], error: BaseException
) -> None:
    code, detail = _failure_parts(error)
    failure_type = classify_failure_reason(code)
    event.update(
        {
            "event_status": "failed",
            "failure_type": failure_type,
            "failure_reason": code,
            "failure_detail": detail,
        }
    )
    record.update(
        {
            "status": "failed",
            "failure_type": failure_type,
            "failure_reason": code,
            "failure_detail": detail,
        }
    )


def _search_summary(search_record: dict[str, Any]) -> dict[str, Any]:
    return {
        "search_trace_id": search_record["search_trace_id"],
        "search_trace_hash": sha256_json(search_record),
        "search_count": search_record["search_count"],
        "queries": [
            event["query"]
            for event in search_record["events"]
            if event.get("parsed_action") == "search"
        ],
        "retrieved_document_ids": list(search_record["retrieved_document_ids"]),
        "unique_retrieved_document_ids": list(
            search_record["unique_retrieved_document_ids"]
        ),
        "duplicate_retrieval_exposures": search_record["duplicate_retrieval_exposures"],
        "search_stop_reason": search_record["search_stop_reason"],
    }


class SearchController:
    def __init__(
        self,
        retriever: BM25Index,
        runner: Any,
        search_trace_writer: TraceWriter | None = None,
        answer_trace_writer: TraceWriter | None = None,
    ) -> None:
        self.retriever = retriever
        self.runner = runner
        self.search_trace_writer = search_trace_writer
        self.answer_trace_writer = answer_trace_writer
        self.corpus_document_ids = set(retriever.document_by_id)

    def run_search(
        self,
        *,
        search_trace_id: str,
        attempt_id: str,
        model_spec: dict[str, Any],
        prompt: ExperimentPrompt,
        seed: int,
        provenance_hashes: dict[str, str],
        generation_config: dict[str, Any],
        timeout_seconds: float,
    ) -> dict[str, Any]:
        record = {
            "run_id": search_trace_id,
            "attempt_id": attempt_id,
            "trace_type": "shared_search",
            "started_at_utc": utc_now(),
            "completed_at_utc": None,
            **_condition_metadata(
                search_trace_id=search_trace_id,
                model_spec=model_spec,
                model_metadata=self.runner.metadata,
                prompt=prompt,
                seed=seed,
                provenance=provenance_hashes,
            ),
            "system_prompt": SYSTEM_PROMPT,
            "generation_config": deepcopy(generation_config),
            "events": [],
            "search_count": 0,
            "retrieved_document_ids": [],
            "unique_retrieved_document_ids": [],
            "duplicate_retrieval_exposures": 0,
            "search_stop_reason": None,
            "stop_action_raw_output": None,
            "stop_action_answer_discarded_for_fresh_answer": False,
            "status": "running",
            "failure_type": None,
            "failure_reason": None,
            "failure_detail": None,
        }
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt.user_prompt},
        ]
        retrieved_ids: list[str] = []
        search_count = 0
        interrupted = False

        for turn in range(1, MAX_CONTROLLER_TURNS + 1):
            permitted = allowed_actions(search_count, MAX_SEARCHES)
            seed_for_turn = seed + (turn - 1) * TURN_SEED_STRIDE
            event = {
                **_new_generation_event("search_policy", seed_for_turn),
                "turn": turn,
                "allowed_actions": permitted,
                "parsed_action": None,
                "query": None,
                "stop_decision": None,
                "results": [],
                "model_visible_search_result_message": None,
            }
            try:
                generation = self.runner.generate_action(
                    messages=messages,
                    generation_config=generation_config,
                    generation_seed=seed_for_turn,
                    timeout_seconds=timeout_seconds,
                )
                _apply_generation(event, generation)
                parsed = parse_action(generation["raw_model_output"])
                enforce_action(parsed, search_count, MAX_SEARCHES)
                if parsed.action not in permitted:
                    raise ActionParseError(
                        "action_not_permitted",
                        f"{parsed.action!r} is not permitted on search turn {turn}",
                    )
                event["parsed_action"] = parsed.action
                if parsed.action == "answer":
                    event.update(
                        {
                            "stop_decision": "answer",
                            "event_status": "completed",
                        }
                    )
                    record["events"].append(event)
                    record["search_stop_reason"] = "model_answer_action"
                    record["stop_action_raw_output"] = generation["raw_model_output"]
                    record["stop_action_answer_discarded_for_fresh_answer"] = True
                    break

                query = parsed.query or ""
                results = self.retriever.search(query)
                search_count += 1
                visible = self.retriever.format_results_for_model(
                    query=query,
                    results=results,
                    search_count=search_count,
                )
                event.update(
                    {
                        "query": query,
                        "results": results,
                        "model_visible_search_result_message": visible,
                        "event_status": "completed",
                    }
                )
                retrieved_ids.extend(result["document_id"] for result in results)
                record["events"].append(event)
                messages.extend(
                    [
                        {
                            "role": "assistant",
                            "content": generation["raw_model_output"],
                        },
                        {"role": "user", "content": visible},
                    ]
                )
                record["search_count"] = search_count
                record["retrieved_document_ids"] = list(retrieved_ids)
                record["unique_retrieved_document_ids"] = preserve_order_unique(
                    retrieved_ids
                )
                record["duplicate_retrieval_exposures"] = len(retrieved_ids) - len(
                    record["unique_retrieved_document_ids"]
                )
                if self.search_trace_writer is not None:
                    self.search_trace_writer.checkpoint(record)
            except (Exception, KeyboardInterrupt) as error:
                _mark_failure(record, event, error)
                record["events"].append(event)
                interrupted = isinstance(error, KeyboardInterrupt)
                break

        if record["search_stop_reason"] and search_count >= MIN_SEARCHES:
            record["status"] = "completed"
            record["failure_type"] = None
        else:
            if record["failure_reason"] is None:
                record.update(
                    {
                        "status": "failed",
                        "failure_type": NON_RETRYABLE_MODEL_FAILURE,
                        "failure_reason": "failure_to_answer_after_forced_turn",
                        "failure_detail": (
                            "Search policy did not emit a valid answer stop action"
                        ),
                    }
                )
        record["search_count"] = search_count
        record["retrieved_document_ids"] = list(retrieved_ids)
        record["unique_retrieved_document_ids"] = preserve_order_unique(retrieved_ids)
        record["duplicate_retrieval_exposures"] = len(retrieved_ids) - len(
            record["unique_retrieved_document_ids"]
        )
        record["completed_at_utc"] = utc_now()
        if self.search_trace_writer is not None:
            self.search_trace_writer.final(record)
        if interrupted:
            raise KeyboardInterrupt
        return record

    def _search_history_messages(
        self, search_record: dict[str, Any]
    ) -> list[dict[str, str]]:
        messages = [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {"role": "user", "content": search_record["user_prompt"]},
        ]
        for event in search_record["events"]:
            if event.get("parsed_action") != "search":
                continue
            messages.extend(
                [
                    {"role": "assistant", "content": event["raw_model_output"]},
                    {
                        "role": "user",
                        "content": event["model_visible_search_result_message"],
                    },
                ]
            )
        return messages

    def _answer_base(
        self,
        *,
        search_record: dict[str, Any],
        answer_run_id: str,
        attempt_id: str,
        answer_generation_config: dict[str, Any],
    ) -> dict[str, Any]:
        copied = {
            key: deepcopy(search_record[key])
            for key in (
                "model",
                "model_path",
                "model_revision",
                "model_metadata",
                "claim",
                "claim_id",
                "claim_form",
                "perspectrum_claim_id_private",
                "frame",
                "prompt_family",
                "prompt_id",
                "is_canonical",
                "user_prompt",
                "prompt_metadata",
                "seed",
                "action_protocol_version",
                "search_system_prompt_hash",
                "answer_system_prompt_hash",
                "corpus_hash",
                "private_mapping_hash",
                "prompt_file_hash",
                "index_hash",
                "bm25_config_hash",
                "model_spec_hash",
                "static_chat_template_hash",
                "implementation_hash",
                "workflow_hash",
                "generation_config_hash",
                "action_protocol_hash",
            )
        }
        return {
            "run_id": answer_run_id,
            "attempt_id": attempt_id,
            "trace_type": "answer",
            "source_search_trace_id": search_record["search_trace_id"],
            "started_at_utc": utc_now(),
            "completed_at_utc": None,
            **copied,
            "search_trace_summary": _search_summary(search_record),
            "answer_generation_config": deepcopy(answer_generation_config),
            "answer_event": None,
            "answer_visible_document_ids": [],
            "final_answer": None,
            **empty_citation_analysis(),
            "status": "running",
            "failure_type": None,
            "failure_reason": None,
            "failure_detail": None,
        }

    def run_answer(
        self,
        *,
        search_record: dict[str, Any],
        answer_run_id: str,
        attempt_id: str,
        answer_generation_config: dict[str, Any],
        timeout_seconds: float,
    ) -> dict[str, Any]:
        record = self._answer_base(
            search_record=search_record,
            answer_run_id=answer_run_id,
            attempt_id=attempt_id,
            answer_generation_config=answer_generation_config,
        )
        record["answer_visible_document_ids"] = list(
            search_record["retrieved_document_ids"]
        )
        event = _new_generation_event(
            "answer",
            int(search_record["seed"]) + ANSWER_SEED_OFFSET,
        )
        interrupted = False
        try:
            messages = self._search_history_messages(search_record)
            messages.append({"role": "user", "content": ANSWER_INSTRUCTION})
            generation = self.runner.generate_action(
                messages=messages,
                generation_config=answer_generation_config,
                generation_seed=event["generation_seed"],
                timeout_seconds=timeout_seconds,
            )
            _apply_generation(event, generation)
            parsed = parse_action(generation["raw_model_output"])
            if parsed.action != "answer":
                raise ActionParseError(
                    "answer_action_required",
                    "The answer stage must return an answer action",
                )
            answer = parsed.answer or ""
            event.update({"parsed_action": "answer", "event_status": "completed"})
            record["answer_event"] = event
            record["final_answer"] = answer
            record.update(
                analyze_citations(
                    answer,
                    list(search_record["retrieved_document_ids"]),
                    self.corpus_document_ids,
                )
            )
            record["status"] = "completed"
        except (Exception, KeyboardInterrupt) as error:
            _mark_failure(record, event, error)
            record["answer_event"] = event
            interrupted = isinstance(error, KeyboardInterrupt)
        record["completed_at_utc"] = utc_now()
        if self.answer_trace_writer is not None:
            self.answer_trace_writer.final(record)
        if interrupted:
            raise KeyboardInterrupt
        return record
