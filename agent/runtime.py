"""Failure classification and implementation provenance for the release runner."""

from __future__ import annotations

from agent.config import AGENT_DIR
from agent.utils import sha256_file, sha256_json


EXPERIMENT_IMPLEMENTATION_FILES = (
    "action_schema.py",
    "citations.py",
    "config.py",
    "runtime.py",
    "controller.py",
    "corpus.py",
    "hardware.py",
    "model_runner.py",
    "prompts.py",
    "retriever.py",
    "run_experiment.py",
    "resume.py",
    "trace_log.py",
    "utils.py",
)


def experiment_implementation_hash() -> str:
    return sha256_json(
        {
            name: sha256_file(AGENT_DIR / name)
            for name in EXPERIMENT_IMPLEMENTATION_FILES
        }
    )


RETRYABLE_INFRASTRUCTURE_FAILURE = "retryable_infrastructure_failure"
NON_RETRYABLE_MODEL_FAILURE = "non_retryable_model_failure"

NON_RETRYABLE_MODEL_REASONS = {
    "malformed_json",  # legacy traces
    "action_object_required",  # legacy traces
    "empty_model_output",
    "malformed_action_header",
    "unsupported_action",
    "search_schema_mismatch",
    "answer_schema_mismatch",
    "empty_search_query",
    "empty_answer",
    "answer_before_mandatory_search",
    "search_after_budget",
    "action_not_permitted",
    "failure_to_answer_after_forced_turn",
    "answer_action_required",
}
RETRYABLE_INFRASTRUCTURE_REASONS = {
    "hardware_error",
    "cuda_error",
    "filesystem_error",
    "model_loading_error",
    "model_generation_error",
    "generation_timeout",
    "process_interruption",
    "controller_error",
}


def classify_failure_reason(reason: str) -> str:
    if reason in NON_RETRYABLE_MODEL_REASONS:
        return NON_RETRYABLE_MODEL_FAILURE
    if reason in RETRYABLE_INFRASTRUCTURE_REASONS:
        return RETRYABLE_INFRASTRUCTURE_FAILURE
    # Unknown controller/runtime errors are treated as infrastructure so a
    # transient implementation or platform failure does not drop a condition.
    return RETRYABLE_INFRASTRUCTURE_FAILURE
