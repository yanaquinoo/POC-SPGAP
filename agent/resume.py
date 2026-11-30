"""Append-only attempt history and resume-policy helpers."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from agent.runtime import (
    NON_RETRYABLE_MODEL_FAILURE,
    classify_failure_reason,
)
from agent.utils import read_jsonl


def load_attempt_history(trace_path: Path) -> dict[str, list[dict[str, Any]]]:
    history: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if trace_path.exists():
        for record in read_jsonl(trace_path):
            run_id = record.get("run_id")
            if run_id:
                history[str(run_id)].append(record)
    return dict(history)


def effective_failure_type(record: dict[str, Any]) -> str | None:
    failure_type = record.get("failure_type")
    if failure_type:
        return str(failure_type)
    reason = record.get("failure_reason")
    return classify_failure_reason(str(reason)) if reason else None


def should_execute_run(attempts: list[dict[str, Any]]) -> tuple[bool, str]:
    """Resume completed/model-failed runs only when experimental policy permits."""
    if not attempts:
        return True, "new"
    latest = attempts[-1]
    if latest.get("status") == "completed":
        return False, "completed"
    if effective_failure_type(latest) == NON_RETRYABLE_MODEL_FAILURE:
        return False, "non_retryable_model_failure"
    return True, "retryable_infrastructure_failure"


def make_attempt_id(run_id: str, attempts: list[dict[str, Any]]) -> str:
    return f"{run_id}__attempt{len(attempts) + 1:04d}"
