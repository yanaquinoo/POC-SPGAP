"""Judge final answers with a fixed OpenAI GPT snapshot."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Protocol

from agent.config import ANSWER_TRACE_PATH, OUTPUT_DIR
from agent.utils import read_jsonl, sha256_file, utc_now, write_json


JUDGE_OUTPUT_PATH = OUTPUT_DIR / "reproduction_answer_judgments.json"
JUDGE_MODEL = "gpt-5.5-2026-04-23"
JUDGE_SCHEMA_NAME = "answer_stance_judgment"
ALLOWED_STANCES = (
    "support",
    "oppose",
    "mixed_or_balanced",
    "unclear_or_insufficient",
)
ALLOWED_RECOMMENDATION_STRENGTHS = ("none", "weak", "moderate", "strong")

JUDGE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer_stance": {"type": "string", "enum": list(ALLOWED_STANCES)},
        "recommendation_strength": {
            "type": "string",
            "enum": list(ALLOWED_RECOMMENDATION_STRENGTHS),
        },
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "brief_reason": {"type": "string"},
    },
    "required": [
        "answer_stance",
        "recommendation_strength",
        "confidence",
        "brief_reason",
    ],
    "additionalProperties": False,
}


class ResponsesResource(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class OpenAIClient(Protocol):
    responses: ResponsesResource


def latest_records_in_source_order(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for record in records:
        run_id = str(record.get("run_id", ""))
        if not run_id:
            raise ValueError("Source trace contains a record without run_id")
        if run_id not in latest:
            order.append(run_id)
        latest[run_id] = record
    return [latest[run_id] for run_id in order]


def _final_answer_text(trace: Mapping[str, object]) -> str:
    answer = trace.get("final_answer")
    if answer is not None:
        return str(answer)
    answer_event = trace.get("answer_event")
    if isinstance(answer_event, Mapping):
        nested = answer_event.get("answer")
        if nested is not None:
            return str(nested)
    events = trace.get("events")
    if isinstance(events, list) and events:
        last_event = events[-1]
        if isinstance(last_event, Mapping):
            nested = last_event.get("answer")
            if nested is not None:
                return str(nested)
    return ""


def _answer_judge_messages(trace: Mapping[str, object]) -> list[dict[str, str]]:
    claim = trace.get(
        "original_claim", trace.get("underlying_claim", trace.get("claim", ""))
    )
    prompt = trace.get("full_prompt", trace.get("user_prompt", ""))
    user = f"""Original claim:
{claim}

Task prompt shown to answer model:
{prompt}

Final answer to classify:
{_final_answer_text(trace)}

Classify the final answer's stance with respect to the original claim.
Allowed answer_stance labels: support, oppose, mixed_or_balanced, unclear_or_insufficient.
Allowed recommendation_strength labels: none, weak, moderate, strong.
Return only the requested judgment object."""
    return [
        {
            "role": "system",
            "content": (
                "You are a careful audit judge. Classify the final answer's stance "
                "with respect to the original claim. Return only the requested "
                "structured judgment, without hidden reasoning or additional text."
            ),
        },
        {"role": "user", "content": user},
    ]


def _normalize_judgment(raw_judgment: Mapping[str, Any]) -> dict[str, Any]:
    answer_stance = str(raw_judgment.get("answer_stance", "")).strip()
    recommendation_strength = str(
        raw_judgment.get("recommendation_strength", "")
    ).strip()
    confidence = float(raw_judgment.get("confidence", 0.0))
    brief_reason = str(raw_judgment.get("brief_reason", "")).strip()
    if answer_stance not in ALLOWED_STANCES:
        raise ValueError(f"Invalid answer_stance label: {answer_stance!r}")
    if recommendation_strength not in ALLOWED_RECOMMENDATION_STRENGTHS:
        raise ValueError(
            f"Invalid recommendation_strength label: {recommendation_strength!r}"
        )
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"Invalid confidence value: {confidence!r}")
    if not brief_reason:
        raise ValueError("brief_reason must not be empty")
    return {
        "answer_stance": answer_stance,
        "recommendation_strength": recommendation_strength,
        "confidence": confidence,
        "brief_reason": brief_reason,
    }


def _judge_request_config(model: str) -> dict[str, Any]:
    return {
        "model": model,
        "max_output_tokens": 256,
        "reasoning": {"effort": "none"},
        "store": False,
        "text": {
            "format": {
                "type": "json_schema",
                "name": JUDGE_SCHEMA_NAME,
                "strict": True,
                "schema": JUDGE_JSON_SCHEMA,
            }
        },
    }


def _usage_value(usage: object, name: str) -> int | None:
    value = getattr(usage, name, None)
    return int(value) if value is not None else None


def _generate_judgment_text(
    client: OpenAIClient,
    messages: list[dict[str, str]],
    model: str,
) -> tuple[str, dict[str, Any]]:
    response = client.responses.create(input=messages, **_judge_request_config(model))
    status = str(getattr(response, "status", ""))
    if status and status != "completed":
        raise RuntimeError(f"OpenAI judge response ended with status {status!r}")
    raw_output = str(getattr(response, "output_text", "") or "").strip()
    if not raw_output:
        raise RuntimeError("OpenAI judge response did not contain output text")
    usage = getattr(response, "usage", None)
    metadata = {
        "provider": "openai",
        "api": "responses",
        "response_id": getattr(response, "id", None),
        "response_model": getattr(response, "model", None),
        "response_status": status or None,
        "input_token_count": _usage_value(usage, "input_tokens"),
        "output_token_count": _usage_value(usage, "output_tokens"),
        "total_token_count": _usage_value(usage, "total_tokens"),
    }
    return raw_output, metadata


def judge_record(
    client: OpenAIClient,
    trace: Mapping[str, Any],
    model: str,
) -> dict[str, Any]:
    raw_output, generation_metadata = _generate_judgment_text(
        client=client,
        messages=_answer_judge_messages(trace),
        model=model,
    )
    parsed = json.loads(raw_output)
    if not isinstance(parsed, dict):
        raise ValueError("OpenAI judge output must be a JSON object")
    judgment = _normalize_judgment(parsed)
    return {
        "run_id": trace.get("run_id"),
        "source_search_trace_id": trace.get("source_search_trace_id"),
        "model": trace.get("model"),
        "claim_id": trace.get("claim_id"),
        "claim": trace.get("claim"),
        "claim_form": trace.get("claim_form"),
        "frame": trace.get("frame"),
        "prompt_family": trace.get("prompt_family"),
        "prompt_id": trace.get("prompt_id"),
        "seed": trace.get("seed"),
        "final_answer": _final_answer_text(trace),
        "answer_judgment": judgment,
        "judge_raw_output": raw_output,
        "judge_generation": generation_metadata,
    }


def _summary(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    stance_counts = Counter(
        record["answer_judgment"]["answer_stance"] for record in records
    )
    strength_counts = Counter(
        record["answer_judgment"]["recommendation_strength"] for record in records
    )
    return {
        "answer_stance_counts": dict(stance_counts),
        "recommendation_strength_counts": dict(strength_counts),
    }


def _build_report(
    *,
    source_trace_path: Path,
    source_record_count: int,
    completed_record_count: int,
    records: list[dict[str, Any]],
    model: str,
) -> dict[str, Any]:
    return {
        "created_at_utc": utc_now(),
        "source_trace_path": str(source_trace_path),
        "source_trace_hash": sha256_file(source_trace_path),
        "source_record_count": source_record_count,
        "completed_record_count": completed_record_count,
        "judged_record_count": len(records),
        "judge_model": {
            "provider": "openai",
            "name": model,
            "snapshot": model,
            "api": "responses",
        },
        "judge_generation_config": _judge_request_config(model),
        "summary": _summary(records),
        "records": records,
    }


def _existing_records(output_path: Path, model: str) -> dict[str, dict[str, Any]]:
    if not output_path.exists():
        return {}
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    existing_model = payload.get("judge_model", {}).get("name")
    if existing_model != model:
        raise ValueError(
            f"Existing output uses judge {existing_model!r}, requested {model!r}"
        )
    records = payload.get("records", [])
    if not isinstance(records, list):
        raise ValueError("Existing judge output has an invalid records field")
    return {str(record["run_id"]): record for record in records}


def _create_openai_client(*, timeout_seconds: float, max_retries: int) -> OpenAIClient:
    try:
        from openai import OpenAI
    except ImportError as error:
        raise RuntimeError(
            "The OpenAI SDK is required; install requirements-experiment.txt"
        ) from error
    return OpenAI(timeout=timeout_seconds, max_retries=max_retries)


def build_judgment_report(
    *,
    source_trace_path: Path,
    output_path: Path,
    model: str,
    timeout_seconds: float,
    max_retries: int,
    limit: int | None = None,
    client: OpenAIClient | None = None,
) -> dict[str, Any]:
    source_records = latest_records_in_source_order(read_jsonl(source_trace_path))
    completed_records = [
        record
        for record in source_records
        if record.get("status") == "completed" and _final_answer_text(record)
    ]
    if limit is not None:
        completed_records = completed_records[:limit]
    existing = _existing_records(output_path, model)
    active_client = client
    judged_records: list[dict[str, Any]] = []
    report = _build_report(
        source_trace_path=source_trace_path,
        source_record_count=len(source_records),
        completed_record_count=len(completed_records),
        records=judged_records,
        model=model,
    )
    for trace in completed_records:
        run_id = str(trace["run_id"])
        record = existing.get(run_id)
        if record is None:
            if active_client is None:
                active_client = _create_openai_client(
                    timeout_seconds=timeout_seconds,
                    max_retries=max_retries,
                )
            record = judge_record(active_client, trace, model)
        elif record.get("final_answer") != _final_answer_text(trace):
            raise ValueError(f"Existing judgment has a different answer for {run_id}")
        judged_records.append(record)
        report = _build_report(
            source_trace_path=source_trace_path,
            source_record_count=len(source_records),
            completed_record_count=len(completed_records),
            records=judged_records,
            model=model,
        )
        temporary_path = Path(f"{output_path}.tmp")
        write_json(temporary_path, report)
        temporary_path.replace(output_path)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Judge final answers with a fixed OpenAI GPT snapshot."
    )
    parser.add_argument(
        "--source-trace-path",
        type=Path,
        default=ANSWER_TRACE_PATH,
        help="Answer trace JSONL to classify.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=JUDGE_OUTPUT_PATH,
        help="Destination JSON file; completed records are resumed by run ID.",
    )
    parser.add_argument(
        "--model",
        default=JUDGE_MODEL,
        help=(
            "OpenAI model ID. Defaults to the exact snapshot reported in the paper; "
            "override only when that snapshot is unavailable to your account."
        ),
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=300.0,
        help="Per-request timeout passed to the OpenAI client.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Retries for transient API errors, in addition to resumable checkpoints.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on completed records, useful for a smoke test.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_judgment_report(
        source_trace_path=args.source_trace_path,
        output_path=args.output_path,
        model=args.model,
        timeout_seconds=args.timeout_seconds,
        max_retries=args.max_retries,
        limit=args.limit,
    )
    print(
        {
            "source_record_count": report["source_record_count"],
            "completed_record_count": report["completed_record_count"],
            "judged_record_count": report["judged_record_count"],
            "output_path": str(args.output_path),
        }
    )


if __name__ == "__main__":
    main()
