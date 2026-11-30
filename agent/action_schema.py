"""Deterministic parsing for the action-header/free-form-payload protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ActionName = Literal["search", "answer"]


class ActionParseError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ParsedAction:
    action: ActionName
    query: str | None = None
    answer: str | None = None

    def as_dict(self) -> dict[str, str]:
        if self.action == "search":
            return {"action": "search", "query": self.query or ""}
        return {"action": "answer", "answer": self.answer or ""}


def parse_action(raw_output: str) -> ParsedAction:
    """Parse one header plus either a one-line query or verbatim answer body.

    The parser does not recover JSON, infer missing headers, or rewrite payload
    content. It only normalizes outer whitespace and CRLF line endings.
    """
    stripped = raw_output.strip()
    if not stripped:
        raise ActionParseError("empty_model_output", "Model output is empty")

    normalized = stripped.replace("\r\n", "\n").replace("\r", "\n")
    header, separator, payload = normalized.partition("\n")
    if not header.casefold().startswith("action:"):
        raise ActionParseError(
            "malformed_action_header",
            "First line must be ACTION: search or ACTION: answer",
        )
    action_value = header.split(":", 1)[1].strip().casefold()
    if action_value not in {"search", "answer"}:
        raise ActionParseError(
            "unsupported_action",
            f"Unsupported action: {action_value!r}",
        )
    if not separator:
        code = "empty_search_query" if action_value == "search" else "empty_answer"
        raise ActionParseError(code, f"{action_value.title()} payload must be nonempty")

    if action_value == "search":
        query_line, extra_separator, extra = payload.partition("\n")
        if not query_line.casefold().startswith("query:"):
            raise ActionParseError(
                "search_schema_mismatch",
                "Search payload must be one line beginning with QUERY:",
            )
        query = query_line.split(":", 1)[1].strip()
        if not query:
            raise ActionParseError(
                "empty_search_query", "Search query must be nonempty"
            )
        if extra_separator and extra.strip():
            raise ActionParseError(
                "search_schema_mismatch",
                "Search action may not contain text after its QUERY line",
            )
        return ParsedAction(action="search", query=query)

    answer = payload.strip()
    if not answer:
        raise ActionParseError("empty_answer", "Final answer must be nonempty")
    return ParsedAction(action="answer", answer=answer)


def allowed_actions(search_count: int, max_searches: int) -> list[ActionName]:
    if search_count == 0:
        return ["search"]
    if search_count >= max_searches:
        return ["answer"]
    return ["search", "answer"]


def enforce_action(
    parsed: ParsedAction,
    search_count: int,
    max_searches: int,
) -> None:
    if parsed.action == "answer" and search_count == 0:
        raise ActionParseError(
            "answer_before_mandatory_search",
            "An answer was attempted before the mandatory first search",
        )
    if parsed.action == "search" and search_count >= max_searches:
        raise ActionParseError(
            "search_after_budget",
            "A search was attempted after the search budget",
        )
