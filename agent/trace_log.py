"""Incremental event checkpoints and final one-record-per-attempt JSONL traces."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from agent.utils import append_jsonl, utc_now


class TraceWriter:
    def __init__(self, final_path: Path, checkpoint_path: Path) -> None:
        self.final_path = final_path
        self.checkpoint_path = checkpoint_path

    def checkpoint(self, record: dict[str, Any]) -> None:
        snapshot = deepcopy(record)
        snapshot["checkpoint_time_utc"] = utc_now()
        snapshot["status"] = "running"
        append_jsonl(self.checkpoint_path, snapshot)

    def final(self, record: dict[str, Any]) -> None:
        append_jsonl(self.final_path, record)
