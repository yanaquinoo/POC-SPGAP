"""Read-only accelerator readiness checks performed before model loading."""

from __future__ import annotations

import subprocess
from typing import Any

from agent.config import GPU_PREFLIGHT_MIN_FREE_GIB


MIB_PER_GIB = 1024.0


def required_gpu_indices(model_specs: list[dict[str, Any]]) -> list[int]:
    indices: set[int] = set()
    for spec in model_specs:
        if not spec.get("require_gpu_only", False):
            continue
        max_memory = spec.get("max_memory", {})
        indices.update(int(index) for index in max_memory if isinstance(index, int))
    return sorted(indices)


def _nvidia_smi_inventory() -> list[dict[str, Any]]:
    """Query memory without creating a CUDA context on an already-full GPU."""
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    inventory = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        index, name, free_mib, total_mib = [part.strip() for part in line.split(",", 3)]
        inventory.append(
            {
                "index": int(index),
                "name": name,
                "free_gib": round(float(free_mib) / MIB_PER_GIB, 3),
                "total_gib": round(float(total_mib) / MIB_PER_GIB, 3),
            }
        )
    return inventory


def gpu_readiness_report(
    model_specs: list[dict[str, Any]],
    minimum_free_gib: float = GPU_PREFLIGHT_MIN_FREE_GIB,
) -> dict[str, Any]:
    """Report readiness without allocating model weights or creating CUDA contexts."""
    required = required_gpu_indices(model_specs)
    report: dict[str, Any] = {
        "required_gpu_indices": required,
        "minimum_free_gib_per_required_gpu": minimum_free_gib,
        "cuda_available": False,
        "visible_gpu_count": 0,
        "gpus": [],
        "ready": True,
        "blocking_reasons": [],
    }
    if not required:
        return report

    try:
        inventory = _nvidia_smi_inventory()
    except Exception as error:
        report["ready"] = False
        report["blocking_reasons"].append(
            f"nvidia-smi readiness query failed: {type(error).__name__}: {error}"
        )
        return report

    report["cuda_available"] = bool(inventory)
    report["visible_gpu_count"] = len(inventory)
    by_index = {item["index"]: item for item in inventory}
    for index in required:
        item = by_index.get(index)
        if item is None:
            report["ready"] = False
            report["blocking_reasons"].append(f"Required GPU {index} is not visible")
            continue
        report["gpus"].append(item)
        if item["free_gib"] < minimum_free_gib:
            report["ready"] = False
            report["blocking_reasons"].append(
                f"GPU {index} has {item['free_gib']:.3f} GiB free; "
                f"requires at least {minimum_free_gib:.3f} GiB"
            )
    return report
