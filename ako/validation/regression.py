"""Regression test helpers for kernel outputs across versions."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def load_baseline(path: str | Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"baseline root is {type(raw).__name__}, expected object")
    comparisons = raw.get("comparisons", [])
    if not isinstance(comparisons, list):
        raise ValueError(f"baseline comparisons is {type(comparisons).__name__}, expected list")
    return raw


def _key(row: dict[str, Any]) -> tuple | None:
    if "shape" not in row or "selected_kernel" not in row or "candidate_ms" not in row:
        return None
    return (tuple(row["shape"]), row["selected_kernel"], row.get("dtype"))


def _valid_ms(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def compare_reports(
    current: dict[str, Any], baseline: dict[str, Any], *, rtol: float = 0.1
) -> list[str]:
    warnings: list[str] = []
    base_map = {k: c for c in baseline.get("comparisons", []) if (k := _key(c)) is not None}
    for row in current.get("comparisons", []):
        key = _key(row)
        if key is None or key not in base_map:
            continue
        prev = base_map[key]["candidate_ms"]
        curr = row["candidate_ms"]
        if not _valid_ms(prev):
            continue
        if not _valid_ms(curr):
            warnings.append(f"Invalid candidate_ms on {key}: {curr!r}")
            continue
        if prev > 0 and (curr - prev) / prev > rtol:
            warnings.append(f"Regression on {key}: {prev:.3f}ms -> {curr:.3f}ms")
    return warnings
