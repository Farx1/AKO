"""Regression test helpers for kernel outputs across versions."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def load_baseline(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _key(row: dict[str, Any]) -> tuple | None:
    if "shape" not in row or "selected_kernel" not in row or "candidate_ms" not in row:
        return None
    return (tuple(row["shape"]), row["selected_kernel"], row.get("dtype"))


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
        if not (_is_number(prev) and _is_number(curr)):
            continue
        if not math.isfinite(prev) or prev <= 0:
            continue
        if not math.isfinite(curr) or curr < 0:
            warnings.append(f"Invalid measurement on {key}: {curr}ms")
            continue
        if (curr - prev) / prev > rtol:
            warnings.append(f"Regression on {key}: {prev:.3f}ms -> {curr:.3f}ms")
    return warnings
