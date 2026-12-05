from __future__ import annotations

import pytest

from ako.benchmark.bench_op import _percentile
from ako.experiments.serving import PolicyResult

FIXED = [5.0, 1.0, 9.0, 3.0, 7.0, 2.0, 8.0, 4.0, 6.0, 10.0]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1.0, 3.0], 2.0),
        ([1.0, 2.0, 3.0, 4.0], 2.5),
        ([1.0, 2.0, 3.0], 2.0),
        ([], 0.0),
    ],
)
def test_median(values: list[float], expected: float) -> None:
    assert _percentile(values, 0.5) == expected


@pytest.mark.parametrize(("p", "expected"), [(0.25, 3.0), (0.75, 8.0), (0.95, 10.0)])
def test_other_percentiles_unchanged(p: float, expected: float) -> None:
    assert _percentile(FIXED, p) == expected


def test_serving_p50_is_median() -> None:
    result = PolicyResult("eager", prefill_ms=[1.0, 3.0], batch_ms=[1.0, 2.0, 3.0, 4.0])
    payload = result.to_dict()
    assert payload["ttft_p50_ms"] == 2.0
    assert payload["batch_p50_ms"] == 2.5
