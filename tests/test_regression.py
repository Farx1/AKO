import json

import pytest

from ako.validation.regression import compare_reports, load_baseline


def row(dtype, ms, shape=(4, 8), kernel="k"):
    out = {"shape": list(shape), "selected_kernel": kernel, "candidate_ms": ms}
    if dtype is not None:
        out["dtype"] = dtype
    return out


def report(*rows):
    return {"comparisons": list(rows)}


def test_stable_dtypes_no_warning():
    base = report(row("float16", 1.0), row("float32", 2.0))
    assert compare_reports(report(row("float16", 1.0), row("float32", 2.0)), base) == []


def test_only_degraded_dtype_flagged():
    base = report(row("float16", 1.0), row("float32", 2.0))
    current = report(row("float16", 1.0), row("float32", 3.0))
    warnings = compare_reports(current, base)
    assert len(warnings) == 1
    assert "float32" in warnings[0]
    assert "float16" not in warnings[0]


def test_missing_dtype_treated_as_none():
    warnings = compare_reports(report(row(None, 2.0)), report(row(None, 1.0)))
    assert len(warnings) == 1


def test_incomplete_rows_ignored():
    good = row("float16", 1.0)
    incomplete = [
        {"selected_kernel": "k", "candidate_ms": 9.0},
        {"shape": [4, 8], "candidate_ms": 9.0},
        {"shape": [4, 8], "selected_kernel": "k"},
    ]
    assert compare_reports(report(*incomplete, good), report(*incomplete, good)) == []


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, None, "abc"])
def test_invalid_current_warns(bad):
    warnings = compare_reports(report(row("float16", bad)), report(row("float16", 1.0)))
    assert len(warnings) == 1
    assert "Invalid" in warnings[0]


@pytest.mark.parametrize("bad", [None, "abc", float("nan")])
def test_invalid_baseline_ignored(bad):
    assert compare_reports(report(row("float16", 1.0)), report(row("float16", bad))) == []


def _write(tmp_path, payload):
    target = tmp_path / "base.json"
    target.write_text(json.dumps(payload))
    return target


def test_load_baseline_rejects_list_root(tmp_path):
    with pytest.raises(ValueError, match="root"):
        load_baseline(_write(tmp_path, []))


def test_load_baseline_rejects_string_comparisons(tmp_path):
    with pytest.raises(ValueError, match="comparisons"):
        load_baseline(_write(tmp_path, {"comparisons": "abc"}))


def test_load_baseline_returns_valid_file(tmp_path):
    assert load_baseline(_write(tmp_path, {"comparisons": []})) == {"comparisons": []}
