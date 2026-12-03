from ako.validation.regression import compare_reports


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


def test_nan_current_flagged():
    assert (
        len(compare_reports(report(row("float16", float("nan"))), report(row("float16", 1.0)))) == 1
    )


def test_inf_current_flagged():
    assert (
        len(compare_reports(report(row("float16", float("inf"))), report(row("float16", 1.0)))) == 1
    )


def test_negative_current_flagged():
    assert len(compare_reports(report(row("float16", -1.0)), report(row("float16", 1.0)))) == 1


def test_none_current_ignored():
    assert compare_reports(report(row("float16", None)), report(row("float16", 1.0))) == []


def test_none_baseline_ignored():
    assert compare_reports(report(row("float16", 1.0)), report(row("float16", None))) == []


def test_non_numeric_ignored():
    assert compare_reports(report(row("float16", "abc")), report(row("float16", 1.0))) == []


def test_nan_baseline_ignored():
    assert compare_reports(report(row("float16", 1.0)), report(row("float16", float("nan")))) == []
