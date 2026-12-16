"""Tests for the kernel registry and the adaptive selector."""

from __future__ import annotations

import importlib
import time

import pytest
import torch

from ako.dispatcher.cache import KernelCache
from ako.dispatcher.hardware import get_device_info
from ako.dispatcher.registry import KernelEntry, KernelRegistry
from ako.dispatcher.selector import KernelSelector, shape_key
from ako.ops._registry import register_all
from ako.ops.rmsnorm_ref import rmsnorm_ref, rmsnorm_residual_ref
from ako.validation.numerical import output_layout_mismatch


def _selector(tmp_path, registry: KernelRegistry, **kwargs) -> KernelSelector:
    return KernelSelector(
        registry=registry,
        cache=KernelCache(path=tmp_path / "cache.json"),
        warmup=1,
        repeats=3,
        **kwargs,
    )


def _registry_with(*entries: KernelEntry) -> KernelRegistry:
    registry = KernelRegistry()
    for entry in entries:
        registry.register(entry)
    return registry


def _baseline(fn=rmsnorm_ref, priority: int = 10) -> KernelEntry:
    return KernelEntry("rmsnorm", "rmsnorm_ref", fn, backend="pytorch", priority=priority)


def test_kernel_registry() -> None:
    registry = _registry_with(_baseline())
    assert registry.default("rmsnorm") is not None
    assert registry.get("rmsnorm", "rmsnorm_ref") is not None
    assert registry.list_ops() == ["rmsnorm"]


def test_registry_replaces_same_named_kernel() -> None:
    registry = _registry_with(_baseline(), _baseline())
    assert len(registry.list_kernels("rmsnorm")) == 1


def test_registry_orders_by_priority() -> None:
    registry = _registry_with(
        KernelEntry("rmsnorm", "low", rmsnorm_ref, backend="triton", priority=1),
        _baseline(priority=99),
    )
    assert registry.default("rmsnorm").kernel_name == "rmsnorm_ref"


def test_shape_key_separates_dtype_and_variant() -> None:
    x = torch.randn(2, 4, dtype=torch.float32)
    assert shape_key((x,)) != shape_key((x.half(),))
    assert shape_key((x,), "neox") != shape_key((x,), "interleaved")


def test_shape_key_separates_dtype_of_later_tensors() -> None:
    x = torch.randn(2, 4, dtype=torch.float16)
    weight = torch.ones(4, dtype=torch.float16)
    assert shape_key((x, weight)) != shape_key((x, weight.float()))


def _wrong_on_fp32_weight(x, weight, eps=1e-6):
    if weight.dtype == torch.float32:
        return torch.zeros_like(x)
    return rmsnorm_ref(x, weight, eps)


def _fp32_sensitive_registry() -> KernelRegistry:
    return _registry_with(
        _baseline(),
        KernelEntry(
            "rmsnorm", "wrong_on_fp32", _wrong_on_fp32_weight, backend="triton", priority=5
        ),
    )


def test_selector_revalidates_when_only_weight_dtype_changes(tmp_path) -> None:
    selector = _selector(tmp_path, _fp32_sensitive_registry(), allow_cpu_tuning=True)
    x = torch.randn(2, 8, 32).half()
    weight = torch.ones(32).half()

    first = selector.select_entry("rmsnorm", x, weight)
    second = selector.select_entry("rmsnorm", x, weight.float())

    assert not any("wrong_on_fp32" in reason for reason in first.rejected)
    assert second.source != "cache"
    assert any("wrong_on_fp32" in reason for reason in second.rejected)
    assert second.entry.kernel_name == "rmsnorm_ref"
    assert len(selector.cache) == 2


def test_selector_ignores_cache_entry_written_before_later_dtypes_were_keyed(tmp_path) -> None:
    selector = _selector(tmp_path, _fp32_sensitive_registry(), allow_cpu_tuning=True)
    x = torch.randn(2, 8, 32).half()
    weight = torch.ones(32).float()
    legacy_key = f"{tuple(x.shape)}_float16_{tuple(weight.shape)}"
    gpu_key = get_device_info(x.device).cache_key
    selector.cache.set(gpu_key, "rmsnorm", legacy_key, "wrong_on_fp32")

    result = selector.select_entry("rmsnorm", x, weight)

    assert result.source != "cache"
    assert result.entry.kernel_name == "rmsnorm_ref"


def test_select_memo_separates_dtype_of_later_tensors(tmp_path) -> None:
    selector = _selector(tmp_path, _fp32_sensitive_registry(), allow_cpu_tuning=True)
    x = torch.randn(2, 8, 32).half()
    weight = torch.ones(32).half()

    selector.select("rmsnorm", x, weight)
    selector.select("rmsnorm", x, weight.float())

    assert len(selector._memo) == 2


def test_selector_fallback_cpu(tmp_path) -> None:
    selector = _selector(tmp_path, _registry_with(_baseline()), auto_tune=False)
    x = torch.randn(2, 16, 32)
    weight = torch.ones(32)
    out = selector.select("rmsnorm", x, weight)(x, weight)
    assert out.shape == x.shape


def test_selector_unknown_op(tmp_path) -> None:
    selector = _selector(tmp_path, KernelRegistry())
    with pytest.raises(ValueError, match="No kernels registered"):
        selector.select("nope", torch.randn(2))


def test_selector_prefers_faster_valid_kernel(tmp_path) -> None:
    def slow(x, weight, eps=1e-6):
        time.sleep(0.002)
        return rmsnorm_ref(x, weight, eps)

    registry = _registry_with(
        _baseline(fn=slow),
        KernelEntry("rmsnorm", "fast", rmsnorm_ref, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)

    x, weight = torch.randn(2, 8, 32), torch.ones(32)
    result = selector.select_entry("rmsnorm", x, weight)

    assert result.entry.kernel_name == "fast"
    assert result.candidates_evaluated == 2
    assert result.speedup > 1.0


def test_selector_rejects_numerically_wrong_kernel(tmp_path) -> None:
    def wrong(x, weight, eps=1e-6):
        return torch.zeros_like(x)

    registry = _registry_with(
        _baseline(),
        KernelEntry("rmsnorm", "wrong", wrong, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)

    result = selector.select_entry("rmsnorm", torch.randn(2, 8, 32), torch.ones(32))

    assert result.entry.kernel_name == "rmsnorm_ref"
    assert any("wrong" in reason for reason in result.rejected)


def _mutate_x(x, weight, eps=1e-6):
    out = rmsnorm_ref(x, weight, eps)
    x.mul_(2)
    return out


def _mutate_weight(x, weight, eps=1e-6):
    out = rmsnorm_ref(x, weight, eps)
    weight.add_(1)
    return out


@pytest.mark.parametrize("mutator", [_mutate_x, _mutate_weight])
def test_selector_rejects_candidate_mutating_inputs(tmp_path, mutator) -> None:
    def slow(x, weight, eps=1e-6):
        time.sleep(0.002)
        return rmsnorm_ref(x, weight, eps)

    registry = _registry_with(
        _baseline(fn=slow),
        KernelEntry("rmsnorm", "a_inplace", mutator, backend="triton", priority=6),
        KernelEntry("rmsnorm", "z_good", rmsnorm_ref, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)

    x, weight = torch.randn(2, 8, 32), torch.ones(32)
    x_before, weight_before = x.clone(), weight.clone()
    result = selector.select_entry("rmsnorm", x, weight)

    assert any("a_inplace" in r and "modified its inputs in place" in r for r in result.rejected)
    assert torch.equal(x, x_before)
    assert torch.equal(weight, weight_before)
    assert result.entry.kernel_name == "z_good"
    assert result.candidates_evaluated == 2


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_selector_rejects_non_finite_kernel(tmp_path, bad) -> None:
    def non_finite(x, weight, eps=1e-6):
        return torch.full_like(x, bad)

    registry = _registry_with(
        _baseline(),
        KernelEntry("rmsnorm", "non_finite", non_finite, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)

    result = selector.select_entry("rmsnorm", torch.randn(2, 8, 32), torch.ones(32))

    assert result.entry.kernel_name == "rmsnorm_ref"
    assert any("non_finite" in r and "non-finite output" in r for r in result.rejected)


@pytest.mark.parametrize("nan_index", [0, 1])
def test_selector_rejects_nan_in_any_output_tensor(tmp_path, nan_index) -> None:
    def pair(x, weight, eps=1e-6):
        return rmsnorm_ref(x, weight, eps), x.clone()

    def nan_in_pair(x, weight, eps=1e-6):
        out = list(pair(x, weight, eps))
        out[nan_index] = torch.full_like(x, float("nan"))
        return tuple(out)

    registry = _registry_with(
        _baseline(pair),
        KernelEntry("rmsnorm", "nan_pair", nan_in_pair, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)

    result = selector.select_entry("rmsnorm", torch.randn(2, 8, 32), torch.ones(32))

    assert result.entry.kernel_name == "rmsnorm_ref"
    assert any("nan_pair" in r and "non-finite output" in r for r in result.rejected)


def test_selector_rejects_candidate_with_other_dtype(tmp_path) -> None:
    def widened(x, weight, eps=1e-6):
        return rmsnorm_ref(x, weight, eps).double()

    registry = _registry_with(
        _baseline(),
        KernelEntry("rmsnorm", "widened", widened, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)

    result = selector.select_entry("rmsnorm", torch.randn(2, 8, 32), torch.ones(32))

    assert result.entry.kernel_name == "rmsnorm_ref"
    assert any("widened" in r and "float64" in r and "float32" in r for r in result.rejected)


@pytest.mark.parametrize("wide_index", [0, 1])
def test_selector_rejects_other_dtype_in_any_residual_output(tmp_path, wide_index) -> None:
    def widened_pair(x, residual, weight, eps=1e-6):
        out = list(rmsnorm_residual_ref(x, residual, weight, eps))
        out[wide_index] = out[wide_index].double()
        return tuple(out)

    registry = KernelRegistry()
    registry.register(
        KernelEntry("rmsnorm_residual", "ref", rmsnorm_residual_ref, backend="pytorch", priority=10)
    )
    registry.register(
        KernelEntry("rmsnorm_residual", "widened", widened_pair, backend="triton", priority=5)
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)

    x = torch.randn(2, 8, 32)
    result = selector.select_entry("rmsnorm_residual", x, torch.randn_like(x), torch.ones(32))

    assert result.entry.kernel_name == "ref"
    assert any("widened" in r and f"output {wide_index}" in r for r in result.rejected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_selector_accepts_candidate_keeping_input_dtype(tmp_path, dtype) -> None:
    def same_dtype(x, weight, eps=1e-6):
        return rmsnorm_ref(x, weight, eps)

    registry = _registry_with(
        _baseline(),
        KernelEntry("rmsnorm", "same_dtype", same_dtype, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)

    result = selector.select_entry(
        "rmsnorm", torch.randn(2, 8, 32).to(dtype), torch.ones(32, dtype=dtype)
    )

    assert result.rejected == ()
    assert result.candidates_evaluated == 2


def test_output_layout_mismatch_reports_dtype_device_and_index() -> None:
    ref = (torch.zeros(2, device="meta"), torch.zeros(2, device="meta"))
    assert output_layout_mismatch(ref, ref) is None
    assert "dtype" in output_layout_mismatch(ref, (ref[0], ref[1].double()))
    assert "output 1" in output_layout_mismatch(ref, (ref[0], ref[1].double()))
    assert "device" in output_layout_mismatch(torch.zeros(2), torch.zeros(2, device="meta"))
    assert output_layout_mismatch(ref, ref[:1]) is None


def test_selector_survives_broken_kernel(tmp_path) -> None:
    def broken(x, weight, eps=1e-6):
        raise RuntimeError("kernel launch failed")

    registry = _registry_with(
        _baseline(),
        KernelEntry("rmsnorm", "broken", broken, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)

    result = selector.select_entry("rmsnorm", torch.randn(2, 8, 32), torch.ones(32))

    assert result.entry.kernel_name == "rmsnorm_ref"
    assert any("kernel launch failed" in reason for reason in result.rejected)


def test_selection_is_cached_and_reused(tmp_path) -> None:
    registry = _registry_with(
        _baseline(),
        KernelEntry("rmsnorm", "alt", rmsnorm_ref, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)
    x, weight = torch.randn(2, 8, 32), torch.ones(32)

    first = selector.select_entry("rmsnorm", x, weight)
    second = selector.select_entry("rmsnorm", x, weight)

    assert first.source == "benchmark"
    assert second.source == "cache"
    assert second.from_cache
    assert second.entry.kernel_name == first.entry.kernel_name
    assert selector.cache.stats().hits == 1


def test_select_memoizes_hot_path(tmp_path) -> None:
    """Repeated dispatch must not re-touch the persistent cache."""
    selector = _selector(tmp_path, _registry_with(_baseline()), auto_tune=False)
    x, weight = torch.randn(2, 8, 32), torch.ones(32)

    for _ in range(5):
        selector.select("rmsnorm", x, weight)
    assert selector.cache.stats().total == 1

    selector.clear_memo()
    selector.select("rmsnorm", x, weight)
    assert selector.cache.stats().total == 2


def test_memo_distinguishes_shape_dtype_and_variant(tmp_path) -> None:
    selector = _selector(tmp_path, _registry_with(_baseline()), auto_tune=False)
    weight = torch.ones(32)

    selector.select("rmsnorm", torch.randn(2, 8, 32), weight)
    selector.select("rmsnorm", torch.randn(4, 8, 32), weight)
    selector.select("rmsnorm", torch.randn(2, 8, 32).half(), weight)
    selector.select("rmsnorm", torch.randn(2, 8, 32), weight, extra_key="variant")

    assert selector.cache.stats().total == 4


def test_forced_kernel_bypasses_cache(tmp_path) -> None:
    registry = _registry_with(
        _baseline(),
        KernelEntry("rmsnorm", "alt", rmsnorm_ref, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)
    x, weight = torch.randn(2, 8, 32), torch.ones(32)

    result = selector.select_entry("rmsnorm", x, weight, forced="alt")
    assert result.entry.kernel_name == "alt"
    assert result.source == "forced"
    assert len(selector.cache) == 0


def test_selection_result_to_dict(tmp_path) -> None:
    selector = _selector(tmp_path, _registry_with(_baseline()), auto_tune=False)
    payload = selector.select_entry("rmsnorm", torch.randn(2, 4), torch.ones(4)).to_dict()
    assert payload["selected_kernel"] == "rmsnorm_ref"
    assert payload["operation"] == "rmsnorm"
    assert payload["source"] == "default"


def _hardcoded_eps(x, weight, eps=1e-6):
    return rmsnorm_ref(x, weight, 1e-6)


def _honest_eps(x, weight, eps=1e-6):
    return rmsnorm_ref(x, weight, eps)


def test_selector_rejects_candidate_ignoring_call_eps(tmp_path) -> None:
    registry = _registry_with(
        _baseline(),
        KernelEntry("rmsnorm", "hardcoded", _hardcoded_eps, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)

    result = selector.select_entry(
        "rmsnorm",
        torch.randn(2, 8, 32) * 0.01,
        torch.ones(32),
        extra_key="eps=0.1",
        call_kwargs={"eps": 1e-1},
    )

    assert result.entry.kernel_name == "rmsnorm_ref"
    assert any("hardcoded" in r and "max_error=" in r and "> budget=" in r for r in result.rejected)


@pytest.mark.parametrize("eps", [1e-6, 1e-1])
def test_selector_accepts_candidate_respecting_call_eps(tmp_path, eps) -> None:
    registry = _registry_with(
        _baseline(),
        KernelEntry("rmsnorm", "honest", _honest_eps, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)

    result = selector.select_entry(
        "rmsnorm",
        torch.randn(2, 8, 32) * 0.01,
        torch.ones(32),
        extra_key=f"eps={eps!r}",
        call_kwargs={"eps": eps},
    )

    assert result.candidates_evaluated == 2
    assert not any("honest" in r for r in result.rejected)


def _misnamed_eps(x, weight, e=1e-6):
    return rmsnorm_ref(x, weight, e)


def _without_eps(x, weight):
    return rmsnorm_ref(x, weight)


@pytest.mark.parametrize("name,fn", [("misnamed", _misnamed_eps), ("noeps", _without_eps)])
def test_selector_rejects_candidate_whose_signature_cannot_take_eps(tmp_path, name, fn) -> None:
    registry = _registry_with(
        _baseline(),
        KernelEntry("rmsnorm", name, fn, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)

    result = selector.select_entry(
        "rmsnorm",
        torch.randn(2, 8, 32),
        torch.ones(32),
        extra_key="eps=1e-06",
        call_kwargs={"eps": 1e-6},
    )

    assert result.entry.kernel_name == "rmsnorm_ref"
    assert any(name in r and "TypeError" in r and "eps" in r for r in result.rejected)


def test_rmsnorm_wrappers_key_the_cache_on_eps(tmp_path, monkeypatch) -> None:
    rmsnorm_module = importlib.import_module("ako.ops.rmsnorm")
    registry = _registry_with(
        _baseline(),
        KernelEntry("rmsnorm", "honest", _honest_eps, backend="triton", priority=5),
        KernelEntry(
            "rmsnorm_residual",
            "rmsnorm_residual_ref",
            rmsnorm_residual_ref,
            backend="pytorch",
            priority=10,
        ),
        KernelEntry(
            "rmsnorm_residual",
            "residual_alt",
            rmsnorm_residual_ref,
            backend="triton",
            priority=5,
        ),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)
    monkeypatch.setattr(rmsnorm_module, "get_selector", lambda: selector)
    x, residual, weight = torch.randn(2, 8, 32), torch.randn(2, 8, 32), torch.ones(32)

    for eps in (1e-6, 1e-1):
        rmsnorm_module.rmsnorm(x, weight, eps)
    assert len(selector.cache) == 2

    for eps in (1e-6, 1e-1):
        rmsnorm_module.rmsnorm_residual(x, residual, weight, eps)
    assert len(selector.cache) == 4


def test_register_all_covers_every_op() -> None:
    registry = register_all(KernelRegistry())
    assert registry.list_ops() == ["rmsnorm", "rmsnorm_residual", "rope", "swiglu"]
    for op in registry.list_ops():
        default = registry.default(op)
        assert default is not None and default.backend == "pytorch"


def test_kernel_cache_roundtrip(tmp_path) -> None:
    cache = KernelCache(path=tmp_path / "cache.json")
    cache.set("GPU_A", "rmsnorm", "fp16_8x2048", "triton_v1")
    assert cache.get("GPU_A", "rmsnorm", "fp16_8x2048") == "triton_v1"


def test_device_info_cpu() -> None:
    info = get_device_info(torch.device("cpu"))
    assert info.device_type == "cpu"
    assert info.compute_backend == "cpu"


def test_select_entry_survives_unwritable_cache(tmp_path, monkeypatch) -> None:
    def deny_write(path, text):
        raise PermissionError("read-only")

    monkeypatch.setattr("ako.dispatcher.cache.write_text_atomic", deny_write)
    registry = _registry_with(
        _baseline(),
        KernelEntry("rmsnorm", "fast", rmsnorm_ref, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)
    result = selector.select_entry("rmsnorm", torch.randn(2, 8, 32), torch.ones(32))
    assert result.entry.kernel_name in ("rmsnorm_ref", "fast")


def test_selector_refuses_registry_without_pytorch_reference(tmp_path) -> None:
    def wrong(x, weight, eps=1e-6):
        return torch.zeros_like(x)

    registry = _registry_with(
        KernelEntry("rmsnorm", "good", rmsnorm_ref, backend="triton", priority=9),
        KernelEntry("rmsnorm", "wrong", wrong, backend="triton", priority=1),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)

    with pytest.raises(ValueError, match="No 'pytorch' reference kernel") as excinfo:
        selector.select_entry("rmsnorm", torch.randn(2, 8, 32), torch.ones(32))

    assert "wrong" in str(excinfo.value)


def test_selector_names_reference_that_raises(tmp_path) -> None:
    def broken_reference(x, weight, eps=1e-6):
        raise RuntimeError("boom")

    registry = _registry_with(
        _baseline(fn=broken_reference),
        KernelEntry("rmsnorm", "fast", rmsnorm_ref, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)

    with pytest.raises(RuntimeError, match="Reference kernel 'rmsnorm_ref'") as excinfo:
        selector.select_entry("rmsnorm", torch.randn(2, 8, 32), torch.ones(32))

    assert "boom" in str(excinfo.value)


def test_selection_result_reports_reference_kernel(tmp_path) -> None:
    registry = _registry_with(
        _baseline(),
        KernelEntry("rmsnorm", "fast", rmsnorm_ref, backend="triton", priority=5),
    )
    selector = _selector(tmp_path, registry, allow_cpu_tuning=True)
    x, weight = torch.randn(2, 8, 32), torch.ones(32)

    fresh = selector.select_entry("rmsnorm", x, weight)
    cached = selector.select_entry("rmsnorm", x, weight)

    assert fresh.source == "benchmark"
    assert fresh.to_dict()["reference_kernel"] == "rmsnorm_ref"
    assert cached.source == "cache"
    assert cached.to_dict()["reference_kernel"] == "rmsnorm_ref"
