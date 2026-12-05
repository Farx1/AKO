"""Tests for the persistent kernel cache."""

from __future__ import annotations

import json

import pytest

from ako.dispatcher.cache import CACHE_SCHEMA_VERSION, KernelCache


def test_records_carry_metrics(tmp_path) -> None:
    cache = KernelCache(path=tmp_path / "cache.json")
    cache.set("L40S_0", "rmsnorm", "fp16_8x2048", "rmsnorm_triton", speedup=1.56, max_error=3e-4)

    record = cache.get_record("L40S_0", "rmsnorm", "fp16_8x2048")
    assert record is not None
    assert record["kernel"] == "rmsnorm_triton"
    assert record["speedup"] == 1.56
    assert "created_at" in record


def test_persists_and_reloads(tmp_path) -> None:
    path = tmp_path / "cache.json"
    KernelCache(path=path).set("GPU_A", "rope", "shape", "rope_triton")

    payload = json.loads(path.read_text())
    assert payload["version"] == CACHE_SCHEMA_VERSION

    assert KernelCache(path=path).get("GPU_A", "rope", "shape") == "rope_triton"


def test_reads_v1_schema(tmp_path) -> None:
    """Caches written before schema v2 stored a bare kernel name."""
    path = tmp_path / "cache.json"
    path.write_text(json.dumps({"GPU_A": {"rmsnorm": {"fp16_8x2048": "rmsnorm_triton"}}}))

    cache = KernelCache(path=path)
    assert cache.get("GPU_A", "rmsnorm", "fp16_8x2048") == "rmsnorm_triton"
    assert cache.get_record("GPU_A", "rmsnorm", "fp16_8x2048") == {"kernel": "rmsnorm_triton"}


def test_corrupt_file_does_not_break_dispatch(tmp_path) -> None:
    path = tmp_path / "cache.json"
    path.write_text("{not json")
    cache = KernelCache(path=path)
    assert cache.get("GPU_A", "rmsnorm", "shape") is None
    assert len(cache) == 0


def test_corrupt_file_is_kept_aside_and_logged(tmp_path, caplog) -> None:
    path = tmp_path / "cache.json"
    path.write_text("{not json")
    cache = KernelCache(path=path)
    assert "Unreadable kernel cache" in caplog.text
    assert (tmp_path / "cache.json.corrupt").read_text() == "{not json"
    cache.set("GPU_A", "rmsnorm", "shape", "rmsnorm_triton")
    assert KernelCache(path=path).get("GPU_A", "rmsnorm", "shape") == "rmsnorm_triton"
    assert [f.name for f in tmp_path.iterdir() if f.name.endswith(".tmp")] == []


@pytest.mark.parametrize(
    "content",
    [
        "[]",
        "null",
        json.dumps({"version": 3, "entries": {"GPU_A": {}}}),
        json.dumps({"version": CACHE_SCHEMA_VERSION, "entries": []}),
        json.dumps({"version": CACHE_SCHEMA_VERSION, "entries": {"GPU": []}}),
        json.dumps({"version": CACHE_SCHEMA_VERSION, "entries": {"GPU": {"rmsnorm": "x"}}}),
        json.dumps({"GPU": {"rmsnorm": "x"}}),
    ],
    ids=[
        "list",
        "null",
        "version3",
        "entries_list",
        "gpu_level_list",
        "op_level_str",
        "legacy_op_not_dict",
    ],
)
def test_valid_json_with_wrong_shape_is_kept_aside(tmp_path, caplog, content) -> None:
    path = tmp_path / "cache.json"
    path.write_text(content)
    cache = KernelCache(path=path)
    assert len(cache) == 0
    assert cache.get("GPU", "rmsnorm", "shape") is None
    assert "Unreadable kernel cache" in caplog.text
    assert (tmp_path / "cache.json.corrupt").read_text() == content
    assert not path.exists()


def test_valid_current_schema_loads_intact(tmp_path) -> None:
    path = tmp_path / "cache.json"
    entries = {
        "GPU": {"rmsnorm": {"a": "rmsnorm_triton", "b": {"kernel": "rmsnorm_ref", "speedup": 1.5}}}
    }
    path.write_text(json.dumps({"version": CACHE_SCHEMA_VERSION, "entries": entries}))
    cache = KernelCache(path=path)
    assert cache.get("GPU", "rmsnorm", "a") == "rmsnorm_triton"
    assert cache.get_record("GPU", "rmsnorm", "b") == {"kernel": "rmsnorm_ref", "speedup": 1.5}
    assert not (tmp_path / "cache.json.corrupt").exists()


def test_stats_track_hit_rate(tmp_path) -> None:
    cache = KernelCache(path=tmp_path / "cache.json")
    cache.set("GPU_A", "rmsnorm", "shape", "rmsnorm_ref")

    cache.get("GPU_A", "rmsnorm", "shape")
    cache.get("GPU_A", "rmsnorm", "other-shape")
    stats = cache.stats()

    assert (stats.hits, stats.misses) == (1, 1)
    assert stats.hit_rate == 0.5
    assert stats.to_dict()["lookups"] == 2


def test_clear(tmp_path) -> None:
    cache = KernelCache(path=tmp_path / "cache.json")
    cache.set("GPU_A", "rmsnorm", "shape", "rmsnorm_ref")
    assert len(cache) == 1
    cache.clear()
    assert len(cache) == 0
    assert KernelCache(path=tmp_path / "cache.json").get("GPU_A", "rmsnorm", "shape") is None


def _deny_write(path, text):
    raise PermissionError("read-only")


def test_set_survives_autosave_failure(tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.setattr("ako.dispatcher.cache.write_text_atomic", _deny_write)
    cache = KernelCache(path=tmp_path / "cache.json", autosave=True)
    cache.set("GPU_A", "rmsnorm", "shape", "rmsnorm_triton")
    assert cache.get("GPU_A", "rmsnorm", "shape") == "rmsnorm_triton"
    assert "Cannot persist kernel cache" in caplog.text


def test_clear_survives_autosave_failure(tmp_path, monkeypatch, caplog) -> None:
    cache = KernelCache(path=tmp_path / "cache.json", autosave=True)
    cache.set("GPU_A", "rmsnorm", "shape", "rmsnorm_triton")
    cache.get("GPU_A", "rmsnorm", "shape")
    cache.get("GPU_A", "rmsnorm", "other")
    monkeypatch.setattr("ako.dispatcher.cache.write_text_atomic", _deny_write)
    cache.clear()
    assert len(cache) == 0
    assert cache.stats().hits == 0
    assert cache.stats().misses == 0
    assert "Cannot persist kernel cache" in caplog.text


def test_save_still_raises_on_write_failure(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("ako.dispatcher.cache.write_text_atomic", _deny_write)
    cache = KernelCache(path=tmp_path / "cache.json")
    with pytest.raises(PermissionError):
        cache.save()
