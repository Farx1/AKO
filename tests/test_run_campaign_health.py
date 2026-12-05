import json
from types import SimpleNamespace

import pytest
import torch

from scripts import run_campaign


def _args(device):
    return SimpleNamespace(device=device, quick=True, repeats=1, health_tolerance=0.10)


def _patch(monkeypatch, latencies):
    values = iter(latencies)
    monkeypatch.setattr(
        run_campaign, "bench_op", lambda *a, **k: SimpleNamespace(latency_p50_ms=next(values))
    )
    real_randn, real_ones = torch.randn, torch.ones
    monkeypatch.setattr(torch, "randn", lambda *s, **k: real_randn(*s, **{**k, "device": "cpu"}))
    monkeypatch.setattr(torch, "ones", lambda *s, **k: real_ones(*s, **{**k, "device": "cpu"}))


def test_cuda_drift_raises_without_health_file(tmp_path, monkeypatch):
    _patch(monkeypatch, [1.0, 2.0])
    with pytest.raises(RuntimeError, match="bench drift"):
        run_campaign.step_health(_args("cuda"), tmp_path)
    assert not (tmp_path / "health.json").exists()


def test_cuda_within_tolerance_writes_health_file(tmp_path, monkeypatch):
    _patch(monkeypatch, [1.0, 1.05])
    run_campaign.step_health(_args("cuda"), tmp_path)
    payload = json.loads((tmp_path / "health.json").read_text())
    assert payload["healthy"] is True


def test_cpu_drift_warns_and_writes_health_file(tmp_path, monkeypatch):
    _patch(monkeypatch, [1.0, 2.0])
    run_campaign.step_health(_args("cpu"), tmp_path)
    payload = json.loads((tmp_path / "health.json").read_text())
    assert payload["healthy"] is False
    assert payload["enforced"] is False
