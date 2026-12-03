from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ako.benchmark.report import BenchmarkReport, save_report
from ako.dispatcher.hardware import get_device_info
from ako.export.json_report import load_json_report, save_json_report, write_text_atomic


def _boom(*_args: object, **_kwargs: object) -> str:
    raise RuntimeError("interrupted")


def _report() -> BenchmarkReport:
    return BenchmarkReport(operation="rmsnorm", device=get_device_info())


def test_save_json_report_keeps_target_when_dumps_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "report.json"
    target.write_text('{"ok": 1}')
    monkeypatch.setattr(json, "dumps", _boom)
    with pytest.raises(RuntimeError):
        save_json_report({"a": 1}, target)
    assert target.read_text() == '{"ok": 1}'
    assert list(tmp_path.glob("*.tmp")) == []


def test_save_report_keeps_target_when_dumps_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "report.json"
    target.write_text('{"ok": 1}')
    monkeypatch.setattr(json, "dumps", _boom)
    with pytest.raises(RuntimeError):
        save_report(_report(), target)
    assert target.read_text() == '{"ok": 1}'
    assert list(tmp_path.glob("*.tmp")) == []


def test_write_text_atomic_cleans_tmp_when_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "out.json"
    target.write_text("old")
    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(RuntimeError):
        write_text_atomic(target, "new")
    assert target.read_text() == "old"
    assert list(tmp_path.glob("*.tmp")) == []


def test_save_json_report_roundtrip(tmp_path: Path) -> None:
    target = tmp_path / "sub" / "report.json"
    save_json_report({"a": 1}, target)
    assert json.loads(target.read_text()) == {"a": 1}
    assert list(target.parent.glob("*.tmp")) == []


def test_load_json_report_rejects_list_root(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    target.write_text("[]")
    with pytest.raises(ValueError, match="root"):
        load_json_report(target)


def test_load_json_report_roundtrip(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    save_json_report({"a": 1}, target)
    assert load_json_report(target) == {"a": 1}
