"""Persistent cache for kernel selection results.

Layout (schema v2)::

    {
      "version": 2,
      "entries": {
        "<gpu_key>": {
          "<op_name>": {
            "<shape_key>": {
              "kernel": "rmsnorm_triton",
              "latency_p50_ms": 0.27,
              "baseline_ms": 0.42,
              "speedup": 1.56,
              "max_error": 0.00031,
              "created_at": "2025-01-01T00:00:00+00:00"
            }
          }
        }
      }
    }

Schema v1 (``gpu_key -> op -> shape_key -> kernel_name`` as a bare string) is
still readable and is upgraded in memory on load.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ako.export.json_report import write_text_atomic

CACHE_SCHEMA_VERSION = 2
DEFAULT_CACHE_PATH = Path.home() / ".ako" / "kernel_cache.json"

logger = logging.getLogger(__name__)


def default_cache_path() -> Path:
    """Cache location, overridable with the ``AKO_CACHE_PATH`` env var."""
    override = os.environ.get("AKO_CACHE_PATH")
    return Path(override).expanduser() if override else DEFAULT_CACHE_PATH


@dataclass(frozen=True)
class CacheStats:
    """Runtime counters for cache reuse (paper metric: cache hit rate)."""

    hits: int = 0
    misses: int = 0

    @property
    def total(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "lookups": self.total,
            "hit_rate": round(self.hit_rate, 4),
        }


class KernelCache:
    """JSON-backed cache of ``(gpu, op, shape+dtype) -> kernel`` decisions."""

    def __init__(self, path: Path | None = None, *, autosave: bool = True) -> None:
        self.path = Path(path) if path is not None else default_cache_path()
        self.autosave = autosave
        self._entries: dict[str, Any] = {}
        self._hits = 0
        self._misses = 0
        self.load()

    # -- persistence ---------------------------------------------------
    def load(self) -> None:
        if not self.path.exists():
            self._entries = {}
            return
        try:
            self._entries = self._migrate(json.loads(self.path.read_text()))
        except (ValueError, OSError) as exc:
            logger.warning("Unreadable kernel cache %s (%s); starting empty", self.path, exc)
            if not isinstance(exc, OSError):
                with contextlib.suppress(OSError):
                    os.replace(self.path, self.path.with_name(self.path.name + ".corrupt"))
            self._entries = {}

    @staticmethod
    def _migrate(raw: Any) -> dict[str, Any]:
        if not isinstance(raw, dict):
            raise ValueError(f"cache root is {type(raw).__name__}, expected object")
        if "version" not in raw:
            entries = {k: v for k, v in raw.items() if isinstance(v, dict)}
        elif raw["version"] != CACHE_SCHEMA_VERSION:
            raise ValueError(f"unsupported cache version {raw['version']!r}")
        else:
            entries = raw.get("entries", {})
        KernelCache._check_entries(entries)
        return entries

    @staticmethod
    def _check_entries(entries: Any) -> None:
        if not isinstance(entries, dict):
            raise ValueError(f"cache entries is {type(entries).__name__}, expected object")
        for gpu_key, ops in entries.items():
            if not isinstance(ops, dict):
                raise ValueError(
                    f"cache level {gpu_key!r} is {type(ops).__name__}, expected object"
                )
            for op_name, shapes in ops.items():
                if not isinstance(shapes, dict):
                    raise ValueError(
                        f"cache level {gpu_key!r}/{op_name!r} is {type(shapes).__name__}, expected object"
                    )
                for shape_key, entry in shapes.items():
                    if not isinstance(entry, (str, dict)):
                        raise ValueError(
                            f"cache entry {gpu_key!r}/{op_name!r}/{shape_key!r} is "
                            f"{type(entry).__name__}, expected str or object"
                        )

    def save(self) -> None:
        payload = {"version": CACHE_SCHEMA_VERSION, "entries": self._entries}
        write_text_atomic(self.path, json.dumps(payload, indent=2))

    # -- lookups -------------------------------------------------------
    def get_record(self, gpu_key: str, op_name: str, shape_key: str) -> dict[str, Any] | None:
        """Return the full record for a key, or ``None`` on a miss."""
        entry = self._entries.get(gpu_key, {}).get(op_name, {}).get(shape_key)
        if entry is None:
            self._misses += 1
            return None
        self._hits += 1
        return {"kernel": entry} if isinstance(entry, str) else dict(entry)

    def get(self, gpu_key: str, op_name: str, shape_key: str) -> str | None:
        """Return the cached kernel name for a key, or ``None`` on a miss."""
        record = self.get_record(gpu_key, op_name, shape_key)
        return record.get("kernel") if record else None

    def set(
        self,
        gpu_key: str,
        op_name: str,
        shape_key: str,
        kernel_name: str,
        **metrics: Any,
    ) -> None:
        """Store a selection decision plus the metrics that justified it."""
        record: dict[str, Any] = {
            "kernel": kernel_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        record.update({k: v for k, v in metrics.items() if v is not None})
        self._entries.setdefault(gpu_key, {}).setdefault(op_name, {})[shape_key] = record
        if self.autosave:
            try:
                self.save()
            except OSError as exc:
                logger.warning(
                    "Cannot persist kernel cache %s (%s); keeping in-memory entry", self.path, exc
                )

    def clear(self) -> None:
        """Drop every entry (and the file on disk when autosave is on)."""
        self._entries = {}
        self._hits = 0
        self._misses = 0
        if self.autosave:
            self.save()

    # -- introspection -------------------------------------------------
    def stats(self) -> CacheStats:
        return CacheStats(hits=self._hits, misses=self._misses)

    def to_dict(self) -> dict[str, Any]:
        return {"version": CACHE_SCHEMA_VERSION, "entries": dict(self._entries)}

    def __len__(self) -> int:
        return sum(len(shapes) for ops in self._entries.values() for shapes in ops.values())
