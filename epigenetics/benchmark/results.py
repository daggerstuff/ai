"""Machine-readable benchmark result records (PIX-5239).

Every leaderboard entry is a self-describing JSON document. Records missing
a manifest hash, seed, task, split, model, or metric values are rejected at
load time rather than displayed — an unmanifested result cannot be reproduced
and therefore cannot be compared.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

MANIFEST_HASH_RE = re.compile(r"^[0-9a-f]{16,64}$")

REQUIRED_FIELDS = ("task", "split_id", "seed", "model", "metric_values", "manifest_hash")


class ResultError(ValueError):
    """Raised when a result record is missing required provenance."""


@dataclass
class BenchmarkResult:
    """One scored (model, task, split) cell of the leaderboard.

    ``metric_values`` maps metric name -> float (e.g. ``{"mae": 0.031,
    "pearson_r": 0.94}``). ``manifest_hash`` is the sha256 (or truncated
    prefix) of the dataset/split manifest the run was scored against;
    ``split_id`` should match the ``SplitManifest.split_id`` when the run
    used ``benchmark.splits``.
    """

    task: str
    split_id: str
    seed: int
    model: str
    metric_values: dict[str, float]
    manifest_hash: str
    split_type: str = ""
    dataset_ref: str = ""
    git_sha: str = ""
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        missing = [f for f in REQUIRED_FIELDS if getattr(self, f) in (None, "", {})]
        if missing:
            raise ResultError(f"missing required field(s): {', '.join(missing)}")
        for name in ("task", "split_id", "model", "manifest_hash"):
            if not isinstance(getattr(self, name), str):
                got = type(getattr(self, name)).__name__
                raise ResultError(f"{name} must be a string (got {got})")
        if not MANIFEST_HASH_RE.match(self.manifest_hash):
            raise ResultError(f"manifest_hash must be a lowercase hex sha256 (got {self.manifest_hash!r})")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ResultError(f"seed must be an int (got {self.seed!r})")
        if not isinstance(self.metric_values, dict):
            got = type(self.metric_values).__name__
            raise ResultError(f"metric_values must be a dict (got {got})")
        if not self.metric_values:
            raise ResultError("metric_values must be a non-empty dict")
        bad = {k: v for k, v in self.metric_values.items() if not isinstance(v, (int, float))}
        if bad:
            raise ResultError(f"metric_values must be numeric; bad entries: {sorted(bad)}")

    def to_dict(self) -> dict:
        d = asdict(self)
        if not d["extra"]:
            d.pop("extra")
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, data: dict) -> BenchmarkResult:
        if not isinstance(data, dict):
            raise ResultError("result record must be a JSON object")
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in data.items() if k in known}
        kwargs.setdefault("extra", {k: v for k, v in data.items() if k not in known})
        try:
            result = cls(**kwargs)
        except TypeError as exc:
            raise ResultError(f"malformed result record: {exc}") from exc
        result.validate()
        return result

    @classmethod
    def load(cls, path: str | Path) -> BenchmarkResult:
        path = Path(path)
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ResultError(f"{path}: invalid JSON: {exc}") from exc
        try:
            return cls.from_dict(data)
        except ResultError as exc:
            raise ResultError(f"{path}: {exc}") from exc


def save_result(result: BenchmarkResult, path: str | Path) -> Path:
    """Validate and write a result record; refuses incomplete records."""
    result.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.to_json())
    return path


def load_results(results_dir: str | Path) -> tuple[list[BenchmarkResult], list[str]]:
    """Load every ``*.json`` result under ``results_dir``.

    Returns ``(valid, errors)`` — invalid files are rejected, never
    displayed, and their reasons are returned for reporting.
    """
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        raise ResultError(f"results directory not found: {results_dir}")
    valid: list[BenchmarkResult] = []
    errors: list[str] = []
    for path in sorted(results_dir.rglob("*.json")):
        try:
            valid.append(BenchmarkResult.load(path))
        except ResultError as exc:
            errors.append(str(exc))
    return valid, errors


def manifest_hash(payload: dict | str) -> str:
    """Deterministic manifest hash for dataset/split provenance."""
    text = payload if isinstance(payload, str) else json.dumps(payload, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()
