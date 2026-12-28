"""
Dataset registry helpers (S3-first).

Pixelated uses a single canonical dataset location: S3.
`ai/configs/dataset_registry.json` is the authoritative mapping of dataset families to S3 URIs.

Local paths and GDrive mounts are treated as fallbacks for development and legacy workflows only.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetRef:
    """A single dataset reference from the registry."""

    key: str
    s3_path: str
    stage: str | None
    quality_profile: str | None
    type: str | None
    focus: str | None
    fallback_paths: dict[str, str]
    legacy_paths: list[str]


def get_ai_root() -> Path:
    # tools/utilities/common -> tools/utilities -> tools -> ai
    return Path(__file__).resolve().parents[3]


def get_repo_root() -> Path:
    ai_root = get_ai_root()
    marker = ai_root / ".git"
    if marker.is_dir():
        return ai_root
    if marker.is_file():
        # A linked checkout: a submodule's gitdir lives under the parent's
        # `modules/`, a worktree's under `worktrees/` and is a checkout root of
        # its own. Reading the file is what tells the two apart; the name of the
        # directory and the presence of `.git` alone do not.
        target = marker.read_text(encoding="utf-8", errors="ignore").replace("\\", "/")
        if "/modules/" in target:
            return ai_root.parent
        return ai_root
    if ai_root.name == "ai" and (ai_root.parent / ".git").exists():
        return ai_root.parent
    return ai_root


def to_portable_path(path: str | Path) -> str:
    """Store paths relative to the ai checkout when they live inside it.

    Relative to the ai checkout, not to a parent that happens to contain it: the
    same value then resolves in a standalone `ai` checkout and in the Pixelated
    checkout, where `resolve_portable_path` reads it against the ai root.
    """
    candidate = Path(path)
    if not candidate.is_absolute():
        return candidate.as_posix()
    resolved = candidate.resolve()
    try:
        return resolved.relative_to(get_ai_root()).as_posix()
    except ValueError:
        return str(path)


def resolve_portable_path(path: str | Path) -> Path:
    """Resolve checkout-relative paths against the repository and AI roots.

    Candidates whose first segment is ``ai`` resolve against the repository root
    first; all other relative candidates are AI-root-relative and resolve
    against the AI root first. Relative paths are normalized before resolution
    and must stay inside the root they are resolved against; paths that escape
    the checkout via ``..`` raise ``ValueError``.
    """
    raw = str(path)
    candidate = Path(raw).expanduser()
    if candidate.is_absolute() or "://" in raw or not raw.strip():
        return candidate
    repo_root = get_repo_root()
    ai_root = get_ai_root()
    primary_root = repo_root if candidate.parts and candidate.parts[0] == "ai" else ai_root
    roots: list[Path] = []
    for root in (primary_root, repo_root, ai_root):
        if root not in roots:
            roots.append(root)
    cwd = Path.cwd().resolve()
    if any(cwd.is_relative_to(root) for root in roots) and cwd not in roots:
        roots.append(cwd)
    for root in roots:
        resolved = (root / candidate).resolve()
        if not resolved.is_relative_to(root):
            continue
        if resolved.exists():
            return resolved
    fallback = (primary_root / candidate).resolve()
    if not fallback.is_relative_to(primary_root):
        raise ValueError(f"Relative path escapes the checkout: {raw!r}")
    return fallback


def _resolve_registry_value(value: str) -> str:
    if "://" in value:
        return value
    if not value.strip():
        # An empty fallback is an absent one; `Path("")` would read as the
        # current directory and silently select the checkout root.
        return ""
    return str(resolve_portable_path(value))


def get_default_registry_path() -> Path:
    # The registry lives at ai/configs/dataset_registry.json — the same default
    # every dataset tool (validation, quality scorer, sync verification,
    # deduplication, usage tracker) uses.
    return get_ai_root() / "configs" / "dataset_registry.json"


def load_registry(path: Path | None = None) -> dict[str, Any]:
    registry_path = path or get_default_registry_path()
    with open(registry_path, encoding="utf-8") as f:
        return json.load(f)


def _iter_registry_dataset_sections(
    registry: dict[str, Any],
) -> Iterable[tuple[str, dict[str, Any]]]:
    datasets = registry.get("datasets", {})
    if isinstance(datasets, dict):
        for section_name, section in datasets.items():
            if isinstance(section, dict):
                yield section_name, section


def _iter_registry_groups(registry: dict[str, Any]) -> Iterable[tuple[str, dict[str, Any]]]:
    """
    Yield all top-level groups that contain dataset-like entries.

    The registry has a primary `datasets` mapping plus other groups like
    `edge_case_sources` and `voice_persona` that also contain entries with `path`.
    """

    yield from _iter_registry_dataset_sections(registry)

    for group_name in ["edge_case_sources", "voice_persona"]:
        group = registry.get(group_name)
        if isinstance(group, dict):
            yield group_name, group


def iter_dataset_refs(registry: dict[str, Any]) -> Iterable[DatasetRef]:
    """
    Iterate all concrete datasets in the registry (not stage/group containers).

    The registry structure is:
    datasets -> <section> -> <datasetName> -> { path, stage, quality_profile, ... }
    """

    for section_name, section in _iter_registry_groups(registry):
        for dataset_name, dataset in section.items():
            if not isinstance(dataset, dict):
                continue

            s3_path = dataset.get("path")
            if not isinstance(s3_path, str) or not s3_path.startswith("s3://"):
                # Skip non-S3 entries; registry is S3-first.
                continue

            fallback_paths = dataset.get("fallback_paths")
            if not isinstance(fallback_paths, dict):
                fallback_paths = {}

            legacy_paths = dataset.get("legacy_paths")
            if not isinstance(legacy_paths, list):
                legacy_paths = []

            yield DatasetRef(
                key=f"{section_name}.{dataset_name}",
                s3_path=s3_path,
                stage=dataset.get("stage") if isinstance(dataset.get("stage"), str) else None,
                quality_profile=dataset.get("quality_profile")
                if isinstance(dataset.get("quality_profile"), str)
                else None,
                type=dataset.get("type") if isinstance(dataset.get("type"), str) else None,
                focus=dataset.get("focus") if isinstance(dataset.get("focus"), str) else None,
                fallback_paths={
                    str(k): _resolve_registry_value(v) for k, v in fallback_paths.items() if isinstance(v, str)
                },
                legacy_paths=[_resolve_registry_value(p) for p in legacy_paths if isinstance(p, str)],
            )


def resolve_fallback_path(dataset: DatasetRef, *, prefer: list[str] | None = None) -> str | None:
    """
    Return the first available fallback path by preference order.

    This does not check filesystem existence. Callers decide how/when to validate.
    """

    prefer_keys = prefer or ["local", "gdrive"]
    for key in prefer_keys:
        if val := dataset.fallback_paths.get(key):
            return _resolve_registry_value(val)
    # Any fallback, deterministic order
    for key in sorted(dataset.fallback_paths.keys()):
        resolved = _resolve_registry_value(dataset.fallback_paths[key])
        if resolved:
            return resolved
    return None
