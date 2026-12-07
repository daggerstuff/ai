"""Dataset adapters for sourcing and converting external datasets to ChatML."""

import os
from pathlib import Path

from ai.pipelines.data_processing.dataset_adapters.github_repo_adapter import GitHubRepoAdapter

__all__ = ["GitHubRepoAdapter"]

# HF cache env must be set before adapter submodules import datasets/huggingface_hub.
# This __init__ runs before any ``dataset_adapters.*`` submodule is imported.
_HF_CACHE = str(Path(__file__).resolve().parents[3] / "data" / "raw" / ".hf_cache")
os.environ.setdefault("HF_HOME", _HF_CACHE)
os.environ.setdefault("HF_HUB_CACHE", str(Path(_HF_CACHE) / "hub"))
