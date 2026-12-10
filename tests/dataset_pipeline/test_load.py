"""
Test suite for ai/dataset_pipeline/load.py

Covers:
- Successful dataset loading (file/dir, all supported formats)
- Error handling (missing/empty/invalid files, unsupported types)
- Config override logic
- Logging and edge cases (partial loads, warnings)
- No secrets or env vars hardcoded

TDD anchors: Red phase (tests must fail until implemented)
"""

import shutil
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

import pandas as pd
import pytest

from ai.tools.utilities.pipelines import ingestion
from ai.tools.utilities.pipelines.ingestion import load


@pytest.fixture
def temp_data_dir():
    """Create a temporary directory for test datasets."""
    d = tempfile.mkdtemp()
    yield Path(d)
    shutil.rmtree(d)


def make_csv(path: Path, data: list[dict[str, Any]]):
    df = pd.DataFrame(data)
    df.to_csv(path, index=False)


def make_json(path: Path, data: list[dict[str, Any]]):
    df = pd.DataFrame(data)
    df.to_json(path, orient="records")


def make_jsonl(path: Path, data: list[dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(pd.Series(rec).to_json(force_ascii=False) + "\n" for rec in data)


def make_parquet(path: Path, data: list[dict[str, Any]]):
    df = pd.DataFrame(data)
    df.to_parquet(path)


def test_load_single_csv_file(temp_data_dir):
    file = temp_data_dir / "test.csv"
    data = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
    make_csv(file, data)
    config = {"test": str(file)}
    result = load.load_datasets(config)
    assert "test" in result
    assert isinstance(result["test"], pd.DataFrame)
    assert result["test"].shape == (2, 2)
    assert set(result["test"].columns) == {"a", "b"}


def test_load_multiple_formats_in_dir(temp_data_dir):
    # Create files of all supported types
    make_csv(temp_data_dir / "a.csv", [{"x": 1}])
    make_json(temp_data_dir / "b.json", [{"y": 2}])
    make_jsonl(temp_data_dir / "c.jsonl", [{"z": 3}])
    make_parquet(temp_data_dir / "d.parquet", [{"w": 4}])
    config = {"mixed": str(temp_data_dir)}
    result = load.load_datasets(config)
    assert "mixed" in result
    dfs = result["mixed"]
    assert isinstance(dfs, list)
    assert len(dfs) == 4
    # Each should be a DataFrame
    for df in dfs:
        assert isinstance(df, pd.DataFrame)


def test_missing_dataset_path_raises(temp_data_dir):
    config = {"missing": str(temp_data_dir / "nope")}
    with pytest.raises(load.DatasetLoaderError):
        load.load_datasets(config)


def test_empty_directory_raises(temp_data_dir):
    config = {"empty": str(temp_data_dir)}
    with pytest.raises(load.DatasetLoaderError):
        load.load_datasets(config)


def test_empty_file_raises(temp_data_dir):
    file = temp_data_dir / "empty.csv"
    file.touch()
    config = {"emptyfile": str(file)}
    with pytest.raises(load.DatasetLoaderError):
        load.load_datasets(config)


def test_unsupported_file_type_raises(temp_data_dir):
    file = temp_data_dir / "foo.txt"
    file.write_text("not a dataset")
    config = {"bad": str(file)}
    with pytest.raises(load.DatasetLoaderError):
        load.load_datasets(config)


def test_partial_load_warns_and_skips(temp_data_dir):
    # One good, one bad file
    make_csv(temp_data_dir / "good.csv", [{"a": 1}])
    bad = temp_data_dir / "bad.json"
    bad.write_text("bad")
    config = {"mixed": str(temp_data_dir)}
    # The module-level `load` shim is a compatibility object; nothing in the
    # implementation reads an attribute off it. The real logger seam is the
    # `logger_override` parameter (see test_logger_override_and_custom_config),
    # so inject the warning collector through the seam that is actually used.
    warn_logger = mock.Mock()
    result = load.load_datasets(config, logger_override=warn_logger)
    assert "mixed" in result
    assert any("Skipping file" in str(call) for call in warn_logger.warning.call_args_list)


def test_logger_override_and_custom_config(temp_data_dir):
    make_csv(temp_data_dir / "foo.csv", [{"a": 1}])
    custom_logger = mock.Mock()
    config = {"foo": str(temp_data_dir / "foo.csv")}
    load.load_datasets(config, logger_override=custom_logger)
    # Should use the custom logger for info
    assert custom_logger.info.called


def test_default_config_loads(monkeypatch):
    # `load._default_dataset_config` is a copied reference, not the object the
    # implementation reads; patching it cannot affect the call. Patch the
    # module global the implementation actually resolves at call time instead.
    with tempfile.TemporaryDirectory() as d:
        file = Path(d) / "d.csv"
        make_csv(file, [{"a": 1}])
        monkeypatch.setattr(ingestion, "_default_dataset_config", lambda: {"d": str(file)})
        result = load.load_datasets()
        assert "d" in result


# TDD anchor: Add more edge case tests for symlinks, permission errors, and logging if needed.
