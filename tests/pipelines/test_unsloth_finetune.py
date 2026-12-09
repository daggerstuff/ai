"""
Tests for Unsloth fine-tuning integration pipeline.

Covers:
- Config loading and validation
- Error handling (ImportError, ValueError, runtime)
- Compliance and safety monitoring hooks
- Safety monitoring durability: the real class records start/complete to a
  JSONL sink, failures are recorded with their error, and a monitor missing
  the record hooks is reported loudly rather than silently
- Logging and extensibility
- No secrets, PEP8, <500 lines, modular

London School TDD: All tests must fail initially for correct reasons.
"""

import json
import logging
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

import ai.tools.utilities.pipelines.unsloth_finetune as unsloth_mod


class TestUnslothFinetunePipeline:
    # --- Config loading and validation ---

    def test_load_training_config_success(self):
        """Given a valid config file, load_training_config returns the config dict."""
        with tempfile.NamedTemporaryFile("w+", delete=False) as f:
            json.dump({"batch_size": 4, "epochs": 2, "learning_rate": 1e-4}, f)
            f.flush()
            path = f.name
        try:
            config = unsloth_mod.load_training_config(config_path=path)
            assert config["batch_size"] == 4
            assert config["epochs"] == 2
            assert config["learning_rate"] == 1e-4
        finally:
            os.remove(path)

    def test_load_training_config_missing_file(self):
        """Given a missing config file, load_training_config raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            unsloth_mod.load_training_config(config_path="nonexistent.json")

    def test_load_training_config_missing_required_fields(self):
        """Given a config missing required fields, load_training_config raises ValueError."""
        with tempfile.NamedTemporaryFile("w+", delete=False) as f:
            json.dump({"batch_size": 4}, f)
            f.flush()
            path = f.name
        try:
            with pytest.raises(ValueError, match="Missing required config fields"):
                unsloth_mod.load_training_config(config_path=path)
        finally:
            os.remove(path)

    def test_load_training_config_overrides(self):
        """Given overrides, load_training_config merges them with file config."""
        with tempfile.NamedTemporaryFile("w+", delete=False) as f:
            json.dump({"batch_size": 4, "epochs": 2, "learning_rate": 1e-4}, f)
            f.flush()
            path = f.name
        try:
            config = unsloth_mod.load_training_config(config_path=path, overrides={"epochs": 10})
            assert config["epochs"] == 10
        finally:
            os.remove(path)

    # --- Error handling in finetune_with_unsloth ---

    def test_finetune_with_unsloth_importerror(self):
        """If Unsloth is not installed, finetune_with_unsloth raises ImportError."""
        with patch.object(unsloth_mod, "unsloth", None), pytest.raises(ImportError):
            unsloth_mod.finetune_with_unsloth(
                tokenized_data=[],
                config={"batch_size": 1, "epochs": 1, "learning_rate": 1e-4},
            )

    def test_finetune_with_unsloth_valueerror(self):
        """If config is missing required fields, finetune_with_unsloth raises ValueError."""
        with (
            patch.object(unsloth_mod, "unsloth", MagicMock()),
            pytest.raises(ValueError, match="Config is missing required fields"),
        ):
            unsloth_mod.finetune_with_unsloth(tokenized_data=[], config={"batch_size": 1})

    def test_finetune_with_unsloth_runtime_error(self):
        """If model loading fails, finetune_with_unsloth logs and raises."""
        mock_unsloth = MagicMock()
        mock_unsloth.load_gguf_model.side_effect = RuntimeError("model load failed")
        with patch.object(unsloth_mod, "unsloth", mock_unsloth), pytest.raises(RuntimeError):
            unsloth_mod.finetune_with_unsloth(
                tokenized_data=[],
                config={"batch_size": 1, "epochs": 1, "learning_rate": 1e-4},
            )

    # --- Compliance and safety monitoring integration ---

    def test_finetune_with_unsloth_compliance_and_safety_hooks(self):
        """finetune_with_unsloth calls compliance and safety hooks if provided."""
        mock_unsloth = MagicMock()
        mock_unsloth.load_gguf_model.return_value = MagicMock()
        mock_compliance = MagicMock()
        mock_safety = MagicMock()
        config = {"batch_size": 1, "epochs": 1, "learning_rate": 1e-4}
        with patch.object(unsloth_mod, "unsloth", mock_unsloth):
            unsloth_mod.finetune_with_unsloth(
                tokenized_data=[1, 2, 3],
                config=config,
                compliance_system=mock_compliance,
                safety_monitor=mock_safety,
            )
        assert mock_compliance.run_pre_training_checks.called
        assert mock_compliance.run_post_training_checks.called
        assert mock_safety.record_training_start.called
        assert mock_safety.record_training_complete.called
        # The hooks are invoked through the provided monitor; a MagicMock auto-creates
        # these attributes, so this test proves the calls happen but cannot detect a
        # monitor that is a no-op. The real-class regressions below cover that.

    # --- Logging and extensibility ---

    def test_finetune_with_unsloth_custom_logger(self, caplog):
        """finetune_with_unsloth uses the provided logger for info and error messages."""
        mock_unsloth = MagicMock()
        mock_unsloth.load_gguf_model.return_value = MagicMock()
        config = {"batch_size": 1, "epochs": 1, "learning_rate": 1e-4}
        logger = logging.getLogger("test_logger")
        with patch.object(unsloth_mod, "unsloth", mock_unsloth), caplog.at_level(logging.INFO):
            unsloth_mod.finetune_with_unsloth(tokenized_data=[], config=config, logger=logger)
        assert any("Loaded training config" in m for m in caplog.messages)
        assert any("Fine-tuning completed successfully" in m for m in caplog.messages)

    def test_finetune_with_unsloth_kwargs_extensibility(self):
        """finetune_with_unsloth accepts and passes through extra kwargs."""
        mock_unsloth = MagicMock()
        mock_unsloth.load_gguf_model.return_value = MagicMock()
        config = {"batch_size": 1, "epochs": 1, "learning_rate": 1e-4}
        with patch.object(unsloth_mod, "unsloth", mock_unsloth):
            # Should not raise
            unsloth_mod.finetune_with_unsloth(tokenized_data=[], config=config, extra_param="foo")

    # --- Safety monitor is real, not the degraded stub ---

    def test_safety_monitor_resolves_to_the_real_class(self):
        """An unprovided safety_monitor resolves to the real class, not the degraded stub."""
        monitor = unsloth_mod.SafetyMonitor()
        assert "monitoring." in type(monitor).__module__
        assert unsloth_mod._safety_monitor_import_error is None

    def test_successful_run_records_durable_start_and_complete(self, tmp_path):
        """A successful run appends both a start and a completion record to the JSONL sink."""
        from ai.monitoring.safety_monitor_integration import SafetyMonitor

        monitor = SafetyMonitor()
        monitor.monitoring_path = tmp_path
        mock_unsloth = MagicMock()
        mock_unsloth.load_gguf_model.return_value = MagicMock()
        config = {"batch_size": 1, "epochs": 1, "learning_rate": 1e-4}
        with patch.object(unsloth_mod, "unsloth", mock_unsloth):
            unsloth_mod.finetune_with_unsloth(tokenized_data=[1], config=config, safety_monitor=monitor)

        records = [json.loads(line) for line in (tmp_path / "training_runs.jsonl").read_text().splitlines()]
        events = [record["event"] for record in records]
        assert events == ["training_start", "training_complete"]
        assert records[0]["config"]["batch_size"] == 1
        assert records[1]["success"] is True
        assert records[1]["payload"]["status"] == "completed"

    def test_failed_run_records_error_and_propagates(self, tmp_path):
        """A failed run records the error and still raises the original exception."""
        from ai.monitoring.safety_monitor_integration import SafetyMonitor

        monitor = SafetyMonitor()
        monitor.monitoring_path = tmp_path
        mock_unsloth = MagicMock()
        mock_unsloth.load_gguf_model.side_effect = RuntimeError("model load failed")
        config = {"batch_size": 1, "epochs": 1, "learning_rate": 1e-4}
        with patch.object(unsloth_mod, "unsloth", mock_unsloth), pytest.raises(RuntimeError, match="model load failed"):
            unsloth_mod.finetune_with_unsloth(tokenized_data=[1], config=config, safety_monitor=monitor)

        records = [json.loads(line) for line in (tmp_path / "training_runs.jsonl").read_text().splitlines()]
        assert records[0]["event"] == "training_start"
        assert records[1]["event"] == "training_complete"
        assert records[1]["success"] is False
        assert "model load failed" in records[1]["payload"]["error"]

    def test_monitor_without_record_methods_is_not_silent(self, caplog):
        """A monitor lacking the record hooks logs loudly instead of vanishing silently."""

        class _LegacyMonitor:
            """A monitor from an older twin that carries neither record method."""

        mock_unsloth = MagicMock()
        mock_unsloth.load_gguf_model.return_value = MagicMock()
        config = {"batch_size": 1, "epochs": 1, "learning_rate": 1e-4}
        with patch.object(unsloth_mod, "unsloth", mock_unsloth), caplog.at_level(logging.WARNING):
            unsloth_mod.finetune_with_unsloth(
                tokenized_data=[1], config=config, safety_monitor=_LegacyMonitor()
            )
        assert any("record_training_start" in message for message in caplog.messages)
        assert any("record_training_complete" in message for message in caplog.messages)


# TDD anchor: Add more tests for training loop, metrics, and compliance edge cases as implementation grows.
