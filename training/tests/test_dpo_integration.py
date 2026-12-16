"""Integration test for DPO trainer end-to-end with mocked model loading."""

from __future__ import annotations

import contextlib
import json
import logging
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Defense-in-depth: patch kernels.Repository classes so they default version=1
# when neither revision nor version is provided.  This prevents the
# import-time crash (kernels 0.15.2 LayerRepository requires one of them).
# ---------------------------------------------------------------------------
for _mod_name in ("kernels.layer.layer", "kernels.layer.func"):
    try:
        _mod = __import__(_mod_name, fromlist=["Repository"])
        for _cls_name in dir(_mod):
            _cls = getattr(_mod, _cls_name)
            if not callable(_cls) or not hasattr(_cls, "__init__"):
                continue
            _orig = _cls.__init__

            def _make_init(orig):
                def _init(self, repo_id, *, revision=None, version=None, **kwargs):
                    if revision is None and version is None:
                        version = 1
                    return orig(self, repo_id, revision=revision, version=version, **kwargs)

                return _init

            _cls.__init__ = _make_init(_orig)
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Mock uninstalled / broken ML packages at the module level so
# patch("trl.*") and the lazy imports inside run_dpo() work without
# triggering the transformers → kernels import-time crash.
# ---------------------------------------------------------------------------

# trl — not installed in the test environment
_mock_trl = MagicMock()
_mock_trl.DPOTrainer = MagicMock()
_mock_trl.DPOConfig = MagicMock()
sys.modules["trl"] = _mock_trl


# peft — installed but triggers transformers → kernels crash on import
def _lora_config(**kwargs: object) -> SimpleNamespace:
    return SimpleNamespace(**kwargs)


_mock_peft = MagicMock()
_mock_peft.prepare_model_for_kbit_training = lambda model: model
_mock_peft.LoraConfig = _lora_config
sys.modules["peft"] = _mock_peft

DPO_BETA = 0.1
EXPECTED_TRAIN_LOSS = 0.5
SAVED_METRICS_TRAIN_LOSS = 0.42


def _build_dpo_mocks() -> tuple[MagicMock, MagicMock, MagicMock]:
    """Build the model, tokenizer, and training-result stand-ins."""
    model_instance = MagicMock()
    model_instance.device_map = "auto"

    tokenizer_instance = MagicMock()
    tokenizer_instance.pad_token = None
    tokenizer_instance.eos_token = "<|endoftext|>"

    train_result = MagicMock()
    train_result.training_loss = EXPECTED_TRAIN_LOSS
    train_result.metrics = {"train_runtime": 100.0, "train_samples_per_second": 2.5}
    return model_instance, tokenizer_instance, train_result


@contextlib.contextmanager
def _capture_trainer_logs() -> Iterator[list[str]]:
    """Capture dpo_trainer log records for the duration of the block."""
    log_capture: list[str] = []

    class LogCapture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            log_capture.append(self.format(record))

    log_handler = LogCapture()
    log_handler.setLevel(logging.INFO)
    logger = logging.getLogger("dpo_trainer")
    logger.addHandler(log_handler)
    logger.setLevel(logging.INFO)
    try:
        yield log_capture
    finally:
        logger.removeHandler(log_handler)


class TestDPOIntegration:
    def _create_test_dataset(self, path: Path, num_samples: int = 50) -> None:
        records = [
            {
                "prompt": f"Q{i}",
                "chosen": f"Good answer {i}",
                "rejected": f"Bad answer {i}",
            }
            for i in range(num_samples)
        ]
        with open(path, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")

    def test_dpo_end_to_end_mocked(self, tmp_path: Path):
        model_instance, tokenizer_instance, train_result = _build_dpo_mocks()

        with (
            patch("transformers.AutoModelForCausalLM") as mock_model_cls,
            patch("transformers.AutoTokenizer") as mock_tokenizer_cls,
            patch("trl.DPOConfig"),
            patch("trl.DPOTrainer") as mock_dpo_trainer_cls,
        ):
            mock_model_cls.from_pretrained.return_value = model_instance
            mock_tokenizer_cls.from_pretrained.return_value = tokenizer_instance

            trainer_instance = mock_dpo_trainer_cls.return_value
            trainer_instance.train.return_value = train_result

            def _mock_save_model(output_dir_path: str) -> None:
                path = Path(output_dir_path)
                path.mkdir(parents=True, exist_ok=True)
                (path / "adapter_config.json").write_text("{}", encoding="utf-8")
                (path / "adapter_model.safetensors").write_text("data", encoding="utf-8")

            trainer_instance.save_model.side_effect = _mock_save_model
            tokenizer_instance.save_pretrained.side_effect = _mock_save_model

            data_path = tmp_path / "test_preference_pairs.jsonl"
            self._create_test_dataset(data_path, 50)
            output_dir = tmp_path / "dpo_output"

            from training.dpo_trainer import build_parser, run_dpo

            parser = build_parser()
            args = parser.parse_args(
                [
                    "--data_path",
                    str(data_path),
                    "--base_model_checkpoint",
                    "mock-model",
                    "--output_dir",
                    str(output_dir),
                    "--beta",
                    "0.1",
                    "--max_seq_length",
                    "512",
                    "--batch_size",
                    "2",
                    "--learning_rate",
                    "5e-5",
                    "--epochs",
                    "1",
                    "--logging_steps",
                    "5",
                ]
            )

            with _capture_trainer_logs() as log_capture:
                run_dpo(args)

        # Verify final adapter saved
        final_model_dir = output_dir / "final_model"
        assert (final_model_dir / "adapter_config.json").exists()
        assert (final_model_dir / "adapter_model.safetensors").exists()

        # Verify metrics JSON written
        metrics_path = output_dir / "dpo_metrics.json"
        assert metrics_path.exists()
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert "generated_at" in metrics
        assert metrics["beta"] == DPO_BETA
        assert metrics["metrics"]["train_loss"] == EXPECTED_TRAIN_LOSS
        assert "checkpoint_verification" in metrics["metrics"]

        # Verify logs present
        log_text = "\n".join(log_capture)
        assert "Loaded 50 preference pairs" in log_text
        assert "LoRA config:" in log_text
        assert "Checkpoint verification:" in log_text
        assert "DPO training complete" in log_text

        # Verify mocks called
        mock_model_cls.from_pretrained.assert_called_once()
        mock_tokenizer_cls.from_pretrained.assert_called_once()
        trainer_instance.train.assert_called_once()
        trainer_instance.save_model.assert_called_once()

    def test_save_metrics_creates_valid_json(self, tmp_path: Path):
        from training.dpo_trainer import save_metrics

        metrics = {
            "train_loss": SAVED_METRICS_TRAIN_LOSS,
            "train_runtime": 150.5,
            "beta": DPO_BETA,
            "checkpoint_verification": {
                "adapter_config.json": True,
                "adapter_model.safetensors": True,
            },
        }

        save_metrics(tmp_path, metrics, beta=DPO_BETA)

        metrics_path = tmp_path / "dpo_metrics.json"
        assert metrics_path.exists()
        report = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert report["beta"] == DPO_BETA
        assert report["metrics"]["train_loss"] == SAVED_METRICS_TRAIN_LOSS
        assert "generated_at" in report

    def test_checkpoint_verification_callback(self, tmp_path: Path):
        from training.dpo_trainer import CheckpointVerificationCallback

        callback = CheckpointVerificationCallback()

        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        result = callback.verify(empty_dir)
        assert result == {"adapter_config.json": False, "adapter_model.safetensors": False}

        full_dir = tmp_path / "full"
        full_dir.mkdir()
        (full_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
        (full_dir / "adapter_model.safetensors").write_text("data", encoding="utf-8")

        result = callback.verify(full_dir)
        assert result == {"adapter_config.json": True, "adapter_model.safetensors": True}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
