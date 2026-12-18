from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from ai.training.backup_dual_model_sft_checkpoints import sha256_file
from training.validate_campaign_adapter import tensor_summary, validate_adapter


def export_fixture(root: Path, *, step: int = 1, nonfinite: bool = False, mismatched: bool = False) -> Path:
    config = {"base_model_name_or_path": "google/gemma-4-26B-A4B-it", "r": 2, "peft_type": "LORA"}
    (root / "adapter_config.json").write_text(json.dumps(config))
    matrix_a = torch.ones(2, 3)
    matrix_b = torch.ones(4, 3 if mismatched else 2)
    if nonfinite:
        matrix_b[0, 0] = float("nan")
    save_file(
        {"layer.q_proj.lora_A.weight": matrix_a, "layer.q_proj.lora_B.weight": matrix_b},
        str(root / "adapter_model.safetensors"),
    )
    files = [
        {"name": name, "size_bytes": (root / name).stat().st_size, "sha256": sha256_file(root / name)}
        for name in ("adapter_config.json", "adapter_model.safetensors")
    ]
    manifest = {
        "label": "gemma4",
        "checkpoint_step": step,
        "artifact_uri": "wandb-artifact:///fixture/model:v1",
        "artifact_version": "v1",
        "local_files": files,
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_valid_export_is_checked_without_claiming_finality(tmp_path: Path) -> None:
    report = validate_adapter(export_fixture(tmp_path), require_trained=True)
    assert report["all_values_finite"] is True
    assert report["nonzero_lora_b_elements"] > 0
    assert report["finality_proven"] is False


def test_fused_expert_rank_uses_packed_expert_count(tmp_path: Path) -> None:
    path = tmp_path / "expert.safetensors"
    save_file(
        {
            "layer.moe.experts.lora_A.weight": torch.ones(128, 3),
            "layer.moe.experts.lora_B.weight": torch.ones(4, 128),
        },
        str(path),
    )
    assert tensor_summary(path, expected_rank=1, packed_experts=128)["pair_inner_dimension_counts"] == {128: 1}
    with pytest.raises(ValueError, match="rank differs from adapter configuration"):
        tensor_summary(path, expected_rank=2, packed_experts=128)


@pytest.mark.parametrize("kind", ["initial", "nan", "rank", "tampered", "base", "config_rank"])
def test_invalid_or_initial_exports_are_rejected(tmp_path: Path, kind: str) -> None:
    path = export_fixture(
        tmp_path, step=0 if kind == "initial" else 1, nonfinite=kind == "nan", mismatched=kind == "rank"
    )
    if kind == "tampered":
        with (path / "adapter_model.safetensors").open("ab") as stream:
            stream.write(b"changed")
    if kind in {"base", "config_rank"}:
        config_path = path / "adapter_config.json"
        config = json.loads(config_path.read_text())
        if kind == "base":
            config["base_model_name_or_path"] = "unapproved/model"
        else:
            config["r"] = 3
        config_path.write_text(json.dumps(config))
        manifest_path = path / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        entry = next(item for item in manifest["local_files"] if item["name"] == "adapter_config.json")
        entry.update(size_bytes=config_path.stat().st_size, sha256=sha256_file(config_path))
        manifest_path.write_text(json.dumps(manifest))
    expected = {
        "initial": "export is initial",
        "nan": "nonfinite",
        "rank": "incompatible ranks",
        "tampered": "differs from preserved manifest",
        "base": "outside the selected model",
        "config_rank": "rank differs from adapter configuration",
    }
    with pytest.raises(ValueError, match=expected[kind]):
        validate_adapter(path, require_trained=True)
