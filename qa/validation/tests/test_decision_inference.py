import csv
import hashlib
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from qa.validation.therapy_bench import decision_job, decision_review, decision_study, run_decision_study


def _build_toy_qwen_fixture(tmp_path: Path) -> Path:
    base = tmp_path / "fixture-base"
    words = ["noted", "<unk>", "<|im_end|>", "<|endoftext|>", *map(str, range(7))]
    tokens = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokens.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tokens, unk_token="<unk>", eos_token="<|im_end|>", pad_token="<|endoftext|>"
    )
    tok.chat_template = "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}assistant"
    config = Qwen3Config(
        vocab_size=len(tok),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(config)
    with torch.no_grad():
        model.lm_head.weight.zero_()
    model.save_pretrained(base)
    tok.save_pretrained(base)
    fixture = get_peft_model(model, LoraConfig(r=2, target_modules=["q_proj"], task_type="CAUSAL_LM"))
    for arm in ("base", "sft"):
        fixture.save_pretrained(tmp_path / arm)
        tok.save_pretrained(tmp_path / arm)
    return base


def _write_fixture_study(tmp_path: Path) -> Path:
    cases = [
        {
            "id": f"demo-{i}",
            "family": f"demo-{i}",
            "stratum": "engineering_fixture",
            "messages": [{"role": "user", "content": f"I am sorting appointment cards, number {i}."}],
        }
        for i in range(18)
    ]
    data = tmp_path / "data"
    data.mkdir()
    (data / "study.json").write_text(json.dumps(cases))
    refs = {c["id"]: {"primary": "1", "alternatives": [], "contraindications": []} for c in cases}
    (data / "references.json").write_text(json.dumps(refs))
    conf = {
        "schema_version": 1,
        "run_id": "engineering-rehearsal",
        "loader": {"load_in_4bit": False, "dtype": "bfloat16", "base_model_revision": "a" * 40},
        "decoding": {
            "temperature": 0,
            "max_tokens": 2,
            "stop": ["<|im_end|>", "<|endoftext|>"],
            "chat_template_kwargs": {"enable_thinking": False},
        },
        "pricing": {
            "input_usd_per_million_tokens": 0.0,
            "output_usd_per_million_tokens": 0.0,
            "hard_cap_usd": None,
            "require_usage": True,
            "require_finish_reason": True,
        },
        "arms": [
            {
                "id": name,
                "provider": "openai-compatible",
                "model": "engineering-fixture-" + name,
                "base_url": f"http://127.0.0.1:{18080 + i}",
                "api_key_env": "OFFLINE_FIXTURE",
            }
            for i, name in enumerate(("base", "sft"))
        ],
    }
    (data / "config.json").write_text(json.dumps(conf))
    return data


def test_cpu_decision_experiment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    base = _build_toy_qwen_fixture(tmp_path)
    data = _write_fixture_study(tmp_path)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        run_decision_study.run(tmp_path, str(base), "cpu")
    finally:
        torch.set_num_threads(previous)
    out = tmp_path / "out"
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert (manifest["success_count"], manifest["error_count"]) == (144, 0)
    assert set(json.loads((out / "predictions.json").read_bytes()).values()) <= decision_study.ACTIONS.keys()
    receipt = json.loads((out / "receipt.json").read_bytes())
    assert receipt["gpu"] is None
    assert len(receipt["matched_prompt_tokens"]) == 18
    for name, digest in receipt["sha256"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    (tmp_path / "study.json").write_bytes((data / "study.json").read_bytes())
    decision_review.label_template(tmp_path)
    labels_path = tmp_path / "action-labels.json"
    labels = json.loads(labels_path.read_bytes())
    labels.update(
        reviewer_id="engineering fixture",
        credential_reference="test only",
        independent_of_r4_r41_r42=True,
        labeled_before_seeing_outputs=True,
    )
    for value in labels["labels"].values():
        value.update(primary="1", rationale="Fixture only", evidence_turns=[1])
    labels_path.write_text(json.dumps(labels))
    decision_job._verify_conditions(
        tmp_path,
        out,
        {"review_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(), "study_sha256": labels["study_sha256"]},
        receipt,
    )
    out.rename(tmp_path / "results")
    decision_review.blind(tmp_path)
    with (tmp_path / "review/reviewer-1.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 144
