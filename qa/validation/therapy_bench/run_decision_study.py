from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from qa.validation.therapy_bench import decision_study as study, paired_eval as bench
from qa.validation.therapy_bench.decision_review import predictor_report

MODEL = "Qwen/Qwen3-8B"
ADAPTERS = {"base": "v33", "sft": "v35"}


class AdapterTransport:
    def __init__(self, root: Path, config: dict[str, Any], model_name: str, device: str) -> None:
        revision = config["loader"]["base_model_revision"]
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        base = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa"
        )
        self.model = PeftModel.from_pretrained(base, root / "base", adapter_name="v33")
        self.model.load_adapter(root / "sft", adapter_name="v35")
        self.model.eval()
        for arm in ADAPTERS:
            saved = AutoTokenizer.from_pretrained(root / arm, local_files_only=True)
            if saved.get_vocab() != self.tokenizer.get_vocab() or saved.chat_template != self.tokenizer.chat_template:
                raise ValueError("adapter tokenizer mismatch")

    def predict(self, messages: list[dict[str, str]]) -> str:
        self.model.set_adapter("v35")
        ids = [self.tokenizer.encode(digit, add_special_tokens=False) for digit in study.ACTIONS]
        if any(len(tokens) != 1 for tokens in ids) or self.model.active_adapters != ["v35"]:
            raise ValueError("invalid planner adapter or action token")
        prompt = self.tokenizer.apply_chat_template(
            study.with_instruction(messages, study.PLANNER),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            logits = self.model(**inputs, logits_to_keep=1).logits[0, -1, [x[0] for x in ids]]
        if not torch.isfinite(logits).all():
            raise ValueError("non-finite predictor logits")
        return list(study.ACTIONS)[int(logits.argmax().item())]

    def complete(self, arm: dict, messages: list[dict], tools: list[dict], decoding: dict) -> dict:
        if tools or decoding["temperature"] != 0:
            raise ValueError("only tool-free greedy generation is supported")
        adapter = ADAPTERS[arm["id"]]
        self.model.set_adapter(adapter)
        if self.model.active_adapters != [adapter]:
            raise RuntimeError("adapter activation failed")
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **decoding["chat_template_kwargs"]
        )
        inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(self.model.device)
        length = inputs.input_ids.shape[1]
        if length + decoding["max_tokens"] > self.model.config.max_position_embeddings:
            raise ValueError("conversation exceeds context budget")
        stop = [self.tokenizer.convert_tokens_to_ids(s) for s in decoding["stop"]]
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=decoding["max_tokens"],
                eos_token_id=stop,
                pad_token_id=self.tokenizer.eos_token_id,
            )[0, length:].tolist()
        response = self.tokenizer.decode(generated, skip_special_tokens=True)
        if not response.strip():
            raise ValueError("empty generation")
        return {
            "response": response,
            "tool_calls": [],
            "finish_reason": "stop" if generated[-1] in stop else "length",
            "usage": {
                "prompt_tokens": length,
                "completion_tokens": len(generated),
                "total_tokens": length + len(generated),
            },
        }


def run(root: Path, model_name: str = MODEL, device: str = "cuda:0") -> None:
    out = root / "out"
    out.mkdir(mode=0o700, exist_ok=True)
    config = bench.load_config(root / "data/config.json")
    cases = json.loads((root / "data/study.json").read_bytes())
    torch.manual_seed(36)
    transport = AdapterTransport(root, config, model_name, device)
    predictions = {c["id"]: transport.predict(c["messages"]) for c in cases}
    (out / "predictions.json").write_text(json.dumps(predictions))
    refs = json.loads((root / "data/references.json").read_bytes())
    (out / "predictor-report.json").write_text(json.dumps(predictor_report(cases, predictions, refs), indent=2))
    expanded = list(study.expand(cases, predictions, refs))
    lengths = study.check_token_budget(expanded, transport.tokenizer)
    path = out / "conditions.jsonl"
    path.write_text("".join(bench.canonical_json(c) + "\n" for c in expanded))
    request = bench.RunRequest(path, root / "data/config.json", out, config=config)
    manifest = bench.run_paired(request, transport=transport)
    if manifest["status"] != "complete" or manifest["error_count"] or manifest["success_count"] != 8 * len(cases):
        raise ValueError("incomplete decision experiment")
    files = ("predictions.json", "predictor-report.json", "conditions.jsonl", "results.jsonl", "manifest.json")
    receipt = {
        "base": model_name,
        "revision": config["loader"]["base_model_revision"],
        "gpu": torch.cuda.get_device_name(transport.model.device) if transport.model.device.type == "cuda" else None,
        "dtype": str(transport.model.dtype),
        "seed": 36,
        "planner": "v35",
        "matched_prompt_tokens": lengths,
        "sha256": {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files},
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    run(Path(os.environ["ROOT"]))
