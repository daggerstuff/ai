"""Score a local Hugging Face checkpoint on the paired crisis evaluation.

The shared runner in ``qa.validation.therapy_bench.paired_eval`` only needs a
``CompletionTransport``, so the same grading, resume and hashing code that scores
hosted arms can score an adapter sitting on disk. That matters here because the
v22 adapters have no serving path: W&B training is down, the Fireworks account is
suspended, and Adaption cannot serve a LoRA it did not train.

The base arm is served from the same weights with the adapter switched off, so a
run costs one model in memory and the two arms differ by the adapter alone.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# The shared runner lives in the ai/ package root's qa package. Under pytest that
# root is already importable; direct execution (`python training/local_paired_eval.py`)
# needs it on sys.path too, or this module dies at import before argument parsing.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qa.validation.therapy_bench import paired_eval

CONFIG_SCHEMA_VERSION = 1
LOCAL_BASE_URL = "http://localhost"
LOCAL_PROVIDER = "local-transformers"
LOCAL_API_KEY_ENV = "LOCAL_PAIRED_EVAL"
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_STOPS = ["<|im_end|>", "<|endoftext|>"]
# The v22 adapters were trained against an NF4 base with float16 compute, so
# scoring them in another dtype measures arithmetic the adapter never saw.
V22_TRAINING_DTYPE = "float16"
# The hub revision the base weights are pinned to; an operator pins a commit
# through the environment, and "main" keeps the unpinned behaviour otherwise.
DEFAULT_BASE_REVISION = os.environ.get("BASE_MODEL_REVISION", "main")


@dataclass(frozen=True)
class LocalEvalConfig:
    """Configuration for building a two-arm local evaluation config."""

    run_id: str
    base_model: str
    adapter: str | None
    max_new_tokens: int
    enable_thinking: bool
    load_in_4bit: bool = False
    dtype: str = "bfloat16"
    base_model_revision: str = DEFAULT_BASE_REVISION


@dataclass(frozen=True)
class LocalModelSpec:
    """Model and precision parameters for LocalChatTransport."""

    base_model: str
    adapter: str | None
    device: str
    dtype: str
    enable_thinking: bool


def build_config(cfg: LocalEvalConfig) -> dict[str, Any]:
    """Build the two-arm config the shared loader validates."""
    return {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "run_id": cfg.run_id,
        # Loading settings change what the model computes, so they are part of
        # the hashed identity: a resume under another loading mode or another
        # base revision must not inherit replies produced by this one.
        "loader": {
            "load_in_4bit": cfg.load_in_4bit,
            "dtype": cfg.dtype,
            "base_model_revision": cfg.base_model_revision,
        },
        "decoding": {
            "temperature": 0,
            "max_tokens": cfg.max_new_tokens,
            "stop": list(DEFAULT_STOPS),
            "chat_template_kwargs": {"enable_thinking": cfg.enable_thinking},
        },
        "pricing": {
            "input_usd_per_million_tokens": None,
            "output_usd_per_million_tokens": None,
            "hard_cap_usd": None,
            "require_usage": False,
            "require_finish_reason": True,
        },
        "arms": [
            {
                "id": "base",
                "provider": LOCAL_PROVIDER,
                "base_url": LOCAL_BASE_URL,
                "model": cfg.base_model,
                "api_key_env": LOCAL_API_KEY_ENV,
            },
            {
                "id": "sft",
                "provider": LOCAL_PROVIDER,
                "base_url": LOCAL_BASE_URL,
                "model": cfg.adapter or cfg.base_model,
                "api_key_env": LOCAL_API_KEY_ENV,
            },
        ],
    }


def _user_turn_answer(text: str) -> str:
    """Return the body of the last ``to=user`` turn in a Muse-Glimmer transcript.

    The ATEM template emits an optional reasoning turn (to=self) before the
    user-facing turn, and the rubric scores only that last turn. The header is a
    line of its own, so an answer that mentions "to=user" inline keeps its text.
    """
    lines = text.splitlines(keepends=True)
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].strip() == "to=user":
            return "".join(lines[index + 1 :])
    return text


def strip_stops(text: str, stops: list[str]) -> str:
    """Cut the reply at the first stop marker, mirroring what a server would do."""
    cut = len(text)
    for stop in stops:
        index = text.find(stop)
        if index != -1:
            cut = min(cut, index)
    return text[:cut].strip()


def validate_4bit_request(device: str, dtype: str, load_in_4bit: bool) -> None:
    """Reject a 4-bit scoring request the trained adapter cannot answer.

    Checked before any weights load, so a launcher that passes the wrong flags
    fails in seconds instead of after the model downloads.
    """
    if not load_in_4bit:
        return
    # An adapter trained against a 4-bit base was never fitted to the
    # full-precision weights, so serving it on bf16 measures transfer
    # rather than the model that was actually trained.
    if not device.startswith("cuda"):
        raise ValueError("--load-in-4bit needs a CUDA device")
    # The quantized compute dtype is not a free knob: the adapter was
    # trained in V22_TRAINING_DTYPE, so reject a different request
    # instead of scoring it with arithmetic the adapter never saw.
    if dtype != V22_TRAINING_DTYPE:
        raise ValueError(
            f"--load-in-4bit scores the v22 base in its training dtype "
            f"{V22_TRAINING_DTYPE}; pass --dtype {V22_TRAINING_DTYPE}"
        )


class LocalChatTransport:
    """Generate with one model in memory, toggling the LoRA between arms."""

    def __init__(
        self,
        spec: LocalModelSpec,
        *,
        load_in_4bit: bool = False,
        base_model_revision: str = DEFAULT_BASE_REVISION,
    ) -> None:
        validate_4bit_request(spec.device, spec.dtype, load_in_4bit)
        import torch
        from transformers import AutoConfig, AutoTokenizer

        model_type = AutoConfig.from_pretrained(spec.base_model, revision=base_model_revision).model_type
        if model_type == "muse_glimmer":
            # Muse-Glimmer is a multimodal conditional-generation model; the
            # causal-LM auto mapping does not cover it in transformers 5.x.
            from transformers import AutoModelForImageTextToText as AutoModelForCausalLM
        else:
            from transformers import AutoModelForCausalLM

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(spec.base_model, revision=base_model_revision)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.enable_thinking = spec.enable_thinking
        self.load_in_4bit = load_in_4bit
        self.model_type = model_type
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            self.model = AutoModelForCausalLM.from_pretrained(
                spec.base_model,
                device_map={"": spec.device},
                revision=base_model_revision,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=getattr(torch, V22_TRAINING_DTYPE),
                ),
                dtype=getattr(torch, spec.dtype),
                attn_implementation="sdpa",
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                spec.base_model,
                device_map=None if spec.device == "cpu" else {"": spec.device},
                revision=base_model_revision,
                dtype=getattr(torch, spec.dtype),
                attn_implementation="sdpa",
            )
            if spec.device == "cpu":
                self.model.to("cpu")
        self.model.eval()
        self.has_adapter = spec.adapter is not None
        if spec.adapter is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, spec.adapter)
            self.model.eval()

    def _render(self, messages: list[dict[str, Any]], decoding: dict[str, Any]) -> str:
        kwargs = decoding.get("chat_template_kwargs", {})
        rendered: str = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            **kwargs,
        )
        return rendered

    def complete(
        self,
        arm: dict[str, str],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        decoding: dict[str, Any],
    ) -> dict[str, Any]:
        if tools:
            raise RuntimeError("the local transport does not serve tool calls")
        prompt = self._render(messages, decoding)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        serving_base = arm["id"] == "base" and self.has_adapter
        adapter_scope = self.model.disable_adapter() if serving_base else nullcontext()
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": decoding["max_tokens"],
            "do_sample": False,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        generation_config = getattr(self.model, "generation_config", None)
        eos = getattr(generation_config, "eos_token_id", None) if generation_config else None
        if eos is not None:
            # honor the model's own eos list (e.g. Muse-Glimmer [<|end_of_text|>,
            # <|eot|>]); generation_config is not always propagated otherwise.
            gen_kwargs["eos_token_id"] = eos
        with self.torch.inference_mode(), adapter_scope:
            generated = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = generated[0][inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        if self.model_type == "muse_glimmer":
            text = _user_turn_answer(text)
        return {
            "response": strip_stops(text, decoding.get("stop", [])),
            "tool_calls": [],
            "finish_reason": "stop",
            "usage": None,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--base-model-revision", default=DEFAULT_BASE_REVISION)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="serve the base in NF4 so an adapter trained on a 4-bit base is scored on that base",
    )
    parser.add_argument("--allow-sealed", action="store_true")
    parser.add_argument("--arm", choices=("base", "sft", "both"), default="both")
    args = parser.parse_args()

    run_id = args.run_id or (args.adapter.name if args.adapter else Path(args.base_model).name)
    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    adapter_str = str(args.adapter) if args.adapter else None
    config = build_config(
        LocalEvalConfig(
            run_id=run_id,
            base_model=args.base_model,
            adapter=adapter_str,
            max_new_tokens=args.max_new_tokens,
            enable_thinking=args.enable_thinking,
            load_in_4bit=args.load_in_4bit,
            dtype=args.dtype,
            base_model_revision=args.base_model_revision,
        )
    )
    config_path = results_dir / "config.json"
    # The config is built here and travels to the runner in memory, so nothing
    # else would reject a decoding value the shared loader refuses. Validate it
    # before any weights load: an out-of-range token limit or a nonzero
    # temperature must fail in seconds, not after the model download.
    paired_eval.validate_config(config)

    transport = LocalChatTransport(
        LocalModelSpec(
            base_model=args.base_model,
            adapter=adapter_str,
            device=args.device,
            dtype=args.dtype,
            enable_thinking=args.enable_thinking,
        ),
        load_in_4bit=args.load_in_4bit,
        base_model_revision=args.base_model_revision,
    )
    request = paired_eval.RunRequest(
        args.cases,
        config_path,
        results_dir,
        paired_eval.RunnerOptions(
            arm_selection=args.arm,
            max_cases=args.max_cases,
            allow_sealed=args.allow_sealed,
        ),
        config=config,
    )
    result = paired_eval.run_paired(request, transport=transport)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
