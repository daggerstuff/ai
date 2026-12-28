import hashlib
import json
import re
from collections.abc import Callable
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any, Protocol

REFERENCE = "wutang/pixelated-empathy-kan28/pixelated-v32b-qwen3-8b-lora"

MAX_TURNS = 32
MAX_TURN_LENGTH = 2000

Turn = dict[str, str]
Coach = Callable[[list[Turn]], dict[str, Any]]

class OutputRejectedError(ValueError):
    pass


def decode_reviewed_output(tokens, tokenizer, expected, turns):
    if len(tokens) == 0 or tokens[-1].item() != tokenizer.eos_token_id:
        raise OutputRejectedError("missing_terminal_eos")
    text = tokenizer.decode(tokens[:-1], skip_special_tokens=False)
    # Manifest key order is not part of the reviewed answer.
    ordered = {"turn": expected["turn"], "skill": expected["skill"]}
    reversed_order = {"skill": expected["skill"], "turn": expected["turn"]}
    if text.strip() not in {
        json.dumps(answer, separators=separators)
        for answer in (ordered, reversed_order)
        for separators in (", ", ": "), (",", ":")
    }:
        raise OutputRejectedError("reviewed_output_mismatch")
    return validate(json.loads(text), expected, turns)


class AdapterStatus(Protocol):
    enabled: bool
    num_adapter_layers: int
    available_adapters: list[str]
    active_adapters: list[str]
    merged_adapters: list[str]
    peft_types: dict[str, str]


def require(ok: object) -> None:
    if not ok:
        raise ValueError("coach unavailable")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_adapter(status: AdapterStatus) -> None:
    require(status.enabled is True and status.num_adapter_layers > 0)
    require(status.available_adapters == status.active_adapters == ["v32b"])
    require(status.merged_adapters == [] and status.peft_types == {"v32b": "LORA"})


def verify(root: Path, release: str) -> dict[str, Any]:
    manifest = root / "manifest.json"
    require(not root.is_symlink() and not manifest.is_symlink() and digest(manifest) == release)
    spec: dict[str, Any] = json.loads(manifest.read_bytes())
    require(spec["reference"] == REFERENCE and re.fullmatch(r"v[0-9]+", spec["version"]))
    require(spec["base"] == "Qwen/Qwen3-8B" and re.fullmatch("[a-f0-9]{40}", spec["revision"]))
    require(spec["code"] == digest(Path(__file__)))
    for package in ("torch", "transformers", "peft", "safetensors", "tokenizers"):
        require(version(package) == spec["versions"][package])
    files: dict[str, str] = {}
    for path in root.rglob("*"):
        require(not path.is_symlink())
        if not path.is_dir() and path != manifest:
            require(path.is_file() and path.suffix in {".json", ".safetensors", ".jinja", ".txt"})
            files[path.relative_to(root).as_posix()] = digest(path)
    require(files == spec["files"])
    require(
        {
            "base/config.json",
            "base/tokenizer.json",
            "base/tokenizer_config.json",
            "adapter/adapter_model.safetensors",
            "adapter/adapter_config.json",
        }
        <= files.keys()
    )
    require("base/adapter_config.json" not in files and any((root / "base").glob("*.safetensors")))
    require(files["adapter/adapter_model.safetensors"] == spec["adapter_sha256"])
    require(bool(spec["reviewed"]))
    return spec


def authorize(turns: list[Turn], reviewed: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    require(isinstance(turns, list) and 0 < len(turns) <= MAX_TURNS)
    ids: set[str] = set()
    for turn in turns:
        require(set(turn) == {"id", "role", "text"} and turn["role"] in ("client", "trainee"))
        require(re.fullmatch("[A-Za-z0-9_-]{1,64}", turn["id"]) and turn["id"] not in ids)
        require(isinstance(turn["text"], str) and turn["text"].strip() and len(turn["text"]) <= MAX_TURN_LENGTH)
        ids.add(turn["id"])
    payload = json.dumps(turns, sort_keys=True, separators=(",", ":"))
    key = hashlib.sha256(payload.encode()).hexdigest()
    require(key in reviewed and reviewed[key]["action"] == "coach")
    return payload, reviewed[key]["answer"]


def validate(answer: dict[str, Any], expected: dict[str, Any], turns: list[Turn]) -> dict[str, Any]:
    require(answer == expected and set(answer) == {"turn", "skill"})
    require(answer["skill"] in ("reflect", "clarify"))
    require(any(t["role"] == "trainee" and t["id"] == answer["turn"] for t in turns))
    return answer


def runtime_device(torch, spec):
    device = spec.get("device", "cpu")
    require(device in ("cpu", "cuda:0"))
    if device == "cuda:0":
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False))
    return device


def _prepare(turns, reviewed, tokenizer):
    payload, expected = authorize(turns, reviewed)
    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "Return JSON only: turn (trainee id), skill (reflect or clarify)."},
            {"role": "user", "content": payload},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return prompt, expected


def _decode_row(tokens, tokenizer, expected, turns):
    eos = (tokens == tokenizer.eos_token_id).nonzero(as_tuple=False).flatten()
    if eos.numel():
        tokens = tokens[: eos[0].item() + 1]
    return decode_reviewed_output(tokens, tokenizer, expected, turns)


def load(root: Path, release: str) -> Coach:
    spec = verify(root, release)
    torch = import_module("torch")
    device = runtime_device(torch, spec)
    peft = import_module("peft")
    transformers = import_module("transformers")

    base = root / "base"
    tokenizer = transformers.AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    require(hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() == spec["template"])
    require(tokenizer.pad_token_id is not None and tokenizer.eos_token_id is not None)
    tokenizer.padding_side = "left"
    model, info = transformers.AutoModelForCausalLM.from_pretrained(
        base,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        output_loading_info=True,
    )
    require(model.config.model_type == "qwen3" and not any(info.values()))
    require(not getattr(model, "is_quantized", False))
    model = (
        peft.PeftModel.from_pretrained(
            model, str(root / "adapter"), adapter_name="v32b", local_files_only=True, is_trainable=False
        )
        .to(device)
        .eval()
    )
    check_adapter(model.get_model_status())
    limit = min(4096, model.config.max_position_embeddings)

<<<<<<< HEAD
    def coach(turns):
        prompt, expected = _prepare(turns, spec["reviewed"], tokenizer)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
=======
    def coach(turns: list[Turn]) -> dict[str, Any]:
        payload, expected = authorize(turns, spec["reviewed"])
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "Return JSON only: turn (trainee id), skill (reflect or clarify)."},
                {"role": "user", "content": payload},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
>>>>>>> c6ee9e138
        size = inputs.input_ids.shape[1]
        require(size + 96 <= limit)
        check_adapter(model.get_model_status())
        with torch.inference_mode():
            tokens = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=96)[0, size:]
        check_adapter(model.get_model_status())
        return _decode_row(tokens, tokenizer, expected, turns)

    def coach_many(batch):
        require(isinstance(batch, list) and len(batch) > 0)
        prepared = [_prepare(turns, spec["reviewed"], tokenizer) for turns in batch]
        prompts = [prompt for prompt, _expected in prepared]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        size = inputs.input_ids.shape[1]
        require(size + 96 <= limit)
        check_adapter(model.get_model_status())
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=96,
                pad_token_id=tokenizer.pad_token_id,
            )
        check_adapter(model.get_model_status())
        require(outputs.shape[0] == len(batch))
        return [
            _decode_row(row[size:], tokenizer, expected, turns)
            for row, (_prompt, expected), turns in zip(outputs, prepared, batch, strict=True)
        ]

    coach.batch = coach_many
    return coach
