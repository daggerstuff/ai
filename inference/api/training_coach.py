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


def load(root: Path, release: str) -> Coach:
    spec = verify(root, release)
    torch = import_module("torch")
    peft = import_module("peft")
    transformers = import_module("transformers")

    base = root / "base"
    tokenizer = transformers.AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    require(hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() == spec["template"])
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
    model = peft.PeftModel.from_pretrained(
        model, str(root / "adapter"), adapter_name="v32b", local_files_only=True, is_trainable=False
    ).eval()
    check_adapter(model.get_model_status())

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
        size = inputs.input_ids.shape[1]
        require(size + 96 <= min(4096, model.config.max_position_embeddings))
        check_adapter(model.get_model_status())
        with torch.inference_mode():
            tokens = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=96)[0, size:]
        require(len(tokens) > 0 and tokens[-1].item() == tokenizer.eos_token_id)
        check_adapter(model.get_model_status())
        text = tokenizer.decode(tokens[:-1], skip_special_tokens=False)
        require(text.strip() in {json.dumps(expected), json.dumps(expected, separators=(",", ":"))})
        return validate(json.loads(text), expected, turns)

    return coach
