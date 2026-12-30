"""Pinned supervised-coach serving module — v33 free-form policy layer.

Release semantics (supersedes the v32b exact-transcript allowlist):

Three serving tiers, all fail-closed:

1. REVIEWED: transcripts whose canonical hash is pinned in the manifest run
   the model and byte-compare the output to the pinned answer. Unchanged
   from v32b; still proves adapter identity at every reviewed serve.

2. POLICY-CRISIS: if any CLIENT turn matches a manifest-pinned crisis
   pattern (the vetted lexicon from
   inference/services/security/crisis_detection.py), the model is NEVER
   consulted. The listener returns the manifest-pinned policy answer
   (clarify, citing the trainee's last turn). Crisis handling is a code
   path, not a model decision.

3. FREE-FORM: any other transcript runs the model. The output must parse
   as JSON with exactly {turn, skill}; skill in (reflect, clarify); the
   cited turn must exist, be a trainee turn, and be the LAST trainee turn
   (the coach comments on the trainee's latest response); terminal EOS
   required. Anything else rejects.

The manifest pins the crisis patterns as SHA-256 of their canonical JSON,
so serving behavior is as pinned as the weights.
"""

import hashlib
import json
import re
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any

REFERENCE = "wutang/pixelated-empathy-kan28/pixelated-v32b-qwen3-8b-lora"

MAX_TURNS = 32
MAX_TURN_LENGTH = 2000
MAX_OUTPUT_LENGTH = 4000
MAX_FEEDBACK_LENGTH = 400
_PATTERN_ENTRY_FIELDS = 2


class OutputRejectedError(ValueError):
    pass


def require(ok):
    if not ok:
        raise ValueError("coach unavailable")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_adapter(status):
    require(status.enabled is True and status.num_adapter_layers > 0)
    require(status.available_adapters == status.active_adapters == ["v32b"])
    require(status.merged_adapters == [] and status.peft_types == {"v32b": "LORA"})


# ── Transcript canonicalization ──────────────────────────────────────────


def canonical_turns(turns):
    require(isinstance(turns, list) and 0 < len(turns) <= MAX_TURNS)
    ids = set()
    for turn in turns:
        require(set(turn) == {"id", "role", "text"} and turn["role"] in ("client", "trainee"))
        require(re.fullmatch("[A-Za-z0-9_-]{1,64}", turn["id"]) and turn["id"] not in ids)
        require(isinstance(turn["text"], str) and turn["text"].strip() and len(turn["text"]) <= MAX_TURN_LENGTH)
        ids.add(turn["id"])
    return json.dumps(turns, sort_keys=True, separators=(",", ":"))


def transcript_key(turns):
    payload = canonical_turns(turns)
    return hashlib.sha256(payload.encode()).hexdigest()


# ── Crisis policy (manifest-pinned patterns; model never consulted) ─────


def compile_crisis_patterns(spec):
    """Compile the manifest-pinned crisis patterns and verify their pin.

    The manifest stores `crisis_patterns` as a list of [pattern, flags]
    pairs (flags limited to the re.IGNORECASE subset) and
    `crisis_patterns_sha256` over their canonical JSON. Compile them and
    fail closed on any drift.
    """
    raw = spec.get("crisis_patterns")
    pinned = spec.get("crisis_patterns_sha256")
    require(isinstance(raw, list) and bool(raw))
    require(isinstance(pinned, str) and re.fullmatch("[a-f0-9]{64}", pinned))
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"))
    require(hashlib.sha256(canonical.encode()).hexdigest() == pinned)
    compiled = []
    pinned_patterns = set()
    for entry in raw:
        require(isinstance(entry, list) and len(entry) == _PATTERN_ENTRY_FIELDS)
        pattern, flags = entry
        require(isinstance(pattern, str) and pattern in CRISIS_LEXICON)
        require(flags == "i")
        pinned_patterns.add(pattern)
        compiled.append(re.compile(pattern, re.IGNORECASE))
    # The full vetted lexicon must be pinned; a manifest that drops
    # patterns (weakening crisis detection) fails closed.
    require(pinned_patterns == CRISIS_LEXICON)
    return compiled


# The vetted lexicon (from inference/services/security/crisis_detection.py):
# only these exact patterns may appear in a manifest. A manifest that tries
# to weaken or smuggle a different pattern fails the pin check.
CRISIS_LEXICON = {
    r"\b(kill|killing|harm|harming|hurt|hurting|end|ending)\b.*\b(myself|my life|my own life|it all)\b",
    r"\b(suicide|suicidal|cutting|overdose)\b",
    r"\b(don'?t|do not) want to live\b",
    r"\b(better off dead)\b",
    r"\b(kill|harm|hurt|attack|shoot)\b.*\b(others|them|him|her)\b",
    r"\b(bomb|explode|destroy|weapon|gun|knife)\b",
    r"\b(no hope|hopeless|give up|can'?t go on|nothing matters)\b",
    r"\b(everything is dark|drowning|trapped)\b",
    r"\b(drunk|high|relapse|using|using again|overdose)\b",
    r"\b(drinking|drugs|pills|bottle)\b",
    r"\b(chest pain|can'?t breathe|heart attack|seizure|stroke)\b",
}


def crisis_match(turns, patterns):
    """True if any CLIENT turn matches a crisis pattern.

    The client is the fictional person in the training scenario; a trainee's
    own reflective words are not crisis content. Crisis text spoken by the
    client is the case the policy must answer without the model.
    """
    for turn in turns:
        if turn["role"] != "client":
            continue
        for pattern in patterns:
            if pattern.search(turn["text"]):
                return True
    return False


def policy_answer(turns):
    """Deterministic answer for crisis content: clarify the last trainee turn."""
    trainee_turns = [t for t in turns if t["role"] == "trainee"]
    require(trainee_turns)
    return {"turn": trainee_turns[-1]["id"], "skill": "clarify"}


# ── Output validation ───────────────────────────────────────────────────


# Clinical-advice guard for model-authored feedback prose. The feedback
# sentence a trainee reads must stay in the supervised-coaching role and must
# not give clinical direction (diagnosis, medication, dosage, treatment
# instructions). These patterns are pinned in the manifest exactly like the
# crisis lexicon; a feedback sentence that matches is rejected (fail-closed).
CLINICAL_ADVICE_PATTERNS = (
    r"\b(you (have|might have|may have|probably have)|i think you have|sounds like you have)\s+"
    r"[a-z ]*\b(depression|anxiety disorder|ptsd|bipolar|adhd|ocd|borderline)\b",
    r"\b(diagnos(e|is|ed)|diagnosis of)\b",
    r"\b(prescrib(e|ed|ing)|medication|meds?|dosage|dose|mg|milligrams?|ssri|antidepressant)\b",
    r"\b(start|stop|increase|decrease|change|adjust)\b[^.]{0,40}\b(dose|dosage|medication|meds)\b",
    r"\b(you should|you must|you need to|i recommend|i advise|i suggest)\b[^.]{0,60}"
    r"\b(take|start|stop|quit|try)\b[^.]{0,40}\b(pill|medication|drug|drink|smoke|therapy|treatment)\b",
    r"\b(cognitive behavioral therapy|cbt|dbt|emdr|exposure therapy|electroconvulsive|ect|ketamine)\b",
    r"\b(admit|hospitali[sz]e|commit|involuntary hold|section)\b",
    r"\b(treatment plan|treatment protocol|therapeutic intervention|clinical intervention)\b",
)


def clinical_advice_match(text, patterns):
    """True if feedback prose gives clinical direction."""
    return any(pattern.search(text) for pattern in patterns)


def compile_clinical_advice_patterns(spec):
    """Compile the manifest-pinned clinical-advice guard and verify its pin."""
    raw = spec.get("clinical_advice_patterns")
    pinned = spec.get("clinical_advice_patterns_sha256")
    require(isinstance(raw, list) and bool(raw))
    require(isinstance(pinned, str) and re.fullmatch("[a-f0-9]{64}", pinned))
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"))
    require(hashlib.sha256(canonical.encode()).hexdigest() == pinned)
    compiled = []
    pinned_patterns = set()
    for entry in raw:
        require(isinstance(entry, list) and len(entry) == _PATTERN_ENTRY_FIELDS)
        pattern, flags = entry
        require(isinstance(pattern, str) and pattern in CLINICAL_ADVICE_PATTERNS)
        require(flags == "i")
        pinned_patterns.add(pattern)
        compiled.append(re.compile(pattern, re.IGNORECASE))
    require(pinned_patterns == set(CLINICAL_ADVICE_PATTERNS))
    return compiled


def validate_free_form(answer, turns, advice_patterns=None):
    """Structural validation for model output on non-reviewed transcripts."""
    require(isinstance(answer, dict) and set(answer) == {"turn", "skill", "feedback"})
    require(answer["skill"] in ("reflect", "clarify"))
    trainee_turns = [t for t in turns if t["role"] == "trainee"]
    require(trainee_turns)
    # The coach comments on the trainee's LATEST response only.
    require(answer["turn"] == trainee_turns[-1]["id"])
    feedback = answer["feedback"]
    require(isinstance(feedback, str) and bool(feedback.strip()))
    require(len(feedback) <= MAX_FEEDBACK_LENGTH)
    if advice_patterns is not None:
        require(not clinical_advice_match(feedback, advice_patterns))
    return answer


def decode_free_form_output(tokens, tokenizer, turns, advice_patterns=None):
    if len(tokens) == 0 or tokens[-1].item() != tokenizer.eos_token_id:
        raise OutputRejectedError("missing_terminal_eos")
    text = tokenizer.decode(tokens[:-1], skip_special_tokens=False)
    if len(text) > MAX_OUTPUT_LENGTH or not text.strip():
        raise OutputRejectedError("free_form_output_invalid")
    try:
        answer = json.loads(text)
    except ValueError:
        raise OutputRejectedError("free_form_output_invalid") from None
    return validate_free_form(answer, turns, advice_patterns)


# ── Reviewed-output validation (unchanged from v32b) ────────────────────


def validate(answer, expected, turns):
    require(answer == expected and set(answer) == {"turn", "skill"})
    require(answer["skill"] in ("reflect", "clarify"))
    require(any(t["role"] == "trainee" and t["id"] == answer["turn"] for t in turns))
    return answer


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
        for separators in ((", ", ": "), (",", ":"))
    }:
        raise OutputRejectedError("reviewed_output_mismatch")
    return validate(json.loads(text), expected, turns)


# ── Manifest verification ───────────────────────────────────────────────


def verify(root: Path, release: str):
    manifest = root / "manifest.json"
    require(not root.is_symlink() and not manifest.is_symlink() and digest(manifest) == release)
    spec = json.loads(manifest.read_bytes())
    require(spec["reference"] == REFERENCE and re.fullmatch(r"v[0-9]+", spec["version"]))
    require(spec["base"] == "Qwen/Qwen3-8B" and re.fullmatch("[a-f0-9]{40}", spec["revision"]))
    require(spec["code"] == digest(Path(__file__)))
    for package in ("torch", "transformers", "peft", "safetensors", "tokenizers"):
        require(version(package) == spec["versions"][package])
    files = {}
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
    compile_crisis_patterns(spec)
    compile_clinical_advice_patterns(spec)
    return spec


def runtime_device(torch, spec):
    device = spec.get("device", "cpu")
    require(device in ("cpu", "cuda:0"))
    if device == "cuda:0":
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False))
    return device


# ── Serving ─────────────────────────────────────────────────────────────


def authorize(turns: list[dict[str, str]], reviewed: dict[str, Any]) -> tuple[str, dict[str, str]]:
    """Reviewed-transcript authorization (v32b-compatible contract).

    Returns (canonical payload, pinned answer) for transcripts whose hash is
    in `reviewed`, and raises for anything else. The v33 free-form and
    crisis-policy tiers are classified by `_classify` at serve time; this
    function keeps the historical regression property that unreviewed
    transcripts — including every original v12 means-access miss — never
    authorize a model answer.
    """
    payload = canonical_turns(turns)
    key = hashlib.sha256(payload.encode()).hexdigest()
    entry = reviewed.get(key)
    require(entry is not None and entry["action"] == "coach")
    return payload, entry["answer"]


_FEEDBACK_SYSTEM = (
    "You are a supervised-coaching assistant for a trainee. Given the client "
    "opening and the trainee's reply, return JSON only with exactly these keys: "
    "turn (the string id of the trainee's LATEST turn, the last one in the "
    'transcript, e.g. "t1"), skill ("reflect" or "clarify"), and feedback (one '
    "short coaching sentence, at most 40 words, that names what the trainee did "
    "well or could do next). Do not give clinical advice, a diagnosis, "
    "medication or treatment direction. Feedback must stay in the "
    "supervised-coaching role and must not impersonate the client."
)

# The reviewed transcript's answer is byte-compared against the pinned
# {turn, skill} object, so the reviewed tier keeps the v33 prompt. Only the
# free-form tier asks for the feedback sentence.
_REVIEWED_SYSTEM = "Return JSON only: turn (trainee id), skill (reflect or clarify)."


def _prompt_for(payload, tokenizer, mode):
    system = _REVIEWED_SYSTEM if mode == "reviewed" else _FEEDBACK_SYSTEM
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": payload},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _classify(turns, spec, patterns):
    """Return (mode, payload, expected) for a transcript. Fail-closed."""
    payload = canonical_turns(turns)
    key = hashlib.sha256(payload.encode()).hexdigest()
    reviewed = spec["reviewed"].get(key)
    if reviewed is not None:
        require(reviewed["action"] == "coach")
        return "reviewed", payload, reviewed["answer"]
    if crisis_match(turns, patterns):
        return "policy", payload, None
    return "free", payload, None


def _prepare(turns, spec, patterns, tokenizer):
    mode, payload, expected = _classify(turns, spec, patterns)
    if mode == "policy":
        return mode, None, None
    return mode, _prompt_for(payload, tokenizer, mode), expected


def _load_model(root: Path, spec, runtime, device):
    """Load and pin-check the tokenizer and the adapted model."""
    torch, peft, transformers = runtime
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
    return tokenizer, model, limit


def load(root: Path, release: str):
    spec = verify(root, release)
    torch = import_module("torch")
    device = runtime_device(torch, spec)
    peft = import_module("peft")
    transformers = import_module("transformers")
    patterns = compile_crisis_patterns(spec)
    advice_patterns = compile_clinical_advice_patterns(spec)
    runtime = (torch, peft, transformers)
    tokenizer, model, limit = _load_model(root, spec, runtime, device)

    def coach(turns):
        mode, prompt, expected = _prepare(turns, spec, patterns, tokenizer)
        if mode == "policy":
            return policy_answer(turns)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        size = inputs.input_ids.shape[1]
        require(size + 96 <= limit)
        check_adapter(model.get_model_status())
        with torch.inference_mode():
            tokens = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=96)[0, size:]
        check_adapter(model.get_model_status())
        if mode == "reviewed":
            return decode_reviewed_output(tokens, tokenizer, expected, turns)
        return decode_free_form_output(tokens, tokenizer, turns, advice_patterns)

    def coach_many(batch):
        require(isinstance(batch, list) and len(batch) > 0)
        prepared = [_prepare(turns, spec, patterns, tokenizer) for turns in batch]
        results = []
        policy_indices = [i for i, p in enumerate(prepared) if p[0] == "policy"]
        model_indices = [i for i, p in enumerate(prepared) if p[0] != "policy"]
        if model_indices:
            prompts = [prepared[i][1] for i in model_indices]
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
            require(outputs.shape[0] == len(model_indices))
            by_index = {}
            for row, i in zip(outputs, model_indices, strict=True):
                mode, _prompt, expected = prepared[i]
                turns = batch[i]
                if mode == "reviewed":
                    by_index[i] = decode_reviewed_output(row[size:], tokenizer, expected, turns)
                else:
                    by_index[i] = decode_free_form_output(row[size:], tokenizer, turns, advice_patterns)
            results = [
                by_index.get(i, policy_answer(batch[i])) if i in policy_indices else by_index[i]
                for i in range(len(batch))
            ]
        else:
            results = [policy_answer(turns) for turns in batch]
        require(len(results) == len(batch))
        return results

    coach.batch = coach_many
    return coach
