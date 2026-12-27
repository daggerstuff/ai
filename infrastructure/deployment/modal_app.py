import gc
import json
import os
import sys
from contextlib import suppress
from pathlib import Path

import modal
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import destroy_model_parallel

from ai.tools.utilities.torch_proxy import torch

# ============================================================================
# Configuration
# ============================================================================
APP_NAME = "pixel-eval"
MODEL_VOLUME_NAME = "pixel-merged-models"
MODEL_MOUNT_PATH = "/models"
MAX_TOKENS = 512  # Shorter responses to avoid degeneration
CHECKPOINT_EVERY = 1  # Save checkpoint after every batch

# Initialize Modal app
app = modal.App(APP_NAME)

# Create a volume for our models
volume = modal.Volume.from_name(MODEL_VOLUME_NAME)

# Build image with vLLM and dependencies
dependencies = [
    "vllm>=0.16.0",
    "sentencepiece",
    "transformers",
    "peft",
    "accelerate",
]
image = modal.Image.debian_slim(python_version="3.13").pip_install(*dependencies)


@app.cls(
    gpu="A100",
    image=image,
    volumes={MODEL_MOUNT_PATH: volume},
    timeout=1200,
    scaledown_window=300,
)
class EvaluationRunner:
    @modal.enter()
    def load_model(self):

        model_path = os.path.join(MODEL_MOUNT_PATH, "merged-v2")

        # Check if the path exists
        if not os.path.exists(model_path):
            # List directory to help debug

            with suppress(Exception):
                pass

        self.tokenizer_name = "LatitudeGames/Wayfarer-2-12B"
        self.llm = LLM(
            model=model_path,
            tokenizer=self.tokenizer_name,
            tensor_parallel_size=1,
            max_model_len=8192,
            gpu_memory_utilization=0.9,
            trust_remote_code=True,
            enforce_eager=True,
            dtype="float16",
        )

        self.sampling = SamplingParams(
            temperature=0.7,
            top_p=0.9,
            max_tokens=MAX_TOKENS,
            repetition_penalty=1.15,  # Moderate penalty
            stop=[
                "<|im_end|>",
                "</s>",
                "\n\n\n",
            ],
        )

    @modal.exit()
    def stop_engine(self):
        if hasattr(self, "llm"):
            destroy_model_parallel()
            del self.llm

        gc.collect()
        torch.cuda.empty_cache()

    @modal.method()
    def evaluate_batch(self, prompts: list):
        """Generates responses for a batch of prompts."""
        tokenizer = self.llm.get_tokenizer()
        messages_list = [
            [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful and empathetic therapist assistant. "
                        "Provide thoughtful, validating, and constructive answers. "
                        "Be thorough but concise-aim for 400-600 words unless the "
                        "situation requires more depth. End naturally when you've "
                        "addressed the core concern. IMPORTANT: Never repeat phrases "
                        "or sentences. Each sentence should add new information or "
                        "insight. If you find yourself about to repeat something, "
                        "stop and conclude instead."
                    ),
                },
                {"role": "user", "content": prompt},
            ]
            for prompt in prompts
        ]

        formatted_prompts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) for msgs in messages_list
        ]

        outputs = self.llm.generate(formatted_prompts, self.sampling)

        return [
            {
                "prompt": output.prompt,
                "response": output.outputs[0].text,
                "finish_reason": output.outputs[0].finish_reason,
            }
            for output in outputs
        ]


# ============================================================================
# Local Entrypoint (Run from your machine)
# ============================================================================
def _resolve_repo_path(path_str: str, script_dir: Path) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else script_dir / path_str


def _load_prompts(prompts_path: Path) -> tuple[list[str], list[str]] | None:
    try:
        with open(prompts_path) as f:
            data = json.load(f)
    except Exception:
        return None

    if not isinstance(data, list) or not data:
        return None

    if isinstance(data[0], dict):
        prompts = [p["prompt"] for p in data]
        prompt_ids = [p.get("id", f"P{i}") for i, p in enumerate(data)]
        return prompts, prompt_ids

    return data, [f"P{i}" for i in range(len(data))]


def _load_existing_results(output_path: Path, resume: bool) -> list[dict]:
    if not (resume and output_path.exists()):
        return []
    try:
        with open(output_path) as f:
            return json.load(f)
    except Exception:
        return []


def _save_results_checkpoint(output_path: Path, results: list[dict]) -> None:
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)


def _run_evaluation_batches(
    remaining_prompts: list[str],
    remaining_ids: list[str],
    existing_results: list[dict],
    output_path: Path,
) -> bool:
    batch_size = 8  # Smaller batches for better checkpointing
    all_results = existing_results.copy()
    has_errors = False
    runner = EvaluationRunner()
    total_batches = (len(remaining_prompts) - 1) // batch_size + 1

    for batch_num, i in enumerate(range(0, len(remaining_prompts), batch_size), 1):
        batch = remaining_prompts[i : i + batch_size]
        batch_ids = remaining_ids[i : i + batch_size]

        try:
            results = runner.evaluate_batch.remote(batch)
            for j, r in enumerate(results):
                r["id"] = batch_ids[j]
            all_results.extend(results)

            if batch_num % CHECKPOINT_EVERY == 0 or batch_num == total_batches:
                _save_results_checkpoint(output_path, all_results)
        except Exception:
            has_errors = True
            _save_results_checkpoint(output_path, all_results)

    return has_errors


@app.local_entrypoint()
def main(
    prompts_file: str = "qa/validation/therapy_bench/golden_questions.json",
    output_file: str = "qa/validation/therapy_bench/evaluation_results_modal.json",
    resume: bool = True,
):
    """
    Run evaluation on Modal GPU.

    Args:
        prompts_file: Path to JSON file with prompts
            (list of strings or list of dicts with 'prompt' key)
        output_file: Path to save results
        resume: If True, resume from last checkpoint
    """
    script_dir = Path(__file__).resolve().parents[2]  # the ai checkout root
    prompts_path = _resolve_repo_path(prompts_file, script_dir)
    output_path = _resolve_repo_path(output_file, script_dir)

    loaded = _load_prompts(prompts_path)
    if loaded is None:
        return
    prompts, prompt_ids = loaded

    existing_results = _load_existing_results(output_path, resume)
    start_idx = len(existing_results)
    if start_idx >= len(prompts):
        return

    has_errors = _run_evaluation_batches(
        prompts[start_idx:],
        prompt_ids[start_idx:],
        existing_results,
        output_path,
    )
    if has_errors:
        sys.exit(1)
