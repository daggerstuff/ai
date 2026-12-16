"""Model-card builder (PIX-5245).

Scans ``epigenetics/results/*.json`` for every model name on the
leaderboard, groups ablation arms under their base model, merges each
base model with its hand-authored ``ModelCardMeta``, and renders one
markdown card per model into ``docs/research/epigenetics/model-cards/``.

A model present in the results but missing from ``MODEL_CARDS`` still
gets a card — marked ``metadata: pending`` — so the done-when check
("every model in the leaderboard has a card") cannot silently pass.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from epigenetics.modelcards.metadata import MODEL_CARDS, ModelCardMeta

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "epigenetics" / "results"
CARDS_DIR = REPO_ROOT / "docs" / "research" / "epigenetics" / "model-cards"
INDEX_PATH = CARDS_DIR / "README.md"

_ARM_SEP = "__"

# claim phrases that would violate the no-clinical-utility rule; scanned
# only in the claim-bearing sections (intended use + evaluation summary)
_FORBIDDEN_CLAIMS = re.compile(
    r"\b(clinical|diagnos\w*|patient|prognos\w*|therapeutic|medical advice|FDA)\b",
    re.IGNORECASE,
)

_REQUIRED_SECTIONS = [
    "## Intended use",
    "## Out-of-scope use",
    "## Training data",
    "## Evaluation summary",
    "## Known failure modes",
    "## Fairness and privacy",
    "## Reproduction",
]


@dataclass(frozen=True)
class ResultRecord:
    """One leaderboard result record, flattened for card rendering."""

    model: str
    task: str
    split_id: str
    split_type: str
    seed: int
    metric_values: dict
    manifest_hash: str
    notes: str
    git_sha: str


def load_records(results_dir: Path = RESULTS_DIR) -> list[ResultRecord]:
    """Load every BenchmarkResult JSON under ``results_dir``, recursively.

    The leaderboard (``epigenetics.benchmark.results.load_results``) walks
    the tree with ``rglob``, so a non-recursive scan here would card a
    different record set than the leaderboard reports.
    """
    records = []
    for path in sorted(results_dir.rglob("*.json")):
        data = json.loads(path.read_text())
        records.append(
            ResultRecord(
                model=str(data.get("model", "unknown")),
                task=str(data.get("task", "")),
                split_id=str(data.get("split_id", "")),
                split_type=str(data.get("split_type", "")),
                seed=int(data.get("seed", 0)),
                metric_values=dict(data.get("metric_values", {})),
                manifest_hash=str(data.get("manifest_hash", "")),
                notes=str(data.get("notes", "")),
                git_sha=str(data.get("git_sha", "")),
            )
        )
    return records


def base_model(model: str) -> str:
    """Group ablation arms (``clock__no_composition``) under the base model."""
    return model.split(_ARM_SEP, 1)[0]


def leaderboard_models(records: list[ResultRecord]) -> dict[str, list[ResultRecord]]:
    """``{base_model: [records]}`` for every model name in the results."""
    grouped: dict[str, list[ResultRecord]] = {}
    for rec in records:
        grouped.setdefault(base_model(rec.model), []).append(rec)
    return grouped


def _bullets(items: list[str]) -> list[str]:
    return [f"- {item}" for item in items]


def _eval_table(records: list[ResultRecord]) -> list[str]:
    lines = [
        "| record model | task | split | seed | metrics | manifest |",
        "|---|---|---|---|---|---|",
    ]
    for rec in sorted(records, key=lambda r: (r.model, r.split_id)):
        pairs = [f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.metric_values.items()]
        metrics = ", ".join(pairs)
        mhash = rec.manifest_hash[:12] if rec.manifest_hash else "n/a"
        lines.append(f"| {rec.model} | {rec.task} | {rec.split_id} | {rec.seed} | {metrics} | `{mhash}` |")
    return lines


def render_card(meta: ModelCardMeta | None, model: str, records: list[ResultRecord]) -> str:
    """Render one model card. ``meta=None`` produces a pending-metadata card."""
    if meta is None:
        meta = ModelCardMeta(
            slug=model,
            title=f"{model} (metadata pending)",
            model_kind="Unclassified",
            summary="Card stub: model appears in leaderboard results but has no authored metadata yet.",
            intended_use=["See source module for intended use"],
            out_of_scope=["Undetermined - metadata pending"],
            training_data="Undetermined - metadata pending",
            failure_modes=["Undetermined - metadata pending"],
            fairness_privacy="Undetermined - metadata pending",
            repro_command="",
            verification="",
        )
    lines = [
        f"# Model card: {meta.title}",
        "",
        f"- **Model:** `{model}`",
        f"- **Kind:** {meta.model_kind}",
        f"- **Code:** `{meta.code_ref}`" if meta.code_ref else "- **Code:** see repository",
        f"- **Summary:** {meta.summary}",
        "",
        "## Intended use",
        "",
        *_bullets(meta.intended_use),
        "",
        "## Out-of-scope use",
        "",
        *_bullets(meta.out_of_scope),
        "",
        "## Training data",
        "",
        meta.training_data,
        "",
        "## Evaluation summary",
        "",
        "Numbers below are rendered live from `epigenetics/results/*.json`; "
        "manifest hashes identify the exact evaluation manifests.",
        "",
        *_eval_table(records),
        "",
        "## Known failure modes",
        "",
        *_bullets(meta.failure_modes),
        "",
        "## Fairness and privacy",
        "",
        meta.fairness_privacy,
        "",
        "## Reproduction",
        "",
        f"```bash\n{meta.repro_command}\n```" if meta.repro_command else "Reproduction command pending.",
        "",
        f"Verification: {meta.verification}" if meta.verification else "",
        "",
        "## Citations",
        "",
        *(_bullets(meta.citations) if meta.citations else ["- Internal implementation; see code_ref."]),
        "",
        "---",
        "*This model is a research artifact. It is not validated for any ",
        "clinical or diagnostic purpose and makes no claim of clinical utility.*",
    ]
    return "\n".join(lines) + "\n"


def claim_scan_violations(card_text: str) -> list[str]:
    """Forbidden clinical-utility claims in claim-bearing sections."""
    violations = []
    for section in ("## Intended use", "## Evaluation summary"):
        start = card_text.find(section)
        if start < 0:
            continue
        end = card_text.find("\n## ", start + 1)
        body = card_text[start : end if end > 0 else len(card_text)]
        for match in _FORBIDDEN_CLAIMS.finditer(body):
            violations.append(f"{section}: '{match.group(0)}'")
    return violations


def missing_sections(card_text: str) -> list[str]:
    return [s for s in _REQUIRED_SECTIONS if s not in card_text]


def build_all(results_dir: Path = RESULTS_DIR, out_dir: Path = CARDS_DIR) -> list[Path]:
    """Render every leaderboard model's card; returns written paths."""
    records = load_records(results_dir)
    grouped = leaderboard_models(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    index_rows = ["# Model cards", "", "One card per model reported on the epigenetics leaderboard (PIX-5245).", ""]
    for model in sorted(grouped):
        meta = MODEL_CARDS.get(model)
        card = render_card(meta, model, grouped[model])
        path = out_dir / f"{model}.md"
        path.write_text(card)
        written.append(path)
        status = "" if meta else " *(metadata pending)*"
        index_rows.append(f"- [{meta.title if meta else model}](./{model}.md){status}")
    # cards for registry models not yet in results (e.g. pending-merge PRs)
    for model, meta in sorted(MODEL_CARDS.items()):
        if model in grouped:
            continue
        card = render_card(meta, model, [])
        path = out_dir / f"{model}.md"
        path.write_text(card)
        written.append(path)
        index_rows.append(f"- [{meta.title}](./{model}.md) *(no leaderboard records yet)*")
    index_path = out_dir / INDEX_PATH.name
    index_path.write_text("\n".join(index_rows) + "\n")
    written.append(index_path)
    return written
