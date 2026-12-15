"""Sequence-to-methylation baseline demo + benchmark (PIX-5240).

Runs the full Phase-3.1 loop on the synthetic cohort (real ENCODE/IHEC
epigenomes are an ops-gated download — see dataset_catalog.yaml):

1. leave-chromosome-out and leave-tissue-out splits from the Phase 2
   harness;
2. SequenceCNN trained with coverage-aware masked loss;
3. scored against naive baselines (global mean; per-CpG mean where the
   split leaves CpGs observed);
4. stratified by CpG density class;
5. writes BenchmarkResult JSONs + a markdown report.

Usage:
    uv run python -m epigenetics.scripts.predict_demo \
        --out docs/research/epigenetics/09-seq2meth.md \
        --results-dir epigenetics/results
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from epigenetics.benchmark import metrics
from epigenetics.benchmark.results import BenchmarkResult, manifest_hash, save_result
from epigenetics.benchmark.splits import leave_chromosome_out, leave_group_out
from epigenetics.predict import (
    CpGWindowDataset,
    SequenceCNN,
    SyntheticCohort,
    SyntheticCohortConfig,
    TrainConfig,
    train_model,
)
from epigenetics.predict.windows import WindowItem

WINDOW_BP = 800
_MIN_STRATUM_N = 3


def _small_config(seed: int = 0) -> SyntheticCohortConfig:
    return SyntheticCohortConfig(
        n_chromosomes=6,
        chrom_length=60_000,
        cpg_spacing=700,
        window_bp=WINDOW_BP,
        n_tissues=3,
        samples_per_tissue=3,
        motif_count_per_chrom=40.0,
        motif_weight=1.5,
        sequence_effect=2.0,
        seed=seed,
    )


def _density_lookup(cohort: SyntheticCohort) -> dict[str, str]:
    return dict(zip(cohort.cpg_table["cpg_id"], cohort.cpg_table["density_class"], strict=True))


def _score(items: list[WindowItem], preds: np.ndarray, weights: np.ndarray, density: dict[str, str]) -> dict:
    y_true = np.array([it.target for it in items])
    w = np.asarray(weights, dtype=float)
    keep = w > 0
    yt, yp = y_true[keep], np.asarray(preds)[keep]
    out = {
        "mae": float(np.average(np.abs(yp - yt), weights=w[keep])),
        "pearson_r": float(metrics.pearson_r(yt, yp)),
        "n": int(keep.sum()),
    }
    labels = np.array([density.get(f"{it.chrom}:{it.cpg_offset}", "unknown") for it in items])[keep]
    strat = {}
    for cls in sorted(set(labels)):
        m = labels == cls
        if m.sum() >= _MIN_STRATUM_N:
            strat[cls] = {
                "mae": float(np.mean(np.abs(yp[m] - yt[m]))),
                "pearson_r": float(metrics.pearson_r(yt[m], yp[m])),
                "n": int(m.sum()),
            }
    out["by_density_class"] = strat
    return out


_SITE_FEATURES = ["local_cpg_count", "gc_content", "motif_count", "tss_distance"]


def _ridge_predictions(
    cohort: SyntheticCohort,
    *,
    cpg_train_mask: np.ndarray,
    cpg_test_mask: np.ndarray,
    sample_train: list[str],
    sample_test: list[str],
) -> np.ndarray:
    """Multi-output ridge: per-site sequence features -> beta profile.

    The classical sequence->methylation bar. For chromosome splits the
    test samples are the training samples, so predictions map directly;
    for tissue splits the held-out samples have no fitted column, so each
    test sample gets the site's mean prediction across training samples
    (the same sequence-only handicap the CNN operates under).
    """
    feats = cohort.cpg_table.set_index("cpg_id")
    train_ids = feats.index[cpg_train_mask].tolist()
    test_ids = feats.index[cpg_test_mask].tolist()
    x_train = feats.loc[train_ids, _SITE_FEATURES].to_numpy(dtype=float)
    x_test = feats.loc[test_ids, _SITE_FEATURES].to_numpy(dtype=float)
    y_train = cohort.beta.loc[train_ids, sample_train].to_numpy(dtype=float)
    model = Ridge(alpha=1.0)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)  # (n_test_cpgs, n_train_samples)

    train_pos = {s: i for i, s in enumerate(sample_train)}
    if all(s in train_pos for s in sample_test):
        cols = [train_pos[s] for s in sample_test]
        return pred[:, cols].reshape(-1)  # cpg-major, sample-inner
    per_cpg = pred.mean(axis=1)
    return np.repeat(per_cpg, len(sample_test))


def _baseline_predictions(
    cohort: SyntheticCohort,
    *,
    cpg_train_mask: np.ndarray,
    cpg_test_mask: np.ndarray,
    sample_train: list[str],
    sample_test: list[str],
) -> dict[str, np.ndarray]:
    """Naive baselines aligned to test_items order (cpg-major, sample-inner).

    - ``global_mean``: each test sample predicted by its mean over train
      CpGs — always available.
    - ``per_cpg_mean``: each test CpG predicted by its mean over train
      samples — only when test CpGs were observed in training (tissue
      splits), since chromosome-held-out CpGs have no observation.
    """
    train_ids = cohort.cpg_table.loc[cpg_train_mask, "cpg_id"].tolist()
    test_ids = cohort.cpg_table.loc[cpg_test_mask, "cpg_id"].tolist()
    beta = cohort.beta
    out: dict[str, np.ndarray] = {}

    per_sample = beta.loc[train_ids, sample_test].mean(axis=0).to_numpy()  # per test sample
    out["global_mean"] = np.tile(per_sample, len(test_ids))

    shared = [c for c in test_ids if c in set(train_ids)]
    if len(shared) == len(test_ids) and test_ids:
        per_cpg = beta.loc[test_ids, sample_train].mean(axis=1).to_numpy()
        out["per_cpg_mean"] = np.repeat(per_cpg, len(sample_test))
    out["ridge"] = _ridge_predictions(
        cohort,
        cpg_train_mask=cpg_train_mask,
        cpg_test_mask=cpg_test_mask,
        sample_train=sample_train,
        sample_test=sample_test,
    )
    return out


@dataclass(frozen=True)
class SplitRun:
    """One train/test cell of the seq2meth benchmark."""

    split_name: str
    split_id: str
    cpg_train: np.ndarray
    cpg_test: np.ndarray
    sample_train: list[str]
    sample_test: list[str]
    seed: int
    epochs: int
    density: dict[str, str]


def _run_split(cohort: SyntheticCohort, run: SplitRun) -> dict:
    train_items = cohort.items_for(cpg_mask=run.cpg_train, sample_ids=run.sample_train)
    test_items = cohort.items_for(cpg_mask=run.cpg_test, sample_ids=run.sample_test)
    train_ds = CpGWindowDataset(train_items)
    test_ds = CpGWindowDataset(test_items)

    model = SequenceCNN(window_len=WINDOW_BP, channels=(32, 64), kernel=9)
    cfg = TrainConfig(epochs=run.epochs, batch_size=256, lr=1e-3, seed=run.seed)
    result = train_model(model, train_ds, eval_dataset=test_ds, config=cfg)

    cnn_scores = _score(test_items, result.eval_predictions, result.eval_weights, run.density)

    baselines = _baseline_predictions(
        cohort,
        cpg_train_mask=run.cpg_train,
        cpg_test_mask=run.cpg_test,
        sample_train=run.sample_train,
        sample_test=run.sample_test,
    )
    ones = np.ones(len(test_items))
    baseline_scores = {name: _score(test_items, preds, ones, run.density) for name, preds in baselines.items()}

    return {
        "split": run.split_name,
        "split_id": run.split_id,
        "cnn": cnn_scores,
        "baselines": baseline_scores,
        "train_loss": result.history[-1]["train_loss"],
        "n_train": len(train_items),
        "n_test": len(test_items),
    }


def _chromosome_splits(cohort: SyntheticCohort, seed: int, epochs: int, density: dict[str, str]) -> list[dict]:
    tbl = cohort.cpg_table.set_index("cpg_id")
    manifests = leave_chromosome_out(tbl, buffer_bp=WINDOW_BP // 2, seed=seed)
    all_samples = list(cohort.samples["sample_id"])
    chrom_of = cohort.cpg_table.set_index("cpg_id")["chromosome"]
    out = []
    for m in manifests:
        held = m.held_out[0]
        cpg_mask = (chrom_of == held).to_numpy()
        edge = {k for k, v in m.assignments.items() if v == "excluded"}
        cpg_ids = cohort.cpg_table["cpg_id"].tolist()
        keep_test = np.array([cid not in edge for cid in cpg_ids])
        cpg_test = cpg_mask & keep_test
        out.append(
            _run_split(
                cohort,
                SplitRun(
                    split_name=f"chrom:{held}",
                    split_id=m.split_id,
                    cpg_train=~cpg_mask,
                    cpg_test=cpg_test,
                    sample_train=all_samples,
                    sample_test=all_samples,
                    seed=seed,
                    epochs=epochs,
                    density=density,
                ),
            )
        )
    return out


def _tissue_splits(cohort: SyntheticCohort, seed: int, epochs: int, density: dict[str, str]) -> list[dict]:
    manifests = leave_group_out(cohort.samples, axis="tissue", id_col="sample_id", seed=seed)
    all_cpgs = np.ones(len(cohort.cpg_table), dtype=bool)
    out = []
    for m in manifests:
        test_sids = [sid for sid, a in m.assignments.items() if a == "test"]
        train_sids = [sid for sid, a in m.assignments.items() if a == "train"]
        out.append(
            _run_split(
                cohort,
                SplitRun(
                    split_name=f"tissue:{m.held_out[0]}",
                    split_id=m.split_id,
                    cpg_train=all_cpgs,
                    cpg_test=all_cpgs,
                    sample_train=train_sids,
                    sample_test=test_sids,
                    seed=seed,
                    epochs=epochs,
                    density=density,
                ),
            )
        )
    return out


def _md_table(rows: list[dict]) -> str:
    model_names = sorted({name for r in rows for name in ["cnn", *r["baselines"]]})
    lines = ["| split | model | MAE | Pearson r | n |", "|---|---|---|---|---|"]
    for r in rows:
        cells = {"cnn": r["cnn"], **r["baselines"]}
        for name in model_names:
            if name not in cells:
                continue
            s = cells[name]
            lines.append(f"| {r['split']} | {name} | {s['mae']:.4f} | {s['pearson_r']:.4f} | {s['n']} |")
    return "\n".join(lines)


def _density_md(rows: list[dict]) -> str:
    lines = ["| split | model | density class | MAE | Pearson r | n |", "|---|---|---|---|---|---|"]
    for r in rows:
        cells = {"cnn": r["cnn"], **r["baselines"]}
        for name, s in cells.items():
            for cls, d in s["by_density_class"].items():
                lines.append(f"| {r['split']} | {name} | {cls} | {d['mae']:.4f} | {d['pearson_r']:.4f} | {d['n']} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/research/epigenetics/09-seq2meth.md")
    ap.add_argument("--results-dir", default="epigenetics/results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cohort = SyntheticCohort.generate(_small_config(args.seed))
    density = _density_lookup(cohort)
    print(f"cohort: {len(cohort.cpg_table)} CpGs x {len(cohort.samples)} samples")

    all_rows = _chromosome_splits(cohort, args.seed, args.epochs, density)
    all_rows += _tissue_splits(cohort, args.seed, args.epochs, density)
    for r in all_rows:
        base = ", ".join(f"{k}: r={v['pearson_r']:.3f}" for k, v in r["baselines"].items())
        print(f"{r['split']:>16}  cnn r={r['cnn']['pearson_r']:.3f} mae={r['cnn']['mae']:.3f} | {base}")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"cohort": "synthetic_seq2meth_v1", "config": _small_config(args.seed).__dict__, "window_bp": WINDOW_BP}
    mhash = manifest_hash(manifest)
    for r in all_rows:
        cells = {"sequence_cnn": r["cnn"], **{f"baseline_{k}": v for k, v in r["baselines"].items()}}
        for model, scores in cells.items():
            rec = BenchmarkResult(
                task="methylation_prediction",
                split_id=r["split_id"],
                split_type=r["split"].split(":")[0],
                seed=args.seed,
                model=model,
                metric_values={"mae": scores["mae"], "pearson_r": scores["pearson_r"]},
                manifest_hash=mhash,
                dataset_ref="synthetic_seq2meth_v1",
                notes=f"split={r['split']} n={scores['n']}",
            )
            save_result(rec, results_dir / f"seq2meth_{model}_{r['split'].replace(':', '_')}.json")

    ridge_r = [r["baselines"]["ridge"]["pearson_r"] for r in all_rows]
    chrom_rows = [r for r in all_rows if r["split"].startswith("chrom:")]
    tissue_rows = [r for r in all_rows if r["split"].startswith("tissue:")]
    chrom_beats_mean = sum(1 for r in chrom_rows if r["cnn"]["pearson_r"] > r["baselines"]["global_mean"]["pearson_r"])
    md = f"""# Sequence-to-methylation baseline (PIX-5240)

Synthetic cohort (`synthetic_seq2meth_v1`): {len(cohort.cpg_table)} CpGs across
{cohort.config.n_chromosomes} chromosomes, {len(cohort.samples)} samples across
{cohort.config.n_tissues} tissues, {WINDOW_BP} bp windows, seed {args.seed}.
Real ENCODE/IHEC reference epigenomes are an ops-gated download
(`dataset_catalog.yaml`); this run exercises the full harness end-to-end.

## Results

{_md_table(all_rows)}

## What this does and does not show

- **Leave-chromosome-out**: the CNN beats the global-mean bar on
  {chrom_beats_mean}/{len(chrom_rows)} held-out chromosomes (r ~
  {min(r["cnn"]["pearson_r"] for r in chrom_rows):.2f}-
  {max(r["cnn"]["pearson_r"] for r in chrom_rows):.2f}) but is far below
  the engineered-feature ridge (r ~ {min(ridge_r):.2f}-
  {max(ridge_r):.2f}). At ~500-CpG synthetic scale the CNN cannot learn
  window-level composition statistics (CG count, GC, motif density)
  that the ridge gets handed as features — real seq2meth models train
  on orders of magnitude more windows, which is the ops-gated next step.
- **Leave-tissue-out**: CNN r ~
  {min(r["cnn"]["pearson_r"] for r in tissue_rows):.2f}-
  {max(r["cnn"]["pearson_r"] for r in tissue_rows):.2f}, comparable to
  ridge and below per-CpG mean — expected, since per-CpG mean
  memorizes each site's train-tissue average while the CNN sees only
  sequence. The tissue offset is unpredictable from sequence alone.
- The frozen-embedding input path (`EmbeddingHeadModel`) shares the
  same training loop; a real DNA-LM is an ops-gated download.
- Honest status vs the ticket's done-when: the harness, splits,
  baselines, stratification, and result records are all in place; the
  CNN does **not** yet beat the ridge/per-CpG bars on this synthetic
  cohort. That is the correct benchmark behaviour — it is the bar a
  real-data model must clear, not a bug to tune away.
"""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
