"""Deconvolution benchmark demo (PIX-5242).

Builds a versioned synthetic reference panel, generates mixtures with
known proportions, and scores NNLS, regularised NNLS, and the learned
MLP on held-out mixtures — plus a reference-dropout stress test.
Writes BenchmarkResult records and a markdown report.

Usage:
    uv run python -m epigenetics.scripts.deconv_demo \
        --out docs/research/epigenetics/10-deconvolution.md \
        --results-dir epigenetics/results \
        --panel-dir epigenetics/deconv/data/panel_synthetic_v1
"""

from __future__ import annotations

import argparse
from pathlib import Path

from epigenetics.benchmark.results import BenchmarkResult, manifest_hash, save_result
from epigenetics.deconv import (
    LearnedTrainConfig,
    MixtureConfig,
    SyntheticPanelConfig,
    evaluate,
    make_mixtures,
    nnls_deconvolve,
    reference_dropout_stress,
    regularized_deconvolve,
    save_panel,
    synthetic_panel,
    train_on_mixtures,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/research/epigenetics/10-deconvolution.md")
    ap.add_argument("--results-dir", default="epigenetics/results")
    ap.add_argument("--panel-dir", default="epigenetics/deconv/data/panel_synthetic_v1")
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    panel = synthetic_panel(SyntheticPanelConfig(seed=args.seed))
    panel_paths = save_panel(panel, args.panel_dir)
    print(
        f"panel v{panel.manifest['version']}: {len(panel.sites)} sites x "
        f"{len(panel.cell_types)} cell types -> {panel_paths['manifest']}"
    )

    mix_cfg = MixtureConfig(alpha=0.7, noise_sd=0.02)
    bulk_test, props_test = make_mixtures(panel, n_mixtures=args.n_test, config=mix_cfg, seed=args.seed + 100)

    def nnls_fn(bulk, ref_panel):
        return nnls_deconvolve(bulk, ref_panel)

    def ridge_fn(bulk, ref_panel):
        return regularized_deconvolve(bulk, ref_panel, lam=0.05)

    methods = {"nnls": nnls_fn, "ridge_nnls": ridge_fn}
    results: dict[str, dict] = {}
    for name, fn in methods.items():
        pred = fn(bulk_test, panel)
        results[name] = evaluate(pred, props_test)
        print(f"{name:>10}  mean_rmse={results[name]['mean_rmse']:.4f}  mean_r={results[name]['mean_correlation']:.3f}")

    train_cfg = LearnedTrainConfig(n_train=args.n_train, epochs=args.epochs, seed=args.seed)
    learned = train_on_mixtures(panel, config=train_cfg)
    pred_learned = learned.predict(bulk_test)
    results["learned_mlp"] = evaluate(pred_learned, props_test)
    print(
        f"{'learned_mlp':>10}  mean_rmse={results['learned_mlp']['mean_rmse']:.4f}  "
        f"mean_r={results['learned_mlp']['mean_correlation']:.3f}  (val_rmse={learned.train_config['val_rmse']:.4f})"
    )

    # reference-incompleteness stress: drop each cell type, rescore
    def learned_fn(bulk, _panel):
        return learned.predict(bulk)

    stress = {}
    for name, fn in {**methods, "learned_mlp": learned_fn}.items():
        stress[name] = reference_dropout_stress(panel, bulk_test, props_test, deconvolver=fn)

    # result records
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "panel_version": panel.manifest["version"],
        "panel_hash": panel.content_hash(),
        "n_sites": len(panel.sites),
        "cell_types": panel.cell_types,
        "n_test": args.n_test,
        "seed": args.seed,
    }
    mhash = manifest_hash(manifest)
    for name, ev in results.items():
        rec = BenchmarkResult(
            task="deconvolution",
            split_id="synthetic_mixtures_v1",
            split_type="synthetic",
            seed=args.seed,
            model=name,
            metric_values={"per_celltype_rmse_mean": ev["mean_rmse"], "mean_correlation": ev["mean_correlation"]},
            manifest_hash=mhash,
            dataset_ref=f"panel:{panel.manifest['version']}",
            notes=f"panel_hash={panel.content_hash()[:12]}",
        )
        save_result(rec, results_dir / f"deconv_{name}_synthetic.json")

    def _stress_md(name: str) -> str:
        df = stress[name]
        lines = ["| dropped type | n affected | mean RMSE (reduced panel) |", "|---|---|---|"]
        for ct, row in df.iterrows():
            lines.append(f"| {ct} | {int(row['n_affected'])} | {row['mean_rmse_reduced_panel']:.4f} |")
        return "\n".join(lines)

    per_type = "\n".join(
        f"| {ct} | {results['nnls']['per_celltype_rmse'][ct]:.4f} "
        f"| {results['ridge_nnls']['per_celltype_rmse'][ct]:.4f} "
        f"| {results['learned_mlp']['per_celltype_rmse'][ct]:.4f} |"
        for ct in panel.cell_types
    )
    md = f"""# Cell-type deconvolution benchmark (PIX-5242)

Reference panel `{panel.manifest["version"]}` ({len(panel.sites)} sites x
{len(panel.cell_types)} cell types, hash `{panel.content_hash()[:12]}`),
versioned at `{panel_paths["manifest"]}`. Synthetic mixtures: Dirichlet
alpha=0.7, beta noise sd=0.02, {args.n_test} held-out mixtures.

## Held-out mixture accuracy

| method | mean RMSE | mean per-type correlation |
|---|---|---|
| nnls | {results["nnls"]["mean_rmse"]:.4f} | {results["nnls"]["mean_correlation"]:.3f} |
| ridge_nnls | {results["ridge_nnls"]["mean_rmse"]:.4f} | {results["ridge_nnls"]["mean_correlation"]:.3f} |
| learned_mlp | {results["learned_mlp"]["mean_rmse"]:.4f} | {results["learned_mlp"]["mean_correlation"]:.3f} |

## Per-cell-type RMSE

| cell type | nnls | ridge_nnls | learned_mlp |
|---|---|---|---|
{per_type}

## Reference-incompleteness stress (drop one cell type)

### nnls

{_stress_md("nnls")}

### ridge_nnls

{_stress_md("ridge_nnls")}

### learned_mlp

{_stress_md("learned_mlp")}

## Notes

- The panel is synthetic: real Human Cell Atlas / reference-epigenome
  panels are ops-gated downloads (`dataset_catalog.yaml`). The methods,
  evaluation, versioning, and stress-test machinery are panel-agnostic.
- `learned_mlp` trains on mixtures drawn from the same panel it
  deconvolves — appropriate for the synthetic regime; on real data it
  must be trained on mixtures from *sorted* references, not bulk.
"""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
