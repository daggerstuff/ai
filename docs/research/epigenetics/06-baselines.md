# Classical baselines (PIX-5236)

> Implementations: `epigenetics/benchmark/baselines.py`.
> Scored with the metrics in `epigenetics/benchmark/metrics.py` against
> the task suite in `task_suite.yaml`.

A Phase 3 model that cannot beat these baselines has learned nothing.
Every baseline is deterministic given its inputs; results are recorded
with the split manifest (`split_id`) that produced them.

## The bar, per task

| Task | Baselines that apply | The real bar for Phase 3 |
|---|---|---|
| methylation_prediction | per_cpg_mean, feature_ridge, sample_knn | **feature_ridge** on sequence features — if a linear model on CpG density/GC/TSS-distance/repeat context matches the neural model, the model added nothing |
| imputation | sample_knn, per_cpg_mean | **sample_knn** — methylation is strongly sample-structured; a model must beat borrowing from methylation-similar samples |
| deconvolution | per_celltype reference means (implemented downstream with PIX-5238/5239 harness) | reference-profile matching — proportions recovered by correlation to pure references |
| age_prediction | per-cohort mean age, ridge on clock CpGs | **ridge on the 353/71 clock CpGs** — the published clocks ARE linear models; beating them requires nonlinear age signal |
| dmr_detection | per-group mean difference + rank-sum | a t-test-style mean-difference caller — any fancy caller must beat the trivial effect-size ranking |
| architecture/insulation | distance_decay | **distance_decay** — polymer physics alone produces most contact-vs-distance signal; the bar is beating exponential decay, not beating zero |

## Baseline inventory

- `global_mean` — scalar training mean; sanity floor, never the bar.
- `per_cpg_mean` — per-feature training mean broadcast to held-out
  samples; the "no sample information" floor.
- `sample_knn` — kNN in methylation space over shared observed CpGs;
  captures cell-type/donor structure with zero sequence model.
- `feature_ridge` — multi-output ridge, site features → beta profile;
  the classical sequence→methylation bar.
- `distance_decay` — exponential decay fit for architecture tasks.

## Honest notes

- `sample_knn` requires partially observed query samples — it is the
  right baseline for imputation and sample-level prediction, not for
  de-novo site prediction (use `feature_ridge` there).
- `feature_ridge` predicts the *training-cohort* beta profile per site;
  cross-cohort generalization is exactly what leave-cohort-out splits
  (PIX-5235) are for.
- Results land in the leaderboard (PIX-5239) with `split_id`
  provenance; until then, scores are reproducible via
  `uv run pytest epigenetics/tests/test_baselines.py`.
