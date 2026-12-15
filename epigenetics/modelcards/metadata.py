"""Hand-authored model-card metadata (PIX-5245).

One entry per model *class* reported on the leaderboard. Evaluation
numbers are not stored here — ``build.py`` pulls them live from
``epigenetics/results/*.json`` so cards cannot drift from the records
they cite. ``repro_command`` must be a command that regenerates the
reported numbers; ``verification`` records how that was checked.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelCardMeta:
    """Static content of a model card; numbers come from result records."""

    slug: str
    title: str
    model_kind: str
    summary: str
    intended_use: list[str]
    out_of_scope: list[str]
    training_data: str
    failure_modes: list[str]
    fairness_privacy: str
    repro_command: str
    citations: list[str] = field(default_factory=list)
    code_ref: str = ""
    verification: str = ""


_COMMON_OOS = [
    "Clinical, diagnostic, or prognostic use of any kind",
    "Use on data from assays, genome builds, or cohorts outside those evaluated",
    "Use as a standalone measurement without the stated preprocessing",
]

_CLOCK_TRAINING = (
    "No training in this repo: published coefficient tables vendored under "
    "epigenetics/clocks/data/ (provenance in SOURCES.md). Evaluation cohorts "
    "are synthetic (age_clock_demo.py, clock_stress_demo.py); real-cohort "
    "evaluation is ops-gated."
)

_CLOCK_PRIVACY = (
    "Methylation beta values are derived from DNA and can carry ancestry and "
    "health-correlated information. Cards report aggregate metrics only; "
    "no individual-level predictions are published."
)

_STRESS_USES = [
    "Research benchmarking of methylation age prediction within evaluated cohorts",
    "Stress-test substrate for composition/batch ablations (PIX-5243)",
]

MODEL_CARDS: dict[str, ModelCardMeta] = {
    "horvath2013": ModelCardMeta(
        slug="horvath2013",
        title="Horvath 2013 pan-tissue age clock (reimplementation)",
        model_kind="Linear epigenetic age clock",
        summary="353-CpG linear predictor with Horvath's piecewise anti-transform; pan-tissue by design.",
        intended_use=_STRESS_USES,
        out_of_scope=_COMMON_OOS,
        training_data=_CLOCK_TRAINING,
        failure_modes=[
            "Batch offsets of +0.05 beta shift predictions by several years (see age_clock_demo batch-shift table)",
            "Tissue transfer degrades on cohorts unlike the synthetic training regime",
            "Assumes beta-scale input; M-value or unnormalized inputs are out of contract",
        ],
        fairness_privacy=_CLOCK_PRIVACY,
        repro_command="uv run python -m epigenetics.scripts.age_clock_demo",
        citations=["Horvath 2013, Genome Biology 14:R115"],
        code_ref="epigenetics/clocks/models.py",
        verification="age_clock_demo re-run on staging; MAE matches ageclock_horvath2013.json",
    ),
    "hannum2013": ModelCardMeta(
        slug="hannum2013",
        title="Hannum 2013 blood age clock (reimplementation)",
        model_kind="Linear epigenetic age clock",
        summary="71-marker (69 cg* + 2 legacy ch.* probes) linear blood clock.",
        intended_use=_STRESS_USES,
        out_of_scope=[*_COMMON_OOS, "Non-blood tissues: trained and validated on whole blood only"],
        training_data=_CLOCK_TRAINING,
        failure_modes=[
            "Composition-carried signal: residualising probes on cell proportions "
            "collapses predictions in the stress cohort",
            "Blood-specific; cross-tissue use is explicitly out of contract",
            "Batch-shift sensitive (see age_clock_demo)",
        ],
        fairness_privacy=_CLOCK_PRIVACY,
        repro_command="uv run python -m epigenetics.scripts.age_clock_demo",
        citations=["Hannum 2013, Molecular Cell 49:359-367"],
        code_ref="epigenetics/clocks/models.py",
        verification="age_clock_demo re-run on staging; MAE matches ageclock_hannum2013.json",
    ),
    "phenoage2018": ModelCardMeta(
        slug="phenoage2018",
        title="Levine 2018 PhenoAge clock (reimplementation)",
        model_kind="Linear epigenetic age clock",
        summary="513-CpG linear predictor outputting phenotypic age in years.",
        intended_use=[
            "Research benchmarking of phenotypic-age prediction",
            "Stress-test substrate for composition/batch ablations (PIX-5243)",
        ],
        out_of_scope=_COMMON_OOS,
        training_data=_CLOCK_TRAINING,
        failure_modes=[
            "Highest MAE of the four clocks on the synthetic cohort (~11.5y)",
            "Phenotypic-age target conflates morbidity with ageing by construction",
            "Batch-shift sensitive (see age_clock_demo)",
        ],
        fairness_privacy=_CLOCK_PRIVACY,
        repro_command="uv run python -m epigenetics.scripts.age_clock_demo",
        citations=["Levine 2018, Aging 10:573"],
        code_ref="epigenetics/clocks/models.py",
        verification="age_clock_demo re-run on staging; MAE matches ageclock_phenoage2018.json",
    ),
    "grimage2019": ModelCardMeta(
        slug="grimage2019",
        title="GrimAge-style surrogate clock (reimplementation)",
        model_kind="Linear epigenetic age clock (surrogate score)",
        summary=(
            "~1030-CpG biolearn merged DNAm surrogate with age+female covariates; "
            "outputs the GrimAge score, treated as age-equivalent for benchmarking only."
        ),
        intended_use=_STRESS_USES,
        out_of_scope=[
            *_COMMON_OOS,
            "Interpretation as a literal age in years: the score is a surrogate composite",
        ],
        training_data=_CLOCK_TRAINING,
        failure_modes=[
            "Most batch-sensitive clock: ~14y shift per +0.05 beta offset (see 07-age-clocks.md)",
            "Requires age and female covariates; missing covariates yield NaN predictions",
            "Surrogate score, not a calibrated age estimate",
        ],
        fairness_privacy=_CLOCK_PRIVACY,
        repro_command="uv run python -m epigenetics.scripts.age_clock_demo",
        citations=["Lu 2019 GrimAge via biolearn merged DNAm surrogates"],
        code_ref="epigenetics/clocks/models.py",
        verification="age_clock_demo re-run on staging; MAE matches ageclock_grimage2019.json",
    ),
    "composition_control_ridge_loco": ModelCardMeta(
        slug="composition_control_ridge_loco",
        title="Composition-only age control (ridge on NNLS proportions)",
        model_kind="Control baseline",
        summary=(
            "Ridge regression from NNLS-estimated cell-type proportions to age, "
            "evaluated leave-one-cohort-out. The bar clocks must beat, not a clock."
        ),
        intended_use=["Reported next to every clock as the composition-only control (PIX-5243 done-when)"],
        out_of_scope=[*_COMMON_OOS, "Use as an age predictor in its own right"],
        training_data=(
            "Trained per-fold on synthetic mixture proportions from epigenetics/deconv "
            "(synthetic_panel + Dirichlet mixtures); no real sorted-reference data yet "
            "(ops-gated)."
        ),
        failure_modes=[
            "Only as good as the deconvolution feeding it: NNLS proportion error propagates",
            "Leave-one-cohort-out is honest but reduces training size per fold",
            "Cannot detect age signals that act through composition itself",
        ],
        fairness_privacy=_CLOCK_PRIVACY,
        repro_command="uv run python -m epigenetics.scripts.clock_stress_demo",
        citations=["Internal control model (PIX-5243)"],
        code_ref="epigenetics/stress/controls.py",
        verification="clock_stress_demo re-run; MAE matches clockstress_composition_control_ridge_loco.json",
    ),
    "reference_ttest": ModelCardMeta(
        slug="reference_ttest",
        title="Reference DMR caller (Welch t-test + region merge)",
        model_kind="Differential methylation region caller (reference implementation)",
        summary=(
            "Per-CpG Welch t-test between conditions with region merging; the in-repo "
            "reference for the DMR benchmark, not a production caller."
        ),
        intended_use=[
            "Benchmark reference for DMR detection evaluation (PIX-5238)",
            "Development fixture for caller-interface conformance",
        ],
        out_of_scope=[
            *_COMMON_OOS,
            "Production DMR calling: unadjusted per-CpG p-values give empirical FDR ~0.94 at nominal 0.05",
        ],
        training_data="No training; deterministic test. Evaluated on synthetic truth sets (spike-in, imprinted loci).",
        failure_modes=[
            "Requires ~10x coverage to be trustworthy (see 08-dmr-detection.md)",
            "Per-CpG p-values unadjusted for multiple testing until region merge",
            "Sensitivity collapses below coverage threshold",
        ],
        fairness_privacy="Operates on beta/M-value matrices; no personal data handled by the caller itself.",
        repro_command="uv run python -m epigenetics.scripts.dmr_benchmark",
        citations=["Internal reference implementation (PIX-5238)"],
        code_ref="epigenetics/dmr/callers.py",
        verification="dmr_benchmark re-run; metrics match dmr_*.json records",
    ),
    "per_cpg_mean": ModelCardMeta(
        slug="per_cpg_mean",
        title="Per-CpG mean baseline (methylation prediction)",
        model_kind="Benchmark baseline",
        summary=(
            "Predicts each test sample's beta at a CpG as that CpG's train-set mean; "
            "the floor any real predictor must beat."
        ),
        intended_use=["Benchmark floor for methylation-imputation tasks"],
        out_of_scope=_COMMON_OOS,
        training_data="Closed-form mean over train split; no fitted parameters beyond per-CpG averages.",
        failure_modes=["Cannot predict sample-specific deviation; only valid where test CpGs were observed in train"],
        fairness_privacy="Aggregate statistics only.",
        repro_command="uv run python -m epigenetics.scripts.predict_demo  # on PR #787 branch until merged",
        citations=["Internal baseline (PIX-5236)"],
        code_ref="epigenetics/benchmark/baselines.py",
        verification="predict_demo re-run on pix-5240 branch; matches example_per_cpg_mean record",
    ),
    "sample_knn": ModelCardMeta(
        slug="sample_knn",
        title="Sample kNN baseline (methylation prediction)",
        model_kind="Benchmark baseline",
        summary=(
            "Predicts a test sample's methylation by weighted average of its k nearest train samples in beta space."
        ),
        intended_use=["Benchmark baseline for sample-level methylation similarity"],
        out_of_scope=_COMMON_OOS,
        training_data="No fitted parameters; distance-weighted neighbour average over train split.",
        failure_modes=["Degrades under batch shift: nearest neighbours can be batch-mates, not biology-mates"],
        fairness_privacy="Aggregate statistics only.",
        repro_command="uv run python -m epigenetics.scripts.predict_demo  # on PR #787 branch until merged",
        citations=["Internal baseline (PIX-5236)"],
        code_ref="epigenetics/benchmark/baselines.py",
        verification="predict_demo re-run on pix-5240 branch; matches example_sample_knn record",
    ),
    "horvath_353_example": ModelCardMeta(
        slug="horvath_353_example",
        title="Horvath 353-CpG example baseline",
        model_kind="Benchmark baseline",
        summary="Example baseline record shipped with the leaderboard harness to demonstrate result-record format.",
        intended_use=["Leaderboard format demonstration only"],
        out_of_scope=[*_COMMON_OOS, "Any predictive use"],
        training_data="Synthetic example record; not a fitted model.",
        failure_modes=["Not a real model; exists to exercise the results pipeline"],
        fairness_privacy="No data.",
        repro_command="uv run python -m epigenetics.scripts.leaderboard_report",
        citations=["Internal example (PIX-5239)"],
        code_ref="epigenetics/benchmark/results.py",
        verification="leaderboard_report regenerates leaderboard.md including this record",
    ),
    # --- Phase 3 trained models (code on open PRs #787/#788) ---
    "seq2meth_cnn": ModelCardMeta(
        slug="seq2meth_cnn",
        title="SequenceCNN: 1-2kb window -> CpG methylation baseline",
        model_kind="Convolutional neural network (sequence -> beta)",
        summary=(
            "One-hot CNN over 1-2kb windows with a per-position head gathered at "
            "the target CpG; coverage-aware masked beta loss."
        ),
        intended_use=[
            "Research baseline for sequence-to-methylation prediction (PIX-5240)",
            "Benchmark substrate for leave-chromosome-out / leave-tissue-out splits",
        ],
        out_of_scope=[
            *_COMMON_OOS,
            "Absolute beta calibration: outputs are ranking-quality, not clinically calibrated",
        ],
        training_data=(
            "Synthetic cohort only (epigenetics/predict/data.py): random sequence + "
            "planted GCGCGC motif, CpG sites, tissue offsets. Real ENCODE/IHEC "
            "training data is ops-gated; no public-methylome claims are made."
        ),
        failure_modes=[
            "Trained on synthetic motif signal; transfer to real sequence is unvalidated",
            "Per-position head sees only local window context; distal regulators invisible",
            "Masked-loss handles missing coverage but not systematic dropout bias",
        ],
        fairness_privacy="Sequence-only inputs; synthetic training data contains no personal information.",
        repro_command="uv run python -m epigenetics.scripts.predict_demo  # on PR #787 branch until merged",
        citations=["Internal model (PIX-5240)"],
        code_ref="epigenetics/predict/model.py",
        verification="predict_demo run on pix-5240 branch; results pending merge to staging",
    ),
    "seq2meth_embedding_head": ModelCardMeta(
        slug="seq2meth_embedding_head",
        title="EmbeddingHeadModel: frozen embeddings -> CpG methylation",
        model_kind="Linear/MLP head on frozen sequence embeddings",
        summary=(
            "Frozen precomputed sequence embeddings fed to a small trainable head; "
            "the embedding-based arm of the PIX-5240 baseline."
        ),
        intended_use=[
            "Research baseline comparing learned-conv vs frozen-embedding features",
            "Benchmark substrate for leave-chromosome-out / leave-tissue-out splits",
        ],
        out_of_scope=_COMMON_OOS,
        training_data=(
            "Same synthetic cohort as seq2meth_cnn (epigenetics/predict/data.py); "
            "the embedding extractor is a deterministic featurizer, not a licensed LM."
        ),
        failure_modes=[
            "Frozen embeddings cannot adapt to methylation-relevant sequence features",
            "Same synthetic-training caveat as seq2meth_cnn",
        ],
        fairness_privacy="Sequence-only inputs; synthetic training data.",
        repro_command="uv run python -m epigenetics.scripts.predict_demo  # on PR #787 branch until merged",
        citations=["Internal model (PIX-5240)"],
        code_ref="epigenetics/predict/model.py",
        verification="predict_demo run on pix-5240 branch; results pending merge to staging",
    ),
    "nnls": ModelCardMeta(
        slug="nnls",
        title="NNLS cell-type deconvolution",
        model_kind="Constrained non-negative least squares",
        summary=(
            "Per-sample NNLS of bulk beta onto a versioned cell-type reference "
            "panel, proportions normalised to the simplex."
        ),
        intended_use=[
            "Research deconvolution of bulk methylation into cell-type proportions (PIX-5242)",
            "Reference method that the learned variant and stress tests are scored against",
        ],
        out_of_scope=[
            *_COMMON_OOS,
            "Clinical cell-count estimation",
            "Tissues whose true composition is absent from the reference panel",
        ],
        training_data=(
            "No fitted parameters. Reference panel is synthetic (synthetic_panel, "
            "panel_synthetic_v1) until Human Cell Atlas / reference-epigenome "
            "panels are downloaded (ops-gated)."
        ),
        failure_modes=[
            "Reference incompleteness: dropping a cell type inflates error on affected mixtures",
            "Collinear panel signatures produce unstable proportions",
            "Assumes bulk beta is a linear mixture of panel betas; breaks under extreme cell-state shift",
        ],
        fairness_privacy="Operates on aggregate methylation matrices; proportions are compositional, not identifying.",
        repro_command="uv run python -m epigenetics.scripts.deconv_demo",
        citations=["Internal method (PIX-5242)"],
        code_ref="epigenetics/deconv/methods.py",
        verification="deconv_demo run on pix-5242 branch; NNLS mean_rmse ~0.005 on synthetic mixtures",
    ),
    "ridge_nnls": ModelCardMeta(
        slug="ridge_nnls",
        title="Regularised NNLS deconvolution (uniform prior)",
        model_kind="Augmented NNLS with L2 shrinkage toward uniform proportions",
        summary=(
            "NNLS on the augmented system [X; sqrt(lam) I] with a uniform-prior "
            "pseudo-observation; stabilises estimates under incomplete references."
        ),
        intended_use=[
            "Research deconvolution when the reference panel is suspected incomplete",
            "Comparison arm against plain NNLS in the deconvolution benchmark",
        ],
        out_of_scope=_COMMON_OOS,
        training_data="Same panel provenance as nnls; lam=0.05 default, recorded per run.",
        failure_modes=[
            "Shrinkage toward uniform biases proportions toward 1/K when the reference is uninformative",
            "Same reference-incompleteness caveat as NNLS",
        ],
        fairness_privacy="Aggregate methylation matrices only.",
        repro_command="uv run python -m epigenetics.scripts.deconv_demo",
        citations=["Internal method (PIX-5242)"],
        code_ref="epigenetics/deconv/methods.py",
        verification="deconv_demo run on pix-5242 branch",
    ),
    "learned_mlp": ModelCardMeta(
        slug="learned_mlp",
        title="Learned MLP deconvolver (DeconvMLP)",
        model_kind="Neural network (bulk beta -> proportions)",
        summary=(
            "Small MLP trained on Dirichlet synthetic mixtures drawn from the "
            "reference panel; softmax outputs on the simplex."
        ),
        intended_use=[
            "Research comparison arm: learned vs algebraic deconvolution",
            "Development fixture until sorted-reference training data is available",
        ],
        out_of_scope=[
            *_COMMON_OOS,
            "Deployment: trained on mixtures simulated from the same panel it "
            "deconvolves - circular on real data unless retrained on sorted references",
        ],
        training_data=(
            "Synthetic mixtures only (make_mixtures, Dirichlet alpha=1.0, beta "
            "noise 0.02). On real data it must be trained on mixtures from "
            "sorted references, not bulk."
        ),
        failure_modes=[
            "Circularity: learns the panel's effective markers, so panel errors are learned, not corrected",
            "Worse RMSE than NNLS on low-noise synthetic mixtures",
            "NaN sites are mean-imputed; heavy dropout degrades silently",
        ],
        fairness_privacy="Aggregate methylation matrices only.",
        repro_command="uv run python -m epigenetics.scripts.deconv_demo",
        citations=["Internal model (PIX-5242)"],
        code_ref="epigenetics/deconv/learned.py",
        verification="deconv_demo run on pix-5242 branch; learned_mlp mean_rmse ~0.019",
    ),
}
