"""Synthetic sequence->methylation cohort for development and tests.

Real ENCODE/IHEC reference epigenomes are an ops-gated download (see
``docs/research/epigenetics/dataset_catalog.yaml``). This generator
produces a small cohort with the properties the benchmark cares about:

- beta is driven by *local sequence context* (GC/CpG density, a
  methylation-associated motif) so a sequence model has signal to find;
- beta also carries *tissue offsets* and per-sample noise so cell-type
  identity is a real competing explanation the report must separate;
- coverage weights let the loss masking path be exercised.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from epigenetics.predict.windows import WindowItem, window_coordinates

BASES = "ACGT"


@dataclass(frozen=True)
class SyntheticCohortConfig:
    n_chromosomes: int = 8
    chrom_length: int = 200_000
    cpg_spacing: int = 500  # mean spacing -> ~400 CpGs/chromosome
    window_bp: int = 2000
    n_tissues: int = 3
    samples_per_tissue: int = 4
    motif: str = "GCGCGC"  # methylation-associated motif planted in sequence
    motif_count_per_chrom: float = 8.0  # expected planted motifs per chromosome
    sequence_effect: float = 1.5  # logit-scale pull of sequence on beta
    motif_weight: float = 0.8  # score contribution per motif occurrence
    tissue_effect: float = 0.8  # logit-scale tissue offsets
    noise_sd: float = 0.15
    seed: int = 0


@dataclass
class SyntheticCohort:
    """Generated genome + beta matrix + sample metadata."""

    config: SyntheticCohortConfig
    chromosomes: dict[str, str] = field(default_factory=dict)
    tissue_offsets: dict[str, float] = field(default_factory=dict)
    cpg_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    beta: pd.DataFrame = field(default_factory=pd.DataFrame)  # cpg_id x sample_id
    samples: pd.DataFrame = field(default_factory=pd.DataFrame)
    motif_positions: dict[tuple[str, int], int] = field(default_factory=dict)  # (chrom, offset) -> count in window

    @classmethod
    def generate(cls, config: SyntheticCohortConfig | None = None) -> SyntheticCohort:
        cfg = config or SyntheticCohortConfig()
        rng = np.random.default_rng(cfg.seed)
        cohort = cls(config=cfg)
        chrom_names = [f"chr{i + 1}" for i in range(cfg.n_chromosomes)]

        cpg_rows = []
        seq_score = {}  # (chrom, offset) -> sequence logit contribution
        motif_count = {}
        for chrom in chrom_names:
            seq, rows, scores, counts = _scan_chromosome(chrom, cfg, rng)
            cohort.chromosomes[chrom] = seq
            cpg_rows.extend(rows)
            seq_score.update(scores)
            motif_count.update(counts)

        cohort.cpg_table = pd.DataFrame(cpg_rows)
        cohort.motif_positions = motif_count
        # center sequence scores so the sequence term has mean zero and
        # beta stays in the dynamic range of the assay rather than
        # saturating at 0/1
        score_mean = float(np.mean(list(seq_score.values()))) if seq_score else 0.0
        seq_score = {k: v - score_mean for k, v in seq_score.items()}

        # samples: tissue x replicate
        tissues = [f"tissue_{i}" for i in range(cfg.n_tissues)]
        sample_rows = []
        tissue_offset = {t: float(rng.uniform(-1, 1)) * cfg.tissue_effect for t in tissues}
        cohort.tissue_offsets = tissue_offset
        sid = 0
        for t in tissues:
            for rep in range(cfg.samples_per_tissue):
                sample_rows.append(
                    {
                        "sample_id": f"{t}_rep{rep}",
                        "tissue": t,
                        "donor": f"donor_{sid // cfg.samples_per_tissue}",
                        "batch": f"batch_{rep % 2}",
                    }
                )
                sid += 1
        cohort.samples = pd.DataFrame(sample_rows)

        # beta matrix: cpg x sample
        n_cpg = len(cohort.cpg_table)
        n_samp = len(cohort.samples)
        beta = np.zeros((n_cpg, n_samp), dtype=np.float64)
        keys = [(r.chromosome, int(r.position)) for r in cohort.cpg_table.itertuples()]
        for j, s in enumerate(cohort.samples.itertuples()):
            toff = tissue_offset[s.tissue]
            boff = 0.1 * (1 if s.batch == "batch_1" else -1)
            for i, key in enumerate(keys):
                logit = cfg.sequence_effect * seq_score[key] + toff + boff + rng.normal(0, cfg.noise_sd)
                beta[i, j] = 1.0 / (1.0 + np.exp(-logit))
        cohort.beta = pd.DataFrame(beta, index=cohort.cpg_table["cpg_id"], columns=cohort.samples["sample_id"])
        return cohort

    def window_item(self, cpg_idx: int, sample_id: str, *, coverage: float = 30.0) -> WindowItem:
        """Build the WindowItem for one (CpG, sample) observation."""
        row = self.cpg_table.iloc[cpg_idx]
        chrom, pos = row["chromosome"], int(row["position"])
        seq = self.chromosomes[chrom]
        start, end = window_coordinates(pos, window_bp=self.config.window_bp, bounds=(0, len(seq)))
        win = seq[start:end]
        cpg_index = pos - start
        beta_val = float(self.beta.iloc[cpg_idx][sample_id])
        weight = min(1.0, coverage / 30.0) if coverage > 0 else 0.0
        return WindowItem(
            chrom=chrom,
            cpg_offset=pos,
            window_start=start,
            seq=win,
            cpg_index=cpg_index,
            target=beta_val,
            weight=weight,
        )

    def items_for(
        self,
        *,
        cpg_mask: np.ndarray | None = None,
        sample_ids: list[str] | None = None,
        coverage: float = 30.0,
    ) -> list[WindowItem]:
        """All (CpG, sample) observations under the given masks."""
        sids = sample_ids or list(self.samples["sample_id"])
        mask = np.ones(len(self.cpg_table), dtype=bool) if cpg_mask is None else np.asarray(cpg_mask, dtype=bool)
        items = []
        cpg_idx = np.flatnonzero(mask)
        for i in cpg_idx:
            for sid in sids:
                items.append(self.window_item(int(i), sid, coverage=coverage))
        return items


def _scan_chromosome(
    chrom: str, cfg: SyntheticCohortConfig, rng: np.random.Generator
) -> tuple[str, list[dict], dict[tuple[str, int], float], dict[tuple[str, int], int]]:
    """Build one chromosome: random sequence + planted motifs + CpG sites.

    Returns (sequence, cpg_table_rows, seq_score_by_key, motif_count_by_key).
    """
    arr = rng.choice(list(BASES), size=cfg.chrom_length)
    motif_len = len(cfg.motif)
    p = cfg.motif_count_per_chrom / cfg.chrom_length
    for pos in range(cfg.chrom_length - motif_len):
        if rng.random() < p:
            arr[pos : pos + motif_len] = list(cfg.motif)

    pos = int(rng.integers(0, cfg.cpg_spacing))
    cpg_positions = []
    while pos < cfg.chrom_length - cfg.window_bp // 2 - 1:
        arr[pos] = "C"
        arr[pos + 1] = "G"
        cpg_positions.append(pos)
        pos += int(rng.integers(cfg.cpg_spacing // 2, cfg.cpg_spacing * 3 // 2))
    seq = "".join(arr)

    rows, scores, counts = [], {}, {}
    for pos in cpg_positions:
        start, end = window_coordinates(pos, window_bp=cfg.window_bp, bounds=(0, cfg.chrom_length))
        if end - start != cfg.window_bp:
            continue
        win = seq[start:end]
        local_cpg = win.count("CG")
        gc = (win.count("G") + win.count("C")) / len(win)
        motifs = win.count(cfg.motif)
        counts[(chrom, pos)] = motifs
        scores[(chrom, pos)] = 0.02 * local_cpg + 0.8 * gc + cfg.motif_weight * motifs
        rows.append(
            {
                "cpg_id": f"{chrom}:{pos}",
                "chromosome": chrom,
                "position": pos,
                "local_cpg_count": local_cpg,
                "gc_content": gc,
                "motif_count": motifs,
                "density_class": _density_class(local_cpg),
                "tss_distance": int(rng.integers(0, 50_000)),
            }
        )
    return seq, rows, scores, counts


_ISLAND_MIN_CPG = 12
_SHORE_MIN_CPG = 7
_SHELF_MIN_CPG = 3


def _density_class(local_cpg_count: int) -> str:
    """CpG density class from local window CpG count (island/shore/shelf/open_sea analogue)."""
    if local_cpg_count >= _ISLAND_MIN_CPG:
        return "island"
    if local_cpg_count >= _SHORE_MIN_CPG:
        return "shore"
    if local_cpg_count >= _SHELF_MIN_CPG:
        return "shelf"
    return "open_sea"
