"""Paired human/mouse synthetic cohort for cross-species transfer.

Each "region" is one CpG-centered locus of ``region_span`` bp on a
synthetic chromosome. An ancestral sequence is generated once, then
human and mouse copies are produced by independent substitution
mutagenesis plus a class-dependent motif-retention step: regulatory
motifs in promoters/enhancers are mostly preserved in mouse, while
imprinted and repeat-associated loci lose most of theirs. That mirrors
the real expectation that sequence->methylation couplings are
comparatively conserved in promoters and erode first in imprinted DMRs
and repeats — so zero-shot transfer should degrade exactly there.

Coordinates are 1:1 between species (no indels) so orthology is
exercised through ``xspecies.orthology`` chain mapping rather than
sequence realignment; real hg38<->mm10 chains are ops-gated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from epigenetics.predict.windows import WindowItem, window_coordinates
from epigenetics.xspecies.regions import (
    REGION_CLASSES,
    REGION_DISTAL,
    REGION_ENHANCER,
    REGION_IMPRINTED,
    REGION_PROMOTER,
    REGION_REPEAT,
    RegionAttributes,
    classify_region,
)

BASES = "ACGT"

# per-class logit shifts and mouse motif retention — the knobs that
# make transfer class-dependent rather than uniform
DEFAULT_CLASS_SHIFTS = {
    REGION_PROMOTER: 0.3,
    REGION_ENHANCER: 0.0,
    REGION_IMPRINTED: -0.4,
    REGION_REPEAT: -0.8,
    REGION_DISTAL: 0.1,
}
DEFAULT_MOTIF_RETENTION = {
    REGION_PROMOTER: 0.9,
    REGION_ENHANCER: 0.7,
    REGION_IMPRINTED: 0.35,
    REGION_REPEAT: 0.25,
    REGION_DISTAL: 0.8,
}


@dataclass(frozen=True)
class CrossSpeciesConfig:
    n_chromosomes: int = 3
    regions_per_chrom: int = 40
    region_span: int = 1200
    spacing: int = 2000
    chrom_margin: int = 1500
    window_bp: int = 1000
    divergence: float = 0.12  # per-base substitution rate, each species
    motif: str = "GCGCGC"
    motifs_per_region: float = 5.0
    seq_effect: float = 1.2
    motif_weight: float = 0.8
    tissue_effect: float = 0.6
    noise_sd: float = 0.15
    unmapped_fraction: float = 0.10  # share of regions inside chain gaps
    unreliable_fraction: float = 0.10  # share inside internal chain gaps
    n_samples: int = 4
    class_shifts: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CLASS_SHIFTS))
    motif_retention: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_MOTIF_RETENTION))
    seed: int = 0


@dataclass
class SpeciesCohort:
    """One species' half of the paired cohort."""

    species: str
    chroms: dict[str, str]
    cpg_table: pd.DataFrame
    beta: pd.DataFrame  # cpg_id x sample_id
    samples: pd.DataFrame

    def window_items(
        self,
        region_idx: np.ndarray | None = None,
        sample_ids: list[str] | None = None,
        *,
        window_bp: int,
    ) -> tuple[list[WindowItem], np.ndarray]:
        """WindowItems for (region, sample) pairs plus parallel region indices."""
        sids = list(self.samples["sample_id"]) if sample_ids is None else sample_ids
        idx = np.arange(len(self.cpg_table)) if region_idx is None else np.asarray(region_idx)
        items: list[WindowItem] = []
        item_regions: list[int] = []
        for i in idx:
            row = self.cpg_table.iloc[int(i)]
            chrom, pos = row["chromosome"], int(row["position"])
            seq = self.chroms[chrom]
            start, end = window_coordinates(pos, window_bp=window_bp, bounds=(0, len(seq)))
            if end - start != window_bp:
                continue
            win = seq[start:end]
            for sid in sids:
                items.append(
                    WindowItem(
                        chrom=chrom,
                        cpg_offset=pos,
                        window_start=start,
                        seq=win,
                        cpg_index=pos - start,
                        target=float(self.beta.iloc[int(i)][sid]),
                        weight=1.0,
                    )
                )
                item_regions.append(int(i))
        return items, np.asarray(item_regions, dtype=np.int64)


@dataclass
class CrossSpeciesCohort:
    config: CrossSpeciesConfig
    human: SpeciesCohort
    mouse: SpeciesCohort
    region_table: pd.DataFrame  # shared ortholog registry, one row per region
    chain_texts: dict[str, str] = field(default_factory=dict)  # direction -> .chain text

    @classmethod
    def generate(cls, config: CrossSpeciesConfig | None = None) -> CrossSpeciesCohort:
        cfg = config or CrossSpeciesConfig()
        rng = np.random.default_rng(cfg.seed)

        intended = _assign_classes(cfg, rng)
        region_rows: list[dict] = []
        human_chroms: dict[str, str] = {}
        mouse_chroms: dict[str, str] = {}
        chrom_chains: list[tuple[str, str, list[_ChainSpec], int]] = []

        for c in range(cfg.n_chromosomes):
            h_name, m_name = f"chrH{c}", f"chrM{c}"
            h_seq, m_seq, rows, chain_specs, chrom_len = _build_chromosome(c, cfg, intended[c], rng)
            human_chroms[h_name] = h_seq
            mouse_chroms[m_name] = m_seq
            region_rows.extend(rows)
            chrom_chains.append((h_name, m_name, chain_specs, chrom_len))

        region_table = pd.DataFrame(region_rows)
        human, mouse = _species_cohorts(region_table, cfg, rng, human_chroms, mouse_chroms)
        chain_texts = {
            "human_to_mouse": _chain_file(chrom_chains, "h", "m"),
            "mouse_to_human": _chain_file(chrom_chains, "m", "h"),
        }
        return cls(
            config=cfg,
            human=human,
            mouse=mouse,
            region_table=region_table,
            chain_texts=chain_texts,
        )


def _assign_classes(cfg: CrossSpeciesConfig, rng: np.random.Generator) -> list[list[str]]:
    """Round-robin intended classes per chromosome, shuffled."""
    per_chrom = []
    for _ in range(cfg.n_chromosomes):
        reps = list((REGION_CLASSES * (cfg.regions_per_chrom // len(REGION_CLASSES) + 1))[: cfg.regions_per_chrom])
        rng.shuffle(reps)
        per_chrom.append(reps)
    return per_chrom


def _mutate(seq: str, rate: float, rng: np.random.Generator) -> str:
    """Substitution-only mutagenesis; length preserved."""
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8).copy()
    mask = rng.random(len(arr)) < rate
    choices = np.frombuffer(BASES.encode("ascii"), dtype=np.uint8)
    arr[mask] = choices[rng.integers(0, 4, size=int(mask.sum()))]
    return arr.tobytes().decode("ascii")


def _region_sequence(rng: np.random.Generator, cfg: CrossSpeciesConfig, region_class: str) -> tuple[str, list[int]]:
    """Ancestral region sequence + planted motif start positions."""
    if region_class == REGION_REPEAT:
        unit_len = int(rng.choice([2, 3, 4]))
        unit = "".join(rng.choice(list(BASES)) for _ in range(unit_len))
        seq = (unit * (cfg.region_span // unit_len + 1))[: cfg.region_span]
        arr = list(seq)
        for _ in range(int(0.05 * cfg.region_span)):
            arr[int(rng.integers(0, cfg.region_span))] = rng.choice(list(BASES))
        return "".join(arr), []

    arr = [rng.choice(list(BASES)) for _ in range(cfg.region_span)]
    motif_len = len(cfg.motif)
    pos = []
    for _ in range(int(rng.poisson(cfg.motifs_per_region))):
        start = int(rng.integers(0, cfg.region_span - motif_len))
        arr[start : start + motif_len] = list(cfg.motif)
        pos.append(start)
    return "".join(arr), pos


def _destroy_motifs(
    seq: str,
    motif_positions: list[int],
    motif: str,
    retention: float,
    rng: np.random.Generator,
) -> str:
    """Scramble motif copies that fail the retention draw (cis divergence)."""
    arr = list(seq)
    motif_len = len(motif)
    for start in motif_positions:
        if rng.random() > retention:
            for j in range(motif_len):
                arr[start + j] = rng.choice(list(BASES))
    return "".join(arr)


def _plant_cpg(seq: str, pos: int) -> str:
    """Force a CpG at ``pos`` so the registered site is methylatable."""
    return seq[:pos] + "CG" + seq[pos + 2 :]


def _unreliable_gaps(
    region_spans: list[tuple[int, int]],
    cfg: CrossSpeciesConfig,
    n: int,
    covered_from: int,
) -> list[tuple[int, int]]:
    """One sub-window-sized alignment gap per ``unreliable_fraction`` share."""
    n_gaps = round(cfg.unreliable_fraction * n)
    covered = list(range(covered_from, n))
    stride = max(1, len(covered) // n_gaps) if n_gaps else 0
    gaps: list[tuple[int, int]] = []
    if not n_gaps:
        return gaps
    for r in covered[::stride][:n_gaps]:
        gap_start = region_spans[r][0] + cfg.region_span // 4
        gap_end = min(gap_start + cfg.window_bp, region_spans[r][1] + cfg.spacing)
        if gaps and gap_start - cfg.window_bp <= gaps[-1][1]:
            continue
        gaps.append((gap_start, gap_end))
    return gaps


def _chain_specs(
    gaps: list[tuple[int, int]],
    cfg: CrossSpeciesConfig,
    chrom_len: int,
    unmapped_band: tuple[int, int],
) -> list[_ChainSpec]:
    """Chain coverage: the unmapped band dropped, each internal gap skipped.

    A gapped chain starts a window before its gap so the window that
    straddles it stays inside one chain (partial coverage -> "unreliable")
    instead of falling between two chains (dropped -> "unmapped").
    """
    specs = [_ChainSpec(0, unmapped_band[0])]
    cursor = unmapped_band[1]
    for i, (gap_start, gap_end) in enumerate(gaps):
        start = max(cursor, gap_start - cfg.window_bp)
        if start > cursor:
            specs.append(_ChainSpec(cursor, start))
        next_start = max(gap_start + 1, gaps[i + 1][0] - cfg.window_bp) if i + 1 < len(gaps) else chrom_len
        specs.append(_ChainSpec(start, next_start, gap_start=gap_start, gap_end=gap_end))
        cursor = next_start
    if cursor < chrom_len:
        specs.append(_ChainSpec(cursor, chrom_len))
    return specs


def _repeat_fraction(seq: str) -> float:
    """Low-complexity score: best period-1..4 self-match fraction.

    Random sequence scores ~0.25 (chance base match); a repeated
    1-4 bp unit with sequencing-level noise scores ~0.6+.
    """
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    best = 0.0
    for period in (1, 2, 3, 4):
        if len(arr) <= period:
            continue
        frac = float(np.mean(arr[:-period] == arr[period:]))
        best = max(best, frac)
    return best


def _attributes_for_class(rng: np.random.Generator, region_class: str) -> dict:
    """Sample the per-CpG attributes that should classify as ``region_class``."""
    if region_class == REGION_IMPRINTED:
        return {"tss_distance": int(rng.integers(10_000, 80_000)), "is_imprinted": True}
    if region_class == REGION_REPEAT:
        return {"tss_distance": int(rng.integers(20_000, 120_000))}
    if region_class == REGION_PROMOTER:
        return {"tss_distance": int(rng.integers(0, 1500))}
    if region_class == REGION_ENHANCER:
        return {
            "tss_distance": int(rng.integers(5000, 90_000)),
            "is_enhancer": True,
        }
    return {"tss_distance": int(rng.integers(110_000, 160_000))}


def _window_features(seq: str, cpg_pos: int, window_bp: int, motif: str) -> tuple[int, float, int]:
    half = window_bp // 2
    start = max(cpg_pos - half, 0)
    end = min(cpg_pos + half + (window_bp % 2), len(seq))
    win = seq[start:end]
    return (
        win.count("CG"),
        (win.count("G") + win.count("C")) / max(len(win), 1),
        win.count(motif),
    )


@dataclass(frozen=True)
class _ChainSpec:
    """One chain's coverage: query interval plus optional internal gap."""

    q_start: int
    q_end: int
    gap_start: int | None = None
    gap_end: int | None = None


def _build_chromosome(
    chrom_idx: int,
    cfg: CrossSpeciesConfig,
    classes: list[str],
    rng: np.random.Generator,
) -> tuple[str, str, list[dict], list[_ChainSpec], int]:
    """Build one chromosome pair; returns seqs, region rows, chain specs, length."""
    n = cfg.regions_per_chrom
    unmapped_lo = int(n * (0.5 - cfg.unmapped_fraction / 2))
    unmapped_hi = int(n * (0.5 + cfg.unmapped_fraction / 2))

    h_parts: list[str] = []
    m_parts: list[str] = []
    rows: list[dict] = []
    region_spans: list[tuple[int, int]] = []

    margin = "".join(rng.choice(list(BASES)) for _ in range(cfg.chrom_margin))
    h_parts.append(margin)
    m_parts.append(margin)
    cursor = cfg.chrom_margin

    for r, intended_class in enumerate(classes):
        attrs = _attributes_for_class(rng, intended_class)
        anc, motif_pos = _region_sequence(rng, cfg, intended_class)
        human_reg = _mutate(anc, cfg.divergence, rng)
        mouse_reg = _destroy_motifs(
            _mutate(anc, cfg.divergence, rng),
            motif_pos,
            cfg.motif,
            cfg.motif_retention.get(intended_class, 0.5),
            rng,
        )
        mid = cfg.region_span // 2
        human_reg = _plant_cpg(human_reg, mid)
        mouse_reg = _plant_cpg(mouse_reg, mid)
        rep_frac = _repeat_fraction(human_reg)
        region_class = classify_region(
            RegionAttributes(
                tss_distance=attrs["tss_distance"],
                is_imprinted=attrs.get("is_imprinted", False),
                is_enhancer=attrs.get("is_enhancer", False),
                repeat_fraction=rep_frac,
            )
        )
        start, end = cursor, cursor + cfg.region_span
        h_parts.append(human_reg)
        m_parts.append(mouse_reg)
        region_spans.append((start, end))
        rows.append(
            {
                "region_id": f"chr{chrom_idx}_r{r}",
                "chromosome_h": f"chrH{chrom_idx}",
                "chromosome_m": f"chrM{chrom_idx}",
                "h_start": start,
                "h_end": end,
                "m_start": start,
                "m_end": end,
                "cpg_pos": start + cfg.region_span // 2,
                "region_class": region_class,
                "intended_class": intended_class,
                "tss_distance": attrs["tss_distance"],
                "is_imprinted": attrs.get("is_imprinted", False),
                "is_enhancer": attrs.get("is_enhancer", False),
                "repeat_fraction": rep_frac,
                "unmapped_band": unmapped_lo <= r < unmapped_hi,
                "unreliable_band": False,  # set post-loop once gap coords known
            }
        )
        gap_len = cfg.spacing - cfg.region_span
        gap = "".join(rng.choice(list(BASES)) for _ in range(gap_len))
        h_parts.append(gap)
        m_parts.append(gap)
        cursor = end + gap_len

    tail = "".join(rng.choice(list(BASES)) for _ in range(cfg.chrom_margin))
    h_parts.append(tail)
    m_parts.append(tail)
    chrom_len = cursor + cfg.chrom_margin

    # Unreliable zones: one sub-window-sized alignment gap per share of
    # the covered regions, so ``cfg.unreliable_fraction`` sets how many
    # windows straddle a gap instead of the full drop of the unmapped band.
    half = cfg.window_bp // 2
    gaps = _unreliable_gaps(region_spans, cfg, n, unmapped_hi)
    for row in rows:
        pos = int(row["cpg_pos"])
        row["unreliable_band"] = any((pos - half) < gap_end and (pos + half) > gap_start for gap_start, gap_end in gaps)
    specs = _chain_specs(
        gaps,
        cfg,
        chrom_len,
        (region_spans[unmapped_lo][0], region_spans[unmapped_hi - 1][1]),
    )
    return "".join(h_parts), "".join(m_parts), rows, specs, chrom_len


def _chain_record(q_name: str, t_name: str, spec: _ChainSpec, chrom_len: int, chain_id: int) -> str:
    """Render one .chain record (identity coords, optional internal gap).

    The gap is skipped on both axes (``dt``/``dq``): it models a stretch
    with no reliable alignment while both genomes keep their sequence,
    which is what the coverage-based ``unreliable`` call in
    ``xspecies.orthology`` detects.
    """
    if spec.gap_start is None:
        size = spec.q_end - spec.q_start
        header = (
            f"chain 1000 {t_name} {chrom_len} + {spec.q_start} {spec.q_end} "
            f"{q_name} {chrom_len} + {spec.q_start} {spec.q_end} {chain_id}"
        )
        return f"{header}\n{size}\n"
    s1 = spec.gap_start - spec.q_start
    gap = spec.gap_end - spec.gap_start
    s2 = spec.q_end - spec.gap_end
    # The pair is 1:1 (no indels), so the unaligned stretch is skipped on
    # both axes: a dq-only gap would shift every downstream target
    # coordinate back by ``gap`` while the region registry keeps identity
    # coordinates, and a lifted window would no longer round-trip.
    header = (
        f"chain 1000 {t_name} {chrom_len} + {spec.q_start} {spec.q_end} "
        f"{q_name} {chrom_len} + {spec.q_start} {spec.q_end} {chain_id}"
    )
    return f"{header}\n{s1} {gap} {gap}\n{s2}\n"


def _chain_file(chrom_chains: list[tuple[str, str, list[_ChainSpec], int]], q_side: str, t_side: str) -> str:
    """Render a full .chain file for one lift direction."""
    records = []
    chain_id = 1
    for h_name, m_name, specs, chrom_len in chrom_chains:
        names = {"h": h_name, "m": m_name}
        q_name, t_name = names[q_side], names[t_side]
        for spec in specs:
            records.append(_chain_record(q_name, t_name, spec, chrom_len, chain_id))
            chain_id += 1
    return "\n".join(records) + "\n"


def _species_cohorts(
    region_table: pd.DataFrame,
    cfg: CrossSpeciesConfig,
    rng: np.random.Generator,
    human_chroms: dict[str, str],
    mouse_chroms: dict[str, str],
) -> tuple[SpeciesCohort, SpeciesCohort]:
    """Compute per-species beta matrices and sample tables."""
    out = []
    for species, chroms, suffix in (
        ("human", human_chroms, "h"),
        ("mouse", mouse_chroms, "m"),
    ):
        cpg_rows = []
        score_vals = np.zeros(len(region_table))
        for i, row in region_table.iterrows():
            chrom = row[f"chromosome_{suffix}"]
            pos = int(row["cpg_pos"])
            seq = chroms[chrom]
            local_cpg, gc, motifs = _window_features(seq, pos, cfg.window_bp, cfg.motif)
            score_vals[i] = 0.02 * local_cpg + 0.8 * gc + cfg.motif_weight * motifs
            cpg_rows.append(
                {
                    "cpg_id": row["region_id"],
                    "chromosome": chrom,
                    "position": pos,
                    "region_class": row["region_class"],
                }
            )
        score_vals = score_vals - score_vals.mean()
        tissue_offsets = {f"tissue_{t}": float(rng.uniform(-1, 1)) * cfg.tissue_effect for t in range(2)}
        samples = pd.DataFrame(
            [
                {
                    "sample_id": f"{species}_rep{r}",
                    "tissue": f"tissue_{r % 2}",
                    "donor": f"{species}_donor{r // 2}",
                }
                for r in range(cfg.n_samples)
            ]
        )
        beta = np.zeros((len(region_table), cfg.n_samples))
        class_shifts = np.array([cfg.class_shifts.get(cls, 0.0) for cls in region_table["region_class"]])
        for j, s in enumerate(samples.itertuples()):
            logits = (
                cfg.seq_effect * score_vals
                + class_shifts
                + tissue_offsets[s.tissue]
                + rng.normal(0, cfg.noise_sd, size=len(region_table))
            )
            beta[:, j] = 1.0 / (1.0 + np.exp(-logits))
        out.append(
            SpeciesCohort(
                species=species,
                chroms=chroms,
                cpg_table=pd.DataFrame(cpg_rows),
                beta=pd.DataFrame(
                    beta,
                    index=[r["cpg_id"] for r in cpg_rows],
                    columns=samples["sample_id"],
                ),
                samples=samples,
            )
        )
    return out[0], out[1]
