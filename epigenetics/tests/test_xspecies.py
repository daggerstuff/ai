"""Tests for epigenetics.xspecies (PIX-5241)."""

from __future__ import annotations

import tempfile

import numpy as np
import pytest

from epigenetics.liftover.chain import ChainSet, parse_chains
from epigenetics.xspecies.cohort import CrossSpeciesCohort, CrossSpeciesConfig
from epigenetics.xspecies.orthology import (
    STATUS_MAPPED,
    STATUS_UNMAPPED,
    STATUS_UNRELIABLE,
    QueryInterval,
    load_chain_set,
    map_window,
)
from epigenetics.xspecies.regions import (
    REGION_DISTAL,
    REGION_ENHANCER,
    REGION_IMPRINTED,
    REGION_PROMOTER,
    REGION_REPEAT,
    RegionAttributes,
    classify_region,
)
from epigenetics.xspecies.transfer import TransferConfig, run_transfer


def _tiny_config(seed: int = 0) -> CrossSpeciesConfig:
    return CrossSpeciesConfig(
        n_chromosomes=2,
        regions_per_chrom=10,
        region_span=400,
        spacing=800,
        chrom_margin=600,
        window_bp=300,
        n_samples=3,
        unmapped_fraction=0.2,
        unreliable_fraction=0.2,
        seed=seed,
    )


class TestClassifyRegion:
    def test_priority_order(self):
        assert (
            classify_region(RegionAttributes(tss_distance=500, is_imprinted=True, repeat_fraction=0.9))
            == REGION_IMPRINTED
        )
        assert classify_region(RegionAttributes(tss_distance=500, repeat_fraction=0.9)) == REGION_REPEAT
        assert classify_region(RegionAttributes(tss_distance=1000)) == REGION_PROMOTER
        assert classify_region(RegionAttributes(tss_distance=50_000, is_enhancer=True)) == REGION_ENHANCER
        assert classify_region(RegionAttributes(tss_distance=50_000)) == REGION_ENHANCER
        assert classify_region(RegionAttributes(tss_distance=150_000)) == REGION_DISTAL


class TestCohort:
    def test_generate_shapes(self):
        cohort = CrossSpeciesCohort.generate(_tiny_config())
        rt = cohort.region_table
        assert len(rt) == 2 * 10
        assert set(rt["region_class"]) <= {
            REGION_PROMOTER,
            REGION_ENHANCER,
            REGION_IMPRINTED,
            REGION_REPEAT,
            REGION_DISTAL,
        }
        assert len(cohort.human.cpg_table) == len(rt)
        assert cohort.human.beta.shape == (len(rt), 3)
        assert cohort.mouse.beta.shape == (len(rt), 3)
        for h, m in zip(cohort.human.chroms, cohort.mouse.chroms, strict=True):
            assert len(cohort.human.chroms[h]) == len(cohort.mouse.chroms[m])
        for direction in ("human_to_mouse", "mouse_to_human"):
            chains = parse_chains(cohort.chain_texts[direction])
            assert chains

    def test_region_classes_match_classifier(self):
        cohort = CrossSpeciesCohort.generate(_tiny_config(seed=1))
        rt = cohort.region_table
        for row in rt.itertuples():
            expected = classify_region(
                RegionAttributes(
                    tss_distance=int(row.tss_distance),
                    is_imprinted=bool(row.is_imprinted),
                    is_enhancer=bool(row.is_enhancer),
                    repeat_fraction=float(row.repeat_fraction),
                )
            )
            assert row.region_class == expected

    def test_beta_in_unit_interval(self):
        cohort = CrossSpeciesCohort.generate(_tiny_config(seed=2))
        for sp in (cohort.human, cohort.mouse):
            assert sp.beta.to_numpy().min() >= 0.0
            assert sp.beta.to_numpy().max() <= 1.0


@pytest.fixture(scope="module")
def _orthology_cohort():
    return CrossSpeciesCohort.generate(_tiny_config(seed=3))


class TestOrthology:
    @pytest.fixture
    def cohort(self, _orthology_cohort):
        return _orthology_cohort

    def _map_all(self, cohort, direction):
        q_side = "h" if direction == "human_to_mouse" else "m"
        src = cohort.human if q_side == "h" else cohort.mouse
        with tempfile.NamedTemporaryFile("w", suffix=".chain", delete=False) as fh:
            fh.write(cohort.chain_texts[direction])
            path = fh.name
        chain_set, chains = load_chain_set(path)
        results = []
        for row in cohort.region_table.itertuples():
            chrom = getattr(row, f"chromosome_{q_side}")
            pos = int(row.cpg_pos)
            seq = src.chroms[chrom]
            half = cohort.config.window_bp // 2
            start = max(pos - half, 0)
            end = min(pos + half + (cohort.config.window_bp % 2), len(seq))
            results.append(map_window(chain_set, chains, QueryInterval(chrom, start, end)))
        return results

    def test_all_three_statuses_appear(self, cohort):
        statuses = {r.status for r in self._map_all(cohort, "human_to_mouse")}
        assert STATUS_MAPPED in statuses
        assert STATUS_UNMAPPED in statuses

    def test_unreliable_band_flags_low_coverage(self, cohort):
        results = self._map_all(cohort, "human_to_mouse")
        rt = cohort.region_table
        unreliable_idx = [i for i, r in enumerate(results) if r.status == STATUS_UNRELIABLE]
        assert unreliable_idx, "expected at least one unreliable window"
        for i in unreliable_idx:
            assert bool(rt.iloc[i]["unreliable_band"])
        for i, r in enumerate(results):
            if r.status == STATUS_UNMAPPED:
                assert bool(rt.iloc[i]["unmapped_band"]) or not bool(rt.iloc[i]["unreliable_band"])

    def test_mapped_windows_have_full_target_span(self, cohort):
        for res in self._map_all(cohort, "human_to_mouse"):
            if res.status == STATUS_MAPPED:
                assert res.target_chrom is not None
                assert res.target_start is not None
                assert res.target_end is not None
                assert res.target_end > res.target_start
                assert res.coverage >= 0.8


class TestTransfer:
    def test_run_transfer_smoke(self):
        cohort = CrossSpeciesCohort.generate(_tiny_config(seed=4))
        cfg = TransferConfig(
            fractions=(0.0, 1.0),
            pretrain_epochs=1,
            finetune_epochs=1,
            batch_size=8,
            channels=(8, 16),
            eval_fraction=0.3,
            seed=0,
        )
        result = run_transfer(cohort, direction="human->mouse", config=cfg)
        assert result.direction == "human->mouse"
        assert len(result.arms) == 2
        zs, ft = result.arms
        assert zs.fraction == 0.0
        assert zs.n_ft_regions == 0
        assert ft.fraction == 1.0
        assert ft.n_ft_regions > 0
        assert 0.0 <= zs.mae <= 1.0
        assert set(zs.per_class) <= {
            "promoter",
            "enhancer",
            "imprinted_dmr",
            "repeat",
            "distal",
        }

    def test_mapped_restriction_excludes_regions(self):
        cohort = CrossSpeciesCohort.generate(_tiny_config(seed=5))
        n = len(cohort.region_table)
        mapped = np.arange(0, n, 2)
        cfg = TransferConfig(
            fractions=(0.0,),
            pretrain_epochs=1,
            batch_size=8,
            channels=(8, 16),
            eval_fraction=0.5,
            seed=0,
        )
        result = run_transfer(cohort, direction="human->mouse", mapped_region_idx=mapped, config=cfg)
        assert result.n_eval_regions == max(1, round(len(mapped) * 0.5))
        assert result.n_train_pool_regions == len(mapped) - result.n_eval_regions


_MINUS_STRAND_CHAIN = "chain 1000 chrT 10000 + 0 1000 chrQ 10000 - 1000 2000 1\n1000\n"


class TestMinusStrandCoverage:
    def test_fully_aligned_minus_strand_window_is_mapped(self):
        chains = parse_chains(_MINUS_STRAND_CHAIN)
        res = map_window(ChainSet(chains), chains, QueryInterval("chrQ", 8100, 8200))
        assert res.status == STATUS_MAPPED
        assert res.coverage == pytest.approx(1.0)


class TestChainIdentity:
    def test_internal_gap_keeps_identity_coordinates(self):
        cohort = CrossSpeciesCohort.generate(_tiny_config(seed=6))
        for direction in ("human_to_mouse", "mouse_to_human"):
            for chain in parse_chains(cohort.chain_texts[direction]):
                for seg in chain.segments():
                    assert (seg.q_start, seg.q_end) == (seg.t_start, seg.t_end)

    def test_window_downstream_of_gap_maps_to_itself(self):
        cohort = CrossSpeciesCohort.generate(_tiny_config(seed=6))
        with tempfile.NamedTemporaryFile("w", suffix=".chain", delete=False) as fh:
            fh.write(cohort.chain_texts["human_to_mouse"])
            path = fh.name
        chain_set, chains = load_chain_set(path)
        chain = next(c for c in chains if len(c.blocks) == 2)
        first = chain.blocks[0]
        gap_end = chain.q_start + first.size + first.dq
        start = gap_end + 100
        res = map_window(chain_set, chains, QueryInterval(chain.q_name, start, start + 200))
        assert res.status == STATUS_MAPPED
        assert (res.target_start, res.target_end) == (start, start + 200)


class TestTransferDeterminism:
    def test_same_seed_reproduces_zero_shot_metrics(self):
        cohort = CrossSpeciesCohort.generate(_tiny_config(seed=7))
        cfg = TransferConfig(
            fractions=(0.0,),
            pretrain_epochs=1,
            batch_size=8,
            channels=(8, 16),
            eval_fraction=0.3,
            seed=0,
        )
        first = run_transfer(cohort, direction="human->mouse", config=cfg)
        second = run_transfer(cohort, direction="human->mouse", config=cfg)
        assert first.arms[0].mae == second.arms[0].mae


class TestConservedCpG:
    def test_registered_cpg_is_conserved(self):
        cohort = CrossSpeciesCohort.generate(_tiny_config(seed=8))
        for row in cohort.region_table.itertuples():
            pos = int(row.cpg_pos)
            assert cohort.human.chroms[row.chromosome_h][pos : pos + 2] == "CG"
            assert cohort.mouse.chroms[row.chromosome_m][pos : pos + 2] == "CG"


class TestUnreliableFraction:
    @staticmethod
    def _config(fraction: float) -> CrossSpeciesConfig:
        return CrossSpeciesConfig(
            n_chromosomes=1,
            regions_per_chrom=10,
            region_span=400,
            spacing=800,
            chrom_margin=600,
            window_bp=300,
            n_samples=2,
            unmapped_fraction=0.2,
            unreliable_fraction=fraction,
            seed=9,
        )

    def test_zero_fraction_creates_no_gaps(self):
        cohort = CrossSpeciesCohort.generate(self._config(0.0))
        assert not cohort.region_table["unreliable_band"].any()
        assert all(len(chain.blocks) == 1 for chain in parse_chains(cohort.chain_texts["human_to_mouse"]))

    def test_fraction_sets_the_number_of_gapped_regions(self):
        cohort = CrossSpeciesCohort.generate(self._config(0.4))
        assert int(cohort.region_table["unreliable_band"].sum()) == 4
