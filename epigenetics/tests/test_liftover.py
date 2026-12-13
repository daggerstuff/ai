"""Tests for genome-build harmonization (PIX-5232)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from epigenetics.liftover import (
    ChainSet,
    ProbeColumns,
    canonical_build,
    is_target_build,
    lift_interval,
    lift_probes,
    load_registry,
    parse_chains,
    resolve_species,
)
from epigenetics.liftover.registry import RegistryError

FIXTURES = Path(__file__).resolve().parents[1] / "liftover" / "fixtures"

# Synthetic chain: query chrQ (size 1_000_000) -> target chrT (size 2_000_000),
# both plus strand. Three aligned blocks with gaps:
#   q[100,200) -> t[500,600)
#   q[210,260) -> t[615,665)   (dt=15, dq=10)
#   q[270,320) -> t[680,730)   (dt=15, dq=10)
SYNTHETIC_CHAIN = """\
chain 1000 chrT 2000000 + 500 730 chrQ 1000000 + 100 320 1
100 15 10
50 15 10
50

"""


def _chains() -> ChainSet:
    return ChainSet(parse_chains(SYNTHETIC_CHAIN))


def test_parse_chain_header_and_blocks():
    chains = parse_chains(SYNTHETIC_CHAIN)
    assert len(chains) == 1
    c = chains[0]
    assert c.t_name == "chrT"
    assert c.q_name == "chrQ"
    assert c.score == 1000
    assert c.chain_id == 1
    assert [b.size for b in c.blocks] == [100, 50, 50]


def test_parse_rejects_bad_header():
    with pytest.raises(Exception, match="bad chain header"):
        parse_chains("notachain 1 2 3\n")


def test_lift_mapped_single_block():
    res = _chains().lift_interval("chrQ", 120, 180)
    assert res.status == "mapped"
    assert res.segments == [("chrT", 520, 580)]
    assert res.chain_id == 1


def test_lift_split_across_blocks():
    # spans the dq/dt gap between block 1 and 2 -> two target segments
    res = _chains().lift_interval("chrQ", 190, 220)
    assert res.status == "split"
    assert res.segments == [("chrT", 590, 600), ("chrT", 615, 625)]


def test_lift_dropped_outside_blocks():
    # inside chain header range but in a query gap (200..210) -> dropped
    res = _chains().lift_interval("chrQ", 200, 210)
    assert res.status == "dropped"
    assert res.segments == []


def test_lift_dropped_no_chain():
    res = _chains().lift_interval("chrZ", 0, 100)
    assert res.status == "dropped"
    assert res.n_candidates == 0


def test_lift_ambiguity_picks_highest_score():
    low = SYNTHETIC_CHAIN.replace("chain 1000", "chain 500")
    text = SYNTHETIC_CHAIN + low
    cs = ChainSet(parse_chains(text))
    res = cs.lift_interval("chrQ", 120, 180)
    assert res.status == "mapped"
    assert res.n_candidates == 2
    assert res.chain_id == 1  # score 1000 beats 500


def test_lift_minus_strand_query():
    # q on minus strand: file coords are revcomp-relative. q_size=1_000_000,
    # q_start=100 q_end=320 on minus axis -> plus span [680000, 999900).
    # Block1 file-q [100,200) -> plus-q [999800, 999900).
    chain = """\
chain 100 chrT 2000000 + 500 600 chrQ 1000000 - 100 200 7
100

"""
    cs = ChainSet(parse_chains(chain))
    res = cs.lift_interval("chrQ", 999800, 999900)
    assert res.status == "mapped"
    assert res.segments == [("chrT", 500, 600)]


def test_lift_probes_status_policy():
    probes = pd.DataFrame(
        {
            "probe_id": ["p1", "p2", "p3"],
            "chromosome": ["chrQ", "chrQ", "chrQ"],
            "position": [150, 195, 205],  # 1-based start
            "end": [150, 215, 205],  # p2 spans the block1/block2 gap -> split
        }
    )
    kept, audit = lift_probes(probes, _chains(), columns=ProbeColumns(end_col="end"))
    assert set(kept["probe_id"]) == {"p1", "p2"}
    assert kept.set_index("probe_id").loc["p1", "lift_status"] == "mapped"
    assert kept.set_index("probe_id").loc["p2", "lift_status"] == "split"
    assert audit["probe_id"].tolist() == ["p2", "p3"]
    assert set(audit["status"]) == {"split", "dropped"}


def test_canonical_build_aliases():
    assert canonical_build("hg19") == "GRCh37"
    assert canonical_build("b37") == "GRCh37"
    assert canonical_build("mm10") == "GRCm38"
    assert canonical_build("GRCh38") == "GRCh38"
    assert is_target_build("hg38")
    assert not is_target_build("hg19")
    with pytest.raises(ValueError, match="unrecognized genome build"):
        canonical_build("notabuild")


def test_resolve_species():
    assert resolve_species("Homo sapiens") == "human"
    assert resolve_species("mouse") == "mouse"
    with pytest.raises(ValueError, match="unrecognized species"):
        resolve_species("zebrafish")


def test_registry_covers_catalog():
    reg = load_registry()
    expected_ids = {
        "smallwood_2011_cgi_landscape",
        "smith_2012_unique_regulatory_phase",
        "smallwood_2014_scbs_seq",
        "scrrbs_2013_single_cell_methylomes",
        "argelaguet_2019_scnmt_gastrulation",
        "guo_2014_human_early_embryos",
        "zhu_2018_human_preimplantation_sc",
        "encode",
        "roadmap_epigenomics",
        "ihec",
        "four_dn",
        "gtex",
        "tcga",
        "hannum_2013_gse40279",
        "horvath_clock_cohorts",
    }
    assert set(reg.datasets) == expected_ids
    # every entry resolves to target builds and records chain provenance
    for did, entry in reg.datasets.items():
        assert entry.target_builds, did
        for sp, tgt in entry.target_builds.items():
            assert tgt == {"human": "GRCh38", "mouse": "GRCm39"}[sp]
    with pytest.raises(RegistryError):
        reg.record_for("nonexistent_dataset")


def test_registry_validates_against_catalog_when_present():
    reg = load_registry()
    catalog = Path(__file__).resolve().parents[2] / "docs/research/epigenetics/dataset_catalog.yaml"
    problems = reg.validate_against_catalog(catalog)
    # on branches where the catalog doc exists, every record must be
    # registered; when absent the check reports the skip explicitly
    if catalog.exists():
        assert problems == []
    else:
        assert problems
        assert "not found" in problems[0]


def test_known_loci_fixture_schema():
    raw = yaml.safe_load((FIXTURES / "known_loci.yaml").read_text())
    assert raw["version"] == 1
    ids = {loc["id"] for loc in raw["loci"]}
    assert {"h19_ig_dmr", "xist_locus"} <= ids
    for locus in raw["loci"]:
        assert set(locus["builds"]) >= {"GRCh37", "GRCh38"}
        for b in locus["builds"].values():
            assert b["start"] < b["end"]


def test_known_loci_lift_consistency():
    """Machinery check: a synthetic chain reproducing each locus's
    hg19->hg38 offset must land the query interval inside the fixture's
    expected GRCh38 window. Real-chain validation is the ops gate once
    UCSC chains are provisioned (see registry chains[].source)."""
    raw = yaml.safe_load((FIXTURES / "known_loci.yaml").read_text())
    for locus in raw["loci"]:
        hg19 = locus["builds"]["GRCh37"]
        hg38 = locus["builds"]["GRCh38"]
        offset = hg38["start"] - hg19["start"]
        # synthetic chain: single ungapped block, query=hg19 coords,
        # target=hg38 coords, reproducing the fixture offset exactly
        q0, q1 = hg19["start"] - 1, hg19["end"]  # 0-based half-open
        size = q1 - q0
        t0 = q0 + offset
        chain_text = (
            f"chain 1000 {hg38['chrom']} 249250621 + {t0} {t0 + size} "
            f"{hg19['chrom']} 249250621 + {q0} {q1} 1\n{size}\n\n"
        )
        cs = ChainSet(parse_chains(chain_text))
        res = lift_interval(cs, hg19["chrom"], q0, q1)
        assert res.status == "mapped", locus["id"]
        t_chrom, ts, te = res.segments[0]
        assert t_chrom == hg38["chrom"]
        # 0-based half-open target -> 1-based inclusive for comparison
        assert ts + 1 >= hg38["start"] - 1
        assert te <= hg38["end"] + 1
