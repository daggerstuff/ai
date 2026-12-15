"""Tests for epigenetics.sequencing ingestion (PIX-5227)."""

from __future__ import annotations

from pathlib import Path

import pytest

from epigenetics.sequencing.calls import MethylCall, resolve_min_coverage
from epigenetics.sequencing.ingest import SeqIngestRequest, SequencingIngestor
from epigenetics.sequencing.readers import (
    iter_calls,
    read_bismark_coverage,
    read_generic_calls,
    read_modkit_bedmethyl,
)

N_BISMARK_ROWS = 4
N_MODKIT_ROWS = 3
BISMARK_RRBS_KEPT = 2
WGBS_MIN_COV = 1
RRBS_MIN_COV = 5
NANOPORE_MIN_COV = 3
SHA256_HEX_LEN = 64
CPG_SITES_IN_FIXTURE = 2
CPH_SITES_IN_FIXTURE = 1
COVERAGE_OVERRIDE = 10


# ---------------------------------------------------------------------------
# Fixtures: synthetic call files in each format
# ---------------------------------------------------------------------------


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def bismark_file(tmp_path: Path) -> Path:
    return _write(
        tmp_path / "sample1_cov.txt",
        [
            "chr1\t100\t100\t80.0\t8\t2",  # CpG site, 10x coverage
            "chr1\t250\t250\t75.0\t3\t1",  # 4x coverage
            "chr2\t500\t500\t100.0\t1\t0",  # low coverage
            "chrX\t1000\t1000\t80.0\t12\t3",
        ],
    )


@pytest.fixture
def modkit_file(tmp_path: Path) -> Path:
    # chrom start end mod_code score strand thick_start thick_end color
    # valid_cov pct_modified n_modified n_canonical n_other_mod n_delete
    # n_fail n_diff n_nocall
    return _write(
        tmp_path / "sample2.bedmethyl",
        [
            "chr1\t99\t100\tm\t10\t+\t99\t100\t255,0,0\t10\t80.0\t8\t2\t0\t0\t0\t0\t0",
            "chr1\t199\t200\tm\t4\t+\t199\t200\t255,0,0\t4\t0.0\t0\t4\t0\t0\t0\t0\t0",
            "chr2\t300\t301\tm\t6\t-\t300\t301\t255,0,0\t6\t50.0\t3\t3\t0\t0\t0\t0\t0",
        ],
    )


def _context_map(chrom: str, pos: int) -> str:
    return {
        ("chr1", 100): "CpG",
        ("chr1", 250): "CpG",
        ("chr1", 200): "CpG",
        ("chr2", 500): "CpH",
        ("chr2", 301): "CpH",
    }.get((chrom, pos), "CpG")


def _request(
    sample_id: str,
    path: Path,
    *,
    aligner: str = "bismark",
    caller: str = "bismark",
    **extra,
) -> SeqIngestRequest:
    return SeqIngestRequest(
        sample_id=sample_id,
        aligner=aligner,
        caller=caller,
        source_paths=[str(path)],
        extra_provenance=extra or None,
    )


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


def test_read_bismark_coverage(bismark_file):
    calls = read_bismark_coverage(bismark_file, assay="wgbs", context_map=_context_map)
    assert len(calls) == N_BISMARK_ROWS
    c0 = calls[0]
    assert c0.chrom == "chr1"
    assert c0.pos == 100
    assert c0.context == "CpG"
    # Bismark coverage collapses strands, so no strand is recorded
    assert c0.strand == "."
    assert c0.methylated == 8
    assert c0.unmethylated == 2
    assert c0.beta == pytest.approx(0.8)


def test_read_modkit_bedmethyl(modkit_file):
    calls = read_modkit_bedmethyl(modkit_file, context_map=_context_map)
    assert len(calls) == N_MODKIT_ROWS
    c0 = calls[0]
    # bedMethyl is 0-based: start=99 -> pos=100
    assert c0.pos == 100
    assert c0.strand == "+"
    assert c0.context == "CpG"
    assert c0.methylated == 8
    assert c0.unmethylated == 2
    cph = calls[2]
    assert cph.context == "CpH"  # CpH kept distinct from CpG


def test_read_modkit_context_unknown_without_map(modkit_file):
    calls = read_modkit_bedmethyl(modkit_file)
    assert {c.context for c in calls} == {"unknown"}


def test_read_generic_calls(tmp_path):
    p = tmp_path / "calls.tsv"
    p.write_text(
        "chrom\tpos\tcontext\tstrand\tmethylated\tunmethylated\nchr1\t42\tCpG\t+\t5\t5\nchr1\t43\tCpH\t-\t1\t9\n"
    )
    calls = read_generic_calls(p, assay="wgbs")
    assert len(calls) == 2
    assert calls[1].context == "CpH"
    assert calls[1].strand == "-"


def test_iter_calls_multiple_files(bismark_file):
    calls = iter_calls([bismark_file], read_bismark_coverage, assay="wgbs", context_map=_context_map)
    assert len(calls) == N_BISMARK_ROWS


# ---------------------------------------------------------------------------
# Coverage policy
# ---------------------------------------------------------------------------


def test_min_coverage_policy():
    assert resolve_min_coverage("wgbs") == WGBS_MIN_COV
    assert resolve_min_coverage("rrbs") == RRBS_MIN_COV
    assert resolve_min_coverage("nanopore") == NANOPORE_MIN_COV
    assert resolve_min_coverage("RRBS") == RRBS_MIN_COV  # case-insensitive
    with pytest.raises(ValueError, match="unknown assay"):
        resolve_min_coverage("mystery_assay")
    assert resolve_min_coverage("wgbs", {"wgbs": COVERAGE_OVERRIDE}) == COVERAGE_OVERRIDE


# ---------------------------------------------------------------------------
# Ingestion: coverage filter, context separation, provenance, determinism
# ---------------------------------------------------------------------------


def test_ingest_filters_by_coverage(bismark_file):
    calls = read_bismark_coverage(bismark_file, assay="rrbs", context_map=_context_map)
    ing = SequencingIngestor()
    s = ing.ingest_calls(calls, _request("S1", bismark_file))
    # rrbs floor is 5: chr2/500 (4 reads) and chr1/250 (4 reads) drop
    assert len(s.calls) == BISMARK_RRBS_KEPT
    assert s.provenance["min_coverage"] == RRBS_MIN_COV
    assert s.provenance["coverage_policy"] == "default"
    assert s.provenance["n_calls_raw"] == N_BISMARK_ROWS
    assert s.provenance["n_calls_kept"] == BISMARK_RRBS_KEPT


def test_ingest_wgbs_keeps_all(bismark_file):
    calls = read_bismark_coverage(bismark_file, assay="wgbs", context_map=_context_map)
    ing = SequencingIngestor()
    s = ing.ingest_calls(calls, _request("S1", bismark_file))
    assert len(s.calls) == N_BISMARK_ROWS  # wgbs floor is 1


def test_contexts_not_collapsed(modkit_file):
    calls = read_modkit_bedmethyl(modkit_file, context_map=_context_map)
    ing = SequencingIngestor()
    s = ing.ingest_calls(calls, _request("S2", modkit_file, caller="modkit"))
    ctxs = set(s.calls["context"])
    assert "CpG" in ctxs
    assert "CpH" in ctxs
    required_cols = {"chrom", "pos", "context", "strand", "methylated", "unmethylated"}
    assert required_cols <= set(s.calls.columns)


def test_provenance_recorded(modkit_file):
    calls = read_modkit_bedmethyl(modkit_file, context_map=_context_map)
    ing = SequencingIngestor()
    s = ing.ingest_calls(
        calls,
        _request("S2", modkit_file, caller="modkit", genome_build="hg38"),
    )
    rec = s.to_record()
    assert rec["provenance"]["caller"] == "modkit"
    assert rec["provenance"]["assay"] == "nanopore"
    assert rec["provenance"]["genome_build"] == "hg38"
    assert rec["n_by_context"]["CpG"] == CPG_SITES_IN_FIXTURE
    assert rec["n_by_context"]["CpH"] == CPH_SITES_IN_FIXTURE
    assert len(rec["sha256"]) == SHA256_HEX_LEN


def test_deterministic_rerun(bismark_file):
    calls = read_bismark_coverage(bismark_file, assay="wgbs", context_map=_context_map)
    ing = SequencingIngestor()
    a = ing.ingest_calls(calls, _request("S1", bismark_file))
    b = ing.ingest_calls(list(reversed(calls)), _request("S1", bismark_file))
    assert a.digest() == b.digest()


def test_mixed_assay_rejected(bismark_file):
    calls = read_bismark_coverage(bismark_file, assay="wgbs")
    calls.append(MethylCall("chr1", 1, "CpG", "+", 5, 5, "rrbs"))
    ing = SequencingIngestor()
    with pytest.raises(ValueError, match="mixes assays"):
        ing.ingest_calls(calls, _request("S1", bismark_file))


def test_unknown_assay_rejected(bismark_file):
    calls = read_bismark_coverage(bismark_file, assay="mystery")
    ing = SequencingIngestor()
    with pytest.raises(ValueError, match="unknown assay"):
        ing.ingest_calls(calls, _request("S1", bismark_file))


# ---------------------------------------------------------------------------
# Post-merge review regressions
# ---------------------------------------------------------------------------


def _bedmethyl(chrom: str, start: int, mod_code: str, strand: str, counts: tuple[int, int]) -> str:
    n_mod, n_canon = counts
    end = start + 1
    cov = n_mod + n_canon
    return "\t".join(
        [
            chrom,
            str(start),
            str(end),
            mod_code,
            str(cov),
            strand,
            str(start),
            str(end),
            "255,0,0",
            str(cov),
            f"{100.0 * n_mod / max(cov, 1):.1f}",
            str(n_mod),
            str(n_canon),
            "0",
            "0",
            "0",
            "0",
            "0",
        ]
    )


def test_modkit_preserves_mod_code_and_filters(tmp_path):
    p = _write(
        tmp_path / "multi.bedmethyl",
        [
            _bedmethyl("chr1", 99, "m", "+", (8, 2)),
            _bedmethyl("chr1", 99, "h", "+", (2, 2)),
        ],
    )
    both = read_modkit_bedmethyl(p, context_map=_context_map)
    assert [c.mod_code for c in both] == ["m", "h"]
    only_m = read_modkit_bedmethyl(p, context_map=_context_map, mod_codes={"m"})
    assert [c.mod_code for c in only_m] == ["m"]


def test_duplicate_sites_aggregate_deterministically(tmp_path):
    calls = [
        MethylCall("chr1", 10, "CpG", "+", 3, 1, "wgbs", "m"),
        MethylCall("chr1", 10, "CpG", "+", 2, 2, "wgbs", "m"),
    ]
    ing = SequencingIngestor()
    req = _request("S1", tmp_path / "x.txt")
    a = ing.ingest_calls(calls, req)
    b = ing.ingest_calls(list(reversed(calls)), req)
    assert a.digest() == b.digest()
    row = a.calls.iloc[0]
    assert (row["methylated"], row["unmethylated"]) == (5, 3)
    assert a.to_record()["n_by_mod"] == {"m": 1}


def test_modkit_mod_codes_accepts_an_iterator(tmp_path):
    p = _write(
        tmp_path / "multi.bedmethyl",
        [
            _bedmethyl("chr1", 99, "m", "+", (8, 2)),
            _bedmethyl("chr1", 99, "h", "+", (2, 2)),
            _bedmethyl("chr2", 10, "m", "+", (3, 1)),
        ],
    )
    calls = read_modkit_bedmethyl(p, mod_codes=iter(["m"]))
    assert [c.mod_code for c in calls] == ["m", "m"]
