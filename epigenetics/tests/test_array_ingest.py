"""Tests for epigenetics.array ingestion (PIX-5226)."""

from __future__ import annotations

import csv
import gzip
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from epigenetics.array.exclusions import ExclusionList
from epigenetics.array.idat import read_idat
from epigenetics.array.ingest import ArrayIngestor, beta_values, m_values
from epigenetics.array.manifest import (
    ArrayManifest,
    ManifestError,
    MixedManifestError,
    build_annotation,
    detect_assay,
)
from epigenetics.array.qc import detection_p_values, detection_qc, sample_identity_check, sex_check
from epigenetics.array.series_matrix import read_series_matrix

N_SAMPLES = 2

# ---------------------------------------------------------------------------
# Synthetic IDAT writer (same v3 layout the reader expects)
# ---------------------------------------------------------------------------


def _write_idat(
    path: Path,
    illumina_ids: np.ndarray,
    means: np.ndarray,
    *,
    barcode: str = "TEST",
    chip_type: str = "TEST",
) -> Path:
    n = len(illumina_ids)
    std_devs = np.full(n, 100, dtype=np.uint16)
    n_beads = np.full(n, 3, dtype=np.uint8)

    def enc_str(s: str) -> bytes:
        b = s.encode()
        out = bytearray()
        n_chars = len(b)
        while True:
            byte = n_chars & 0x7F
            n_chars >>= 7
            if n_chars:
                byte |= 0x80
            out.append(byte)
            if not n_chars:
                break
        return bytes(out) + b

    sections: dict[int, bytes] = {}
    sections[1000] = struct.pack("<i", n)
    sections[102] = illumina_ids.astype("<i4").tobytes()
    sections[103] = std_devs.astype("<u2").tobytes()
    sections[104] = means.astype("<u2").tobytes()
    sections[107] = n_beads.astype("<u1").tobytes()
    sections[402] = enc_str(barcode)
    sections[403] = enc_str(chip_type)

    header_len = 4 + 8 + 4
    dir_len = (2 + 8) * len(sections)
    offset = header_len + dir_len
    offsets = {}
    for code in sorted(sections):
        offsets[code] = offset
        offset += len(sections[code])

    with open(path, "wb") as f:
        f.write(b"IDAT")
        f.write(struct.pack("<q", 3))
        f.write(struct.pack("<i", len(sections)))
        for code in sorted(sections):
            f.write(struct.pack("<H", code))
            f.write(struct.pack("<q", offsets[code]))
        for code in sorted(sections):
            f.write(sections[code])
    return path


# ---------------------------------------------------------------------------
# Fixtures: small synthetic manifest + IDATs
# ---------------------------------------------------------------------------


def _make_annotation(path: Path, n_type2: int = 20, n_type1: int = 20) -> Path:
    rows = []
    addr = 1000
    # type II probes: address_a only, M=Green / U=Red
    for i in range(n_type2):
        rows.append(
            {
                "Name": f"cg{i:08d}",
                "Infinium_Design_Type": "II",
                "AddressA_ID": str(addr),
                "AddressB_ID": "",
                "Color_Channel": "",
                "CHR": "chr1" if i % 7 else ("chrX" if i % 5 == 0 else "chr1"),
                "MAPINFO": str(1000 + i),
            }
        )
        addr += 1
    # type I probes: two addresses in one channel; B=methylated, A=unmeth
    for i in range(n_type1):
        chrom = ["chr1", "chrX", "chrY"][i % 3]
        rows.append(
            {
                "Name": f"cg{10000000 + i:08d}",
                "Infnium_Design_Type": "I",
                "Infinium_Design_Type": "I",
                "AddressA_ID": str(addr),
                "AddressB_ID": str(addr + 1),
                "Color_Channel": "Grn" if i % 2 == 0 else "Red",
                "CHR": chrom,
                "MAPINFO": str(5000 + i),
            }
        )
        addr += 2
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "Name",
                "Infinium_Design_Type",
                "AddressA_ID",
                "AddressB_ID",
                "Color_Channel",
                "CHR",
                "MAPINFO",
            ],
            delimiter="\t",
        )
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    return path


@pytest.fixture
def workspace(tmp_path: Path) -> dict:
    ann_raw = _make_annotation(tmp_path / "raw_manifest.tsv")
    ann_out = build_annotation(
        _read_tsv_dicts(ann_raw),
        genome_build="hg19",
        version="test-v1",
        out_path=tmp_path / "annotation.tsv",
    )
    manifest = ArrayManifest(
        key="450k",
        version="test-v1",
        genome_build="hg19",
        annotation_path=ann_out,
    )
    # build IDATs covering every address in the annotation
    df = manifest.load()
    addrs = sorted(set(df["address_a"]) | set(df.loc[df["design"] == "I", "address_b"]))
    addrs = np.array(addrs, dtype=np.int32)
    rng = np.random.default_rng(42)
    grn_means = rng.integers(500, 5000, size=len(addrs), dtype=np.uint16)
    red_means = rng.integers(500, 5000, size=len(addrs), dtype=np.uint16)
    grn = _write_idat(tmp_path / "sample1_Grn.idat", addrs, grn_means, barcode="S1")
    red = _write_idat(tmp_path / "sample1_Red.idat", addrs, red_means, barcode="S1")
    return {
        "tmp": tmp_path,
        "manifest": manifest,
        "annotation": ann_out,
        "grn": grn,
        "red": red,
        "addrs": addrs,
    }


def _read_tsv_dicts(path: Path) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


# ---------------------------------------------------------------------------
# IDAT reader
# ---------------------------------------------------------------------------


def test_idat_roundtrip(workspace):
    f = read_idat(workspace["grn"])
    assert f.barcode == "S1"
    assert f.n_snps_read == len(workspace["addrs"])
    assert set(f.illumina_ids.tolist()) == set(workspace["addrs"].tolist())


# ---------------------------------------------------------------------------
# Manifest / assay detection
# ---------------------------------------------------------------------------


def test_detect_assay(workspace):
    ids = set(workspace["addrs"].tolist())
    assert detect_assay(ids, {"450k": workspace["manifest"]}) == "450k"
    with pytest.raises(ManifestError):
        detect_assay({1, 2, 3}, {"450k": workspace["manifest"]})


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


def test_ingest_idat_pair(workspace):
    ing = ArrayIngestor({"450k": workspace["manifest"]})
    s = ing.ingest_idat_pair(workspace["grn"], workspace["red"], sample_id="S1")
    assert s.assay == "450k"
    assert s.manifest_fingerprint == "450k@test-v1/hg19"
    assert len(s.betas) == len(workspace["manifest"].load())
    assert s.betas.between(0, 1).all()
    assert s.qc is not None
    assert s.qc.sex_predicted in {"female", "male", "unknown"}


def test_beta_m_values():
    m = np.array([100.0, 300.0, 0.0])
    u = np.array([300.0, 100.0, 0.0])
    b = beta_values(m, u)
    assert np.isclose(b[0], 0.25)
    assert np.isclose(b[1], 0.75)
    assert np.isnan(b[2])
    mv = m_values(m, u)
    assert np.isclose(mv[0], np.log2(101 / 301), atol=1e-6)


def test_exclusions_audited(workspace, tmp_path):
    excl_path = tmp_path / "excl.tsv"
    excl_path.write_text("probe_id\treason\ncg00000000\tcross_reactive\n")
    excl = ExclusionList(name="test-excl", version="v1", path=excl_path)
    ing = ArrayIngestor({"450k": workspace["manifest"]}, exclusions=excl)
    s = ing.ingest_idat_pair(workspace["grn"], workspace["red"])
    assert "cg00000000" not in set(s.betas.index)
    assert s.provenance["exclusions"]["n_excluded"] == 1
    assert s.provenance["exclusions"]["by_reason"] == {"cross_reactive": 1}


def test_cohort_rejects_mixed_manifests(workspace):
    ing = ArrayIngestor({"450k": workspace["manifest"]})
    s1 = ing.ingest_idat_pair(workspace["grn"], workspace["red"], sample_id="S1")
    # second manifest with different version
    other = ArrayManifest(
        key="epic_v1",
        version="other",
        genome_build="hg19",
        annotation_path=workspace["annotation"],
    )
    s2 = ing.ingest_idat_pair(workspace["grn"], workspace["red"], sample_id="S2")
    s2.manifest_fingerprint = other.fingerprint()
    with pytest.raises(MixedManifestError):
        ing.assemble_cohort([s1, s2])


def test_cohort_assembly_and_identity(workspace):
    ing = ArrayIngestor({"450k": workspace["manifest"]})
    s1 = ing.ingest_idat_pair(workspace["grn"], workspace["red"], sample_id="S1")
    s2 = ing.ingest_idat_pair(workspace["grn"], workspace["red"], sample_id="S2")
    result = ing.assemble_cohort([s1, s2])
    assert result.manifest_fingerprint == "450k@test-v1/hg19"
    assert result.beta_matrix().shape[1] == N_SAMPLES


# ---------------------------------------------------------------------------
# Series matrix
# ---------------------------------------------------------------------------


def _write_series_matrix(
    path: Path,
    probe_ids: list[str],
    samples: dict[str, list[float]],
    *,
    quoted: bool = True,
):
    """Write a GEO-style series matrix; .gz paths are actually gzipped."""
    names = list(samples)

    def q(value: str) -> str:
        return f'"{value}"' if quoted else value

    lines = [
        '!Series_title = "test series"',
        '!Series_geo_accession = "GSE999999"',
        "!Sample_title = " + "\t".join(f'"{n}"' for n in names),
        "!series_matrix_table_begin",
        "\t".join([q("ID_REF")] + [q(n) for n in names]),
    ]
    for i, pid in enumerate(probe_ids):
        lines.append("\t".join([q(pid)] + [q(str(samples[n][i])) for n in names]))
    lines.append("!series_matrix_table_end")
    payload = "\n".join(lines) + "\n"
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as fh:
            fh.write(payload)
    else:
        path.write_text(payload)


def test_series_matrix_ingest(workspace, tmp_path):
    ann = workspace["manifest"].load()
    probe_ids = ann["probe_id"].tolist()
    rng = np.random.default_rng(0)
    vals = rng.random((2, len(probe_ids)))
    sm_path = tmp_path / "GSE999999_series_matrix.txt.gz"
    _write_series_matrix(sm_path, probe_ids, {"S1": vals[0].tolist(), "S2": vals[1].tolist()})
    sm = read_series_matrix(sm_path)
    assert sm.geo_accession == "GSE999999"
    assert sm.betas.shape == (len(probe_ids), N_SAMPLES)

    ing = ArrayIngestor({"450k": workspace["manifest"]})
    samples = ing.ingest_series_matrix(sm_path, assay_key="450k")
    assert len(samples) == N_SAMPLES
    assert all(s.assay == "450k" for s in samples)
    assert samples[0].provenance["source"] == "series_matrix"


def test_series_matrix_wrong_assay_rejected(workspace, tmp_path):
    sm_path = tmp_path / "sm.txt"
    _write_series_matrix(sm_path, ["cg99999999"] * 10, {"S1": [0.5] * 10})
    ing = ArrayIngestor({"450k": workspace["manifest"]})
    with pytest.raises(ManifestError):
        ing.ingest_series_matrix(sm_path, assay_key="450k")


# ---------------------------------------------------------------------------
# Golden file: deterministic output
# ---------------------------------------------------------------------------


def test_golden_output_deterministic(workspace):
    ing = ArrayIngestor({"450k": workspace["manifest"]})
    s_a = ing.ingest_idat_pair(workspace["grn"], workspace["red"], sample_id="S1")
    s_b = ing.ingest_idat_pair(workspace["grn"], workspace["red"], sample_id="S1")
    assert s_a.to_record()["beta_md5"] == s_b.to_record()["beta_md5"]


def test_series_matrix_unquoted_fields(workspace, tmp_path):
    ann = workspace["manifest"].load()
    probe_ids = ann["probe_id"].tolist()
    sm_path = tmp_path / "plain.txt"
    _write_series_matrix(sm_path, probe_ids, {"S1": [0.5] * len(probe_ids)}, quoted=False)
    sm = read_series_matrix(sm_path)
    assert list(sm.betas.columns) == ["S1"]
    assert sm.betas.index[0] == probe_ids[0]


def test_series_matrix_quoted_probe_ids_match_manifest(workspace, tmp_path):
    ann = workspace["manifest"].load()
    probe_ids = ann["probe_id"].tolist()
    sm_path = tmp_path / "quoted.txt"
    _write_series_matrix(sm_path, probe_ids, {"S1": [0.5] * len(probe_ids)})
    ing = ArrayIngestor({"450k": workspace["manifest"]})
    samples = ing.ingest_series_matrix(sm_path, assay_key="450k")
    assert samples[0].betas.index[0] == probe_ids[0]


# ---------------------------------------------------------------------------
# QC regressions
# ---------------------------------------------------------------------------


def test_sample_identity_check_correlates_samples():
    rng = np.random.default_rng(7)
    probes = [f"cg{i:08d}" for i in range(200)]
    a = rng.random(len(probes))
    b = rng.random(len(probes))
    mat = pd.DataFrame({"S1": a, "S2": a.copy(), "S3": b}, index=probes)
    flags = sample_identity_check(mat)
    assert set(flags) == {"S1", "S2", "S3"}
    assert flags["S1"] == "S2"
    assert flags["S3"] is None


def test_detection_p_values_treat_missing_probes_as_failures():
    neg = np.arange(100, 200, dtype=float)
    pv = detection_p_values(np.array([np.nan, 50.0, 500.0]), neg)
    assert pv[0] == 1.0
    assert pv[1] == 1.0
    assert np.isclose(pv[2], 1 / (len(neg) + 1))
    frac, failed = detection_qc(np.array([1.0] * 98 + [1.0, 1.0]))
    assert frac == 1.0
    assert failed


# ---------------------------------------------------------------------------
# Post-merge review regressions
# ---------------------------------------------------------------------------


def _ann_row(name: str, addr: int, chrom: str) -> dict:
    return {
        "Name": name,
        "Infinium_Design_Type": "II",
        "AddressA_ID": str(addr),
        "AddressB_ID": "",
        "Color_Channel": "",
        "CHR": chrom,
        "MAPINFO": str(addr),
    }


def test_build_annotation_normalizes_chromosomes(tmp_path):
    rows = [
        _ann_row("cg1", 1, "X"),
        _ann_row("cg2", 2, "Y"),
        _ann_row("cg3", 3, "1"),
        _ann_row("cg4", 4, "chrX"),
    ]
    out = build_annotation(rows, genome_build="hg19", version="v", out_path=tmp_path / "ann.tsv")
    ann = pd.read_csv(out, sep="\t")
    assert list(ann["chromosome"]) == ["chrX", "chrY", "chr1", "chrX"]


def test_sex_check_ignores_missing_probes():
    probes = [f"cgx{i}" for i in range(20)] + [f"cgy{i}" for i in range(10)]
    ann = pd.DataFrame({"probe_id": probes, "chromosome": ["chrX"] * 20 + ["chrY"] * 10})
    all_nan = pd.Series(np.nan, index=probes)
    assert sex_check(all_nan, ann)[0] == "unknown"
    female = pd.Series([0.8] * 20 + [0.05] * 10, index=probes, dtype=float)
    assert sex_check(female, ann)[0] == "female"
    male = pd.Series([0.8] * 20 + [0.7] * 10, index=probes, dtype=float)
    assert sex_check(male, ann)[0] == "male"


def test_series_matrix_sample_meta_is_sample_indexed(tmp_path):
    sm_path = tmp_path / "meta.txt"
    lines = [
        '!Series_title = "t"',
        '!Series_geo_accession = "GSE1"',
        '!Sample_title = "S1"\t"S2"',
        '!Sample_geo_accession = "GSM1"\t"GSM2"',
        '!Sample_characteristics_ch1 = "tissue: brain"\t"tissue: liver"',
        '!Sample_characteristics_ch1 = "sex: F"\t"sex: M"',
        "!series_matrix_table_begin",
        '"ID_REF"\t"S1"\t"S2"',
        '"cg1"\t0.1\t0.2',
        "!series_matrix_table_end",
    ]
    sm_path.write_text("\n".join(lines) + "\n")
    sm = read_series_matrix(sm_path)
    assert list(sm.sample_meta.index) == ["S1", "S2"]
    assert "Sample_title" in sm.sample_meta.columns
    assert "Sample_geo_accession" in sm.sample_meta.columns
    chars = [c for c in sm.sample_meta.columns if c.startswith("Sample_characteristics_ch1")]
    assert len(chars) == 2
    assert sm.sample_meta.loc["S1", chars[1]] == "sex: F"
