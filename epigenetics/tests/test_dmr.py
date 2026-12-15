"""Tests for DMR callers, truth sets, and evaluation (PIX-5238)."""

import numpy as np
import pandas as pd
import pytest

from epigenetics.dmr import (
    EXTERNAL_CALLERS,
    CallerOptions,
    ReferenceCaller,
    TruthRegion,
    TruthSet,
    evaluate_result,
    label_sites,
    list_truth_sets,
    load_truth_set,
    overlaps,
)


def _arm(n=200, shift_region=(50, 80), effect=0.4, seed=0):
    """Small synthetic arm: features + two group beta matrices."""
    rng = np.random.default_rng(seed)
    positions = np.arange(n) * 100
    probes = [f"cg{i}" for i in range(n)]
    base = rng.uniform(0.2, 0.8, size=n)
    true_b = base.copy()
    true_b[shift_region[0] : shift_region[1]] = np.clip(true_b[shift_region[0] : shift_region[1]] + effect, 0, 1)
    noise_a = rng.normal(0, 0.02, size=(n, 6))
    noise_b = rng.normal(0, 0.02, size=(n, 6))
    beta_a = pd.DataFrame(np.clip(base[:, None] + noise_a, 0, 1), index=probes)
    beta_b = pd.DataFrame(np.clip(true_b[:, None] + noise_b, 0, 1), index=probes)
    features = pd.DataFrame({"probe_id": probes, "chrom": "chrT", "pos": positions})
    return features, beta_a, beta_b


def _truth() -> TruthSet:
    return TruthSet(
        set_id="toy",
        genome_build="synthetic",
        source="test",
        regions=(TruthRegion(name="dmr1", chrom="chrT", start=4900, end=8100, source="test"),),
    )


def test_truth_sets_load():
    assert set(list_truth_sets()) == {"imprinted", "tissue"}
    imp = load_truth_set("imprinted")
    assert len(imp.regions) == 17
    assert imp.genome_build == "hg19"
    h19 = next(r for r in imp.regions if "H19" in r.name)
    assert (h19.start, h19.end) == (2018812, 2024740)


def test_overlaps():
    t = TruthRegion(name="x", chrom="chr1", start=100, end=200)
    assert overlaps(t, "chr1", 150, 250)
    assert not overlaps(t, "chr1", 200, 300)
    assert not overlaps(t, "chr2", 150, 250)


def test_label_sites():
    features, _, _ = _arm()
    labels = label_sites(features, _truth())
    assert labels.sum() == pytest.approx(31, abs=2)  # positions 4900-8100 step 100
    assert labels.iloc[0] == 0
    assert labels.iloc[75] == 1


def test_reference_caller_finds_injected_dmr():
    features, beta_a, beta_b = _arm()
    caller = ReferenceCaller(CallerOptions(alpha=0.01, min_delta=0.05, min_sites=3, max_gap_bp=500))
    result = caller.call(beta_a, beta_b, features)
    assert len(result.regions) >= 1
    region = result.regions.iloc[0]
    assert region["chrom"] == "chrT"
    assert region["start"] <= 8100
    assert region["end"] >= 4900


def test_reference_caller_no_signal_no_regions():
    features, beta_a, _ = _arm()
    beta_b = beta_a.copy()  # identical groups
    caller = ReferenceCaller(CallerOptions(alpha=0.01, min_delta=0.05, min_sites=3))
    result = caller.call(beta_a, beta_b, features)
    assert len(result.regions) == 0


def test_evaluate_result_perfect_caller():
    features, beta_a, beta_b = _arm()
    caller = ReferenceCaller(CallerOptions(alpha=0.01, min_delta=0.05, min_sites=3, max_gap_bp=500))
    result = caller.call(beta_a, beta_b, features)
    ev = evaluate_result(result, features, _truth())
    assert ev["region_recall"] == pytest.approx(1.0)
    assert ev["region_precision"] == pytest.approx(1.0)
    assert ev["auprc"] > 0.5
    assert ev["roc_auc"] > 0.9


def test_external_callers_registered():
    assert set(EXTERNAL_CALLERS) == {"dss", "metilene", "bsseq"}
    for spec in EXTERNAL_CALLERS.values():
        assert spec.binary
        assert spec.docs.startswith("http")
