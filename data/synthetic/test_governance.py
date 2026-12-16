"""Tests for the epigenetics refusal rule in the corpus governance gate."""

from __future__ import annotations

from data.synthetic.governance import build_governance_report
from data.synthetic.model import CorpusEntry, CorpusSource

_REGISTRY_PATH = "s3://bucket/corpus/epi"


def _epi_source(**overrides: object) -> CorpusSource:
    kwargs: dict[str, object] = {
        "source_id": "smallwood_2011_cgi_landscape",
        "registry_group": "epigenetics",
        "family": "methylation",
        "stage": "preimplantation",
        "locator": "https://www.ebi.ac.uk/ena/browser/view/ERP000689",
        "source_type": "wgbs",
        "rights_status": "cleared",
        "license_status": "CC0-1.0",
        "provenance": {
            "registry_path": _REGISTRY_PATH,
            "domain": "epigenetics",
            "consent_scope": "research_use",
            "allowed_use": "aggregate_only",
        },
    }
    kwargs.update(overrides)
    return CorpusSource(**kwargs)  # type: ignore[arg-type]


def _entry() -> CorpusEntry:
    return CorpusEntry(
        entry_id="e1",
        source_id="smallwood_2011_cgi_landscape",
        stage="preimplantation",
        lane="sft",
        prompt="p",
        response="r",
        split="train",
        source_family="methylation",
        source_type="wgbs",
    )


def _issues_for(source: CorpusSource) -> list[str]:
    report = build_governance_report((source,), (_entry(),))
    source_issues = report["source_issues"]
    assert isinstance(source_issues, list)
    if not source_issues:
        return []
    issues = source_issues[0]["issues"]
    assert isinstance(issues, list)
    return [str(i) for i in issues]


def test_epigenetics_source_with_full_provenance_passes() -> None:
    assert _issues_for(_epi_source()) == []


def test_epigenetics_missing_license_blocked() -> None:
    issues = _issues_for(_epi_source(license_status="unknown"))
    assert "epigenetics_missing_license" in issues


def test_epigenetics_missing_consent_scope_blocked() -> None:
    provenance = {
        "registry_path": _REGISTRY_PATH,
        "domain": "epigenetics",
        "allowed_use": "aggregate_only",
    }
    issues = _issues_for(_epi_source(provenance=provenance))
    assert "epigenetics_missing_consent_scope" in issues


def test_epigenetics_missing_allowed_use_blocked() -> None:
    provenance = {
        "registry_path": _REGISTRY_PATH,
        "domain": "epigenetics",
        "consent_scope": "research_use",
    }
    issues = _issues_for(_epi_source(provenance=provenance))
    assert "epigenetics_missing_allowed_use" in issues


def test_epigenetics_individual_level_always_blocked() -> None:
    provenance = {
        "registry_path": _REGISTRY_PATH,
        "domain": "epigenetics",
        "consent_scope": "research_use",
        "allowed_use": "aggregate_only",
        "individual_level": True,
    }
    issues = _issues_for(_epi_source(provenance=provenance))
    assert "epigenetics_individual_level_prohibited" in issues


def test_non_epigenetics_source_unaffected_by_new_rule() -> None:
    source = CorpusSource(
        source_id="generic",
        registry_group="web",
        family="dialogue",
        stage="sft",
        locator="file:///data/x",
        source_type="document",
        rights_status="cleared",
        license_status="MIT",
        provenance={"registry_path": _REGISTRY_PATH},
    )
    assert _issues_for(source) == []
