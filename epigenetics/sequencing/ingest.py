"""Sequencing methylation ingestion orchestrator (PIX-5227).

Per sample:

    call file(s) (Bismark / bwa-meth / modkit / generic TSV)
      -> normalized MethylCall records
      -> explicit per-assay minimum-coverage filter
      -> context-stratified output (CpG / CpH / non_CpG kept distinct)
      -> provenance: assay, aligner, caller, coverage policy, counts

Re-running on identical inputs is byte-identical: output rows are sorted
by (chrom, pos, context, strand) and the canonical CSV is hashed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from epigenetics.sequencing.calls import MethylCall, calls_to_frame, resolve_min_coverage


@dataclass(frozen=True)
class SeqIngestRequest:
    """Everything needed to ingest one sample's calls."""

    sample_id: str
    aligner: str
    caller: str
    source_paths: list[str]
    extra_provenance: dict | None = None


@dataclass
class SeqMethylSample:
    """One ingested sequencing sample."""

    sample_id: str
    assay: str
    calls: pd.DataFrame  # chrom,pos,context,strand,methylated,unmethylated
    provenance: dict = field(default_factory=dict)

    def canonical_csv(self) -> str:
        return self.calls.to_csv(index=False, float_format="%.6f")

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_csv().encode()).hexdigest()

    def to_record(self) -> dict:
        by_ctx = self.calls["context"].value_counts().to_dict() if len(self.calls) else {}
        by_mod = self.calls["mod_code"].value_counts().to_dict() if len(self.calls) else {}
        return {
            "sample_id": self.sample_id,
            "assay": self.assay,
            "n_sites": len(self.calls),
            "n_by_context": {str(k): int(v) for k, v in by_ctx.items()},
            "n_by_mod": {str(k): int(v) for k, v in by_mod.items()},
            "total_reads": int(self.calls[["methylated", "unmethylated"]].sum().sum()) if len(self.calls) else 0,
            "sha256": self.digest(),
            "provenance": self.provenance,
        }


@dataclass
class SeqCohortResult:
    samples: list[SeqMethylSample]
    records: list[dict]


class SequencingIngestor:
    """Ingests methylation call files under an explicit coverage policy."""

    def __init__(
        self,
        *,
        min_coverage_overrides: dict[str, int] | None = None,
    ) -> None:
        self._overrides = min_coverage_overrides or {}

    def ingest_calls(
        self,
        calls: list[MethylCall],
        request: SeqIngestRequest,
    ) -> SeqMethylSample:
        assays = {c.assay for c in calls}
        if len(assays) > 1:
            raise ValueError(f"sample mixes assays {sorted(assays)} — ingest separately")
        assay = calls[0].assay if calls else ""
        min_cov = resolve_min_coverage(assay, self._overrides)
        df = calls_to_frame(calls)
        if len(df):
            # overlapping call files can repeat a site: sum its reads so the
            # digest does not depend on file/input order
            keys = ["chrom", "pos", "context", "strand", "mod_code", "assay"]
            df = (
                df.groupby(keys, as_index=False, sort=False)
                .agg(methylated=("methylated", "sum"), unmethylated=("unmethylated", "sum"))
                .sort_values(["chrom", "pos", "context", "strand", "mod_code"], kind="stable")
                .reset_index(drop=True)
            )
            df["total"] = df["methylated"] + df["unmethylated"]
            df = df[df["total"] >= min_cov].drop(columns=["total"])
            df = df.reset_index(drop=True)
        provenance = {
            "assay": assay,
            "aligner": request.aligner,
            "caller": request.caller,
            "min_coverage": min_cov,
            "coverage_policy": "default" if assay not in self._overrides else "override",
            "n_calls_raw": len(calls),
            "n_calls_kept": len(df),
            "sources": [str(p) for p in request.source_paths],
        }
        if request.extra_provenance:
            provenance.update(request.extra_provenance)
        return SeqMethylSample(
            sample_id=request.sample_id,
            assay=assay,
            calls=df,
            provenance=provenance,
        )

    @staticmethod
    def assemble_cohort(samples: list[SeqMethylSample]) -> SeqCohortResult:
        return SeqCohortResult(
            samples=samples,
            records=[s.to_record() for s in samples],
        )

    @staticmethod
    def write_manifest_json(result: SeqCohortResult, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(
            json.dumps(
                {
                    "n_samples": len(result.samples),
                    "samples": result.records,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return path
