"""Versioned probe exclusion lists.

Cross-reactive and SNP-overlapping probes are dropped with a recorded,
versioned exclusion list so probe exclusion is auditable. Each exclusion
file is a TSV::

    probe_id   str
    reason     str   one of: cross_reactive | snp_overlapping | other

The ``ExclusionList`` records name+version; applying it returns the kept
probe set plus an audit record for the ingestion provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

VALID_REASONS = {"cross_reactive", "snp_overlapping", "other"}


class ExclusionError(ValueError):
    pass


@dataclass(frozen=True)
class ExclusionList:
    name: str
    version: str
    path: Path

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.path, sep="\t", dtype={"probe_id": str, "reason": str})
        bad = set(df["reason"]) - VALID_REASONS
        if bad:
            raise ExclusionError(f"{self.path}: invalid reasons {sorted(bad)}")
        return df

    def excluded_ids(self) -> set[str]:
        return set(self.load()["probe_id"])

    def audit(self, probe_ids: set[str]) -> dict:
        """Audit record for dropping probes from ``probe_ids``."""
        df = self.load()
        hits = df[df["probe_id"].isin(probe_ids)]
        by_reason = hits["reason"].value_counts().to_dict()
        return {
            "exclusion_list": f"{self.name}@{self.version}",
            "n_excluded": len(hits),
            "by_reason": {str(k): int(v) for k, v in by_reason.items()},
            "excluded_probe_ids": sorted(hits["probe_id"].tolist()),
        }


def apply_exclusions(probe_ids: set[str], exclusions: ExclusionList | None) -> tuple[set[str], dict | None]:
    """Return (kept_ids, audit_record)."""
    if exclusions is None:
        return probe_ids, None
    audit = exclusions.audit(probe_ids)
    return probe_ids - exclusions.excluded_ids(), audit
