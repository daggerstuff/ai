"""Probe/feature liftover with explicit mapping-status policy.

Rules (PIX-5232):
- ``mapped``   — single clean target interval; keep.
- ``split``    — interval spans multiple target blocks; keep the longest
  segment, flag ``split_mapping`` for audit.
- ``dropped``  — no aligned block covers the interval; exclude and record.
- ambiguous    — multiple chains cover the interval; highest score wins
  and the probe is flagged ``ambiguous_chain`` (never silently resolved).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from epigenetics.liftover.chain import ChainSet, LiftResult


@dataclass(frozen=True)
class ProbeColumns:
    """Column names of the probe table to lift."""

    id_col: str = "probe_id"
    chrom_col: str = "chromosome"
    start_col: str = "position"
    end_col: str | None = None  # single-base assays (e.g. CpGs) may omit


@dataclass(frozen=True)
class ProbeLiftPolicy:
    """Versioned policy for probe liftover outcomes."""

    version: str = "v1"
    split_action: str = "longest_segment"  # keep longest, flag the probe
    ambiguous_action: str = "best_score_flag"  # keep best, flag the probe
    drop_action: str = "exclude_record"  # exclude, record in audit table


DEFAULT_POLICY = ProbeLiftPolicy()
DEFAULT_COLUMNS = ProbeColumns()


@dataclass
class LiftedProbe:
    probe_id: str
    chrom: str
    start: int
    end: int
    status: str  # mapped | split | dropped | ambiguous_chain
    target_chrom: str | None
    target_start: int | None
    target_end: int | None
    chain_id: int | None


def lift_probes(
    probes: pd.DataFrame,
    chains: ChainSet,
    *,
    columns: ProbeColumns = DEFAULT_COLUMNS,
    policy: ProbeLiftPolicy = DEFAULT_POLICY,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lift a probe table (query-build coords) to target-build coords.

    ``probes`` uses 1-based inclusive ``start``/``end`` (end defaults to
    ``start`` for single-base assays like RRBS CpGs). Returns
    ``(kept, audit)``: kept probes carry target coordinates and a
    ``lift_status`` column; audit records every non-clean outcome.
    """
    cols = columns
    kept_rows: list[dict] = []
    audit_rows: list[dict] = []
    for _, row in probes.iterrows():
        chrom = str(row[cols.chrom_col])
        start = int(row[cols.start_col])
        end = int(row[cols.end_col]) if cols.end_col else start
        # convert 1-based inclusive -> 0-based half-open for liftover
        res = chains.lift_interval(chrom, start - 1, end)
        status, segs = _apply_policy(res, policy)
        pid = str(row[cols.id_col])
        if status == "dropped":
            audit_rows.append(
                {
                    "probe_id": pid,
                    "chrom": chrom,
                    "start": start,
                    "end": end,
                    "status": "dropped",
                    "chain_id": res.chain_id,
                    "n_candidates": res.n_candidates,
                }
            )
            continue
        t_chrom, t_start, t_end = segs[0]
        kept_rows.append(
            {
                cols.id_col: pid,
                "chromosome": t_chrom,
                "position": t_start + 1,  # back to 1-based
                "end": t_end,  # 1-based inclusive == 0-based half-open end
                "lift_status": status,
                "source_chrom": chrom,
                "source_start": start,
                "source_end": end,
                "chain_id": res.chain_id,
            }
        )
        if status != "mapped":
            audit_rows.append(
                {
                    "probe_id": pid,
                    "chrom": chrom,
                    "start": start,
                    "end": end,
                    "status": status,
                    "chain_id": res.chain_id,
                    "n_candidates": res.n_candidates,
                    "target": f"{t_chrom}:{t_start}-{t_end}",
                }
            )
    return pd.DataFrame(kept_rows), pd.DataFrame(audit_rows)


def _apply_policy(res: LiftResult, policy: ProbeLiftPolicy) -> tuple[str, list]:
    """Map a LiftResult to (status, chosen_segments) under the policy."""
    if res.status == "dropped":
        return "dropped", []
    status = res.status
    segs = res.segments
    if res.n_candidates > 1:
        status = f"{status}_ambiguous_chain"
    if status.startswith("split") and policy.split_action == "longest_segment":
        segs = [max(segs, key=lambda s: s[2] - s[1])]
    return status, segs
