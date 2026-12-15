"""Array methylation ingestion orchestrator (PIX-5226).

Pipeline per sample:

    IDAT pair / series matrix
      -> assay detection via pinned manifests (never mixed silently)
      -> M / U intensities per minfi channel rules
      -> beta + M-values
      -> versioned probe exclusions (audited)
      -> QC: sex check, detection-p filter, identity check
      -> harmonized record with full provenance

Cohort assembly refuses mixed manifests: every sample must resolve to the
same ``ArrayManifest.fingerprint()``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from epigenetics.array.exclusions import ExclusionList, apply_exclusions
from epigenetics.array.idat import read_idat
from epigenetics.array.manifest import (
    ArrayManifest,
    ManifestError,
    MixedManifestError,
    detect_assay,
)
from epigenetics.array.qc import (
    QcReport,
    detection_p_values,
    detection_qc,
    sample_identity_check,
    sex_check,
)
from epigenetics.array.series_matrix import read_series_matrix


@dataclass
class MethylationSample:
    """One ingested array sample."""

    sample_id: str
    assay: str
    manifest_fingerprint: str
    genome_build: str
    betas: pd.Series  # probe_id -> beta
    m_values: pd.Series  # probe_id -> M-value
    provenance: dict = field(default_factory=dict)
    qc: QcReport | None = None

    def to_record(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "assay": self.assay,
            "manifest": self.manifest_fingerprint,
            "genome_build": self.genome_build,
            "n_probes": len(self.betas),
            "beta_md5": hashlib.md5(self.betas.round(6).to_csv().encode()).hexdigest(),
            "provenance": self.provenance,
            "qc": self.qc.to_dict() if self.qc else None,
        }


@dataclass
class CohortResult:
    samples: list[MethylationSample]
    manifest_fingerprint: str
    exclusions_audit: list[dict]
    identity_flags: dict[str, str | None]
    records: list[dict]

    def beta_matrix(self) -> pd.DataFrame:
        return pd.DataFrame({s.sample_id: s.betas for s in self.samples})


def beta_values(m: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Beta = M / (M + U); NaN where both are ~0."""
    denom = m + u
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, m / denom, np.nan)


def m_values(m: np.ndarray, u: np.ndarray, pseudocount: float = 1.0) -> np.ndarray:
    """M-value = log2((M + pc) / (U + pc))."""
    return np.log2((m + pseudocount) / (u + pseudocount))


class ArrayIngestor:
    """Ingests IDAT pairs and GEO series matrices to a common schema."""

    def __init__(
        self,
        manifests: dict[str, ArrayManifest],
        *,
        exclusions: ExclusionList | None = None,
        neg_control_addresses: set[int] | None = None,
        annotation_cache: dict | None = None,
    ) -> None:
        self.manifests = manifests
        self.exclusions = exclusions
        self.neg_control_addresses = neg_control_addresses or set()
        self._ann: dict[str, pd.DataFrame] = annotation_cache or {}

    # -- annotation -----------------------------------------------------

    def _annotation(self, manifest: ArrayManifest) -> pd.DataFrame:
        fp = manifest.fingerprint()
        if fp not in self._ann:
            self._ann[fp] = manifest.load()
        return self._ann[fp]

    # -- probe-level intensity extraction --------------------------------

    @staticmethod
    def _channel_lookup(idat) -> dict[int, float]:
        return idat.intensity_map()

    def _probe_mu(self, ann: pd.DataFrame, grn, red) -> tuple[pd.Index, np.ndarray, np.ndarray]:
        """Return (probe_ids, M_intensity, U_intensity) following minfi rules."""
        grn_map = self._channel_lookup(grn)
        red_map = self._channel_lookup(red)

        probe_ids = ann["probe_id"].to_numpy()
        designs = ann["design"].to_numpy()
        channels = ann["channel"].to_numpy()
        a = ann["address_a"].to_numpy()
        b = ann["address_b"].to_numpy()

        m = np.full(len(ann), np.nan)
        u = np.full(len(ann), np.nan)

        # Type II: M = Green[AddressA], U = Red[AddressA]
        t2 = designs == "II"
        for i in np.nonzero(t2)[0]:
            aid = int(a[i])
            m[i] = grn_map.get(aid, np.nan)
            u[i] = red_map.get(aid, np.nan)

        # Type I: single channel per locus; AddressB = methylated,
        # AddressA = unmethylated, both read in that channel.
        t1 = designs == "I"
        for i in np.nonzero(t1)[0]:
            aid_a, aid_b = int(a[i]), int(b[i])
            if channels[i] == "Grn":
                u[i] = grn_map.get(aid_a, np.nan)
                m[i] = grn_map.get(aid_b, np.nan)
            else:
                u[i] = red_map.get(aid_a, np.nan)
                m[i] = red_map.get(aid_b, np.nan)

        return pd.Index(probe_ids), m, u

    # -- public ingestion -------------------------------------------------

    def ingest_idat_pair(
        self,
        grn_path: str | Path,
        red_path: str | Path,
        *,
        sample_id: str | None = None,
        detection_p: bool = True,
    ) -> MethylationSample:
        grn = read_idat(grn_path)
        red = read_idat(red_path)
        ids = set(grn.illumina_ids.tolist()) | set(red.illumina_ids.tolist())
        assay_key = detect_assay(ids, self.manifests)
        manifest = self.manifests[assay_key]
        ann = self._annotation(manifest)

        probe_ids, m, u = self._probe_mu(ann, grn, red)
        beta = beta_values(m, u)
        mval = m_values(m, u)

        kept, audit = apply_exclusions(set(probe_ids), self.exclusions)
        keep_idx = [i for i, p in enumerate(probe_ids) if p in kept]
        betas = pd.Series(beta[keep_idx], index=probe_ids[keep_idx], name="beta")
        mvals = pd.Series(mval[keep_idx], index=probe_ids[keep_idx], name="m")

        qc = QcReport(sample_id=sample_id or Path(grn_path).name)
        sx, xm, ym = sex_check(betas, ann)
        qc.sex_predicted, qc.sex_x_median, qc.sex_y_median = sx, xm, ym
        if detection_p and self.neg_control_addresses:
            # empirical detection p on total intensity per probe
            total = m + u
            neg = []
            for ch in (grn, red):
                lut = ch.intensity_map()
                neg.extend(lut.get(a, np.nan) for a in self.neg_control_addresses)
            neg_arr = np.array([x for x in neg if not np.isnan(x)])
            if len(neg_arr):
                pv = detection_p_values(total[keep_idx], neg_arr)
                frac, failed = detection_qc(pv)
                qc.detection_p_fail_fraction = frac
                qc.detection_p_failed = failed
                if failed:
                    qc.flags.append("detection_p_fail")

        sid = sample_id or Path(grn_path).name.replace("_Grn.idat", "").replace(".idat", "")
        return MethylationSample(
            sample_id=sid,
            assay=manifest.key,
            manifest_fingerprint=manifest.fingerprint(),
            genome_build=manifest.genome_build,
            betas=betas,
            m_values=mvals,
            provenance={
                "source": "idat",
                "grn": str(grn_path),
                "red": str(red_path),
                "barcode": grn.barcode or red.barcode,
                "chip_type": grn.chip_type or red.chip_type,
                "exclusions": audit,
                "n_probes_pre_exclusion": len(probe_ids),
                "n_probes_post_exclusion": len(kept),
            },
            qc=qc,
        )

    def ingest_series_matrix(
        self,
        path: str | Path,
        *,
        assay_key: str,
        manifest_version: str | None = None,
    ) -> list[MethylationSample]:
        """Ingest a GEO series matrix for a pinned assay.

        Series matrices carry beta values only (no raw intensities), so
        detection-p QC is unavailable; assay must be supplied by the caller
        and is recorded as provenance.
        """
        sm = read_series_matrix(path)
        manifest = self.manifests[assay_key]
        if manifest_version and manifest_version != manifest.version:
            raise ManifestError(
                f"{path}: requested manifest {assay_key}@{manifest_version} but configured {manifest.fingerprint()}"
            )
        ann = self._annotation(manifest)
        ann_ids = set(ann["probe_id"])
        common = [p for p in sm.betas.index if p in ann_ids]
        if len(common) < 0.5 * len(sm.betas):
            raise ManifestError(
                f"{path}: only {len(common)}/{len(sm.betas)} probes match "
                f"manifest {manifest.fingerprint()} — wrong assay?"
            )

        kept_set, audit = apply_exclusions(set(common), self.exclusions)
        samples = []
        for sid in sm.betas.columns:
            series = sm.betas[sid].reindex(common)
            kidx = [p for p in common if p in kept_set]
            betas = series[kidx].astype(float)
            mvals = np.log2((betas + 1e-4) / (1 - betas + 1e-4))
            qc = QcReport(sample_id=sid)
            sx, xm, ym = sex_check(betas, ann)
            qc.sex_predicted, qc.sex_x_median, qc.sex_y_median = sx, xm, ym
            samples.append(
                MethylationSample(
                    sample_id=sid,
                    assay=manifest.key,
                    manifest_fingerprint=manifest.fingerprint(),
                    genome_build=manifest.genome_build,
                    betas=betas.rename("beta"),
                    m_values=pd.Series(mvals.to_numpy(), index=betas.index, name="m"),
                    provenance={
                        "source": "series_matrix",
                        "geo_accession": sm.geo_accession,
                        "title": sm.title,
                        "exclusions": audit,
                        "n_probes_pre_exclusion": len(common),
                        "n_probes_post_exclusion": len(kidx),
                    },
                    qc=qc,
                )
            )
        return samples

    # -- cohort ------------------------------------------------------------

    def assemble_cohort(self, samples: list[MethylationSample]) -> CohortResult:
        fps = {s.manifest_fingerprint for s in samples}
        if len(fps) > 1:
            raise MixedManifestError(f"cohort mixes manifests: {sorted(fps)} — refusing to combine")
        audits = [s.provenance.get("exclusions") for s in samples]
        audits = [a for a in audits if a]
        # identity check on aligned beta matrix
        mat = self.beta_matrix_aligned(samples)
        identity = sample_identity_check(mat) if mat.shape[1] > 1 else {}
        for s in samples:
            if s.qc and identity.get(s.sample_id):
                s.qc.duplicate_of = identity[s.sample_id]
                s.qc.flags.append("possible_duplicate")
        records = [s.to_record() for s in samples]
        return CohortResult(
            samples=samples,
            manifest_fingerprint=fps.pop() if fps else "",
            exclusions_audit=audits,
            identity_flags=identity,
            records=records,
        )

    @staticmethod
    def beta_matrix_aligned(samples: list[MethylationSample]) -> pd.DataFrame:
        """Probe x sample beta matrix on the intersection of probes."""
        if not samples:
            return pd.DataFrame()
        common = set(samples[0].betas.index)
        for s in samples[1:]:
            common &= set(s.betas.index)
        common = sorted(common)
        return pd.DataFrame({s.sample_id: s.betas.reindex(common) for s in samples})

    @staticmethod
    def write_manifest_json(result: CohortResult, path: str | Path) -> Path:
        """Write the cohort manifest (records + audits) as JSON."""
        path = Path(path)
        payload = {
            "manifest": result.manifest_fingerprint,
            "n_samples": len(result.samples),
            "samples": result.records,
            "exclusions_audit": result.exclusions_audit,
            "identity_flags": result.identity_flags,
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True))
        return path
