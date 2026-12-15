"""Epigenetic age clock reimplementations (PIX-5237).

Four published clocks, vendored as coefficient tables under ``data/``:

- ``horvath2013`` — Horvath 2013 pan-tissue clock, 353 CpGs, piecewise
  log/linear anti-transform (adult pivot at 20y).
- ``hannum2013`` — Hannum 2013 blood clock, 71 markers (69 ``cg*`` plus
  two legacy ``ch.*`` probe names), plain linear predictor.
- ``phenoage2018`` — Levine 2018 PhenoAge, 513 CpGs, plain linear
  predictor outputting age in years.
- ``grimage2019`` — GrimAge-style surrogate (biolearn merged DNAm
  surrogate coefficients, ~1030 CpGs) with ``age`` and ``female``
  covariates. Outputs the biolearn GrimAge score; treated as an
  age-equivalent for benchmarking, see docs/research/epigenetics/
  07-age-clocks.md for what that does and does not mean.

Coefficient provenance: epigenetics/clocks/data/SOURCES.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

ADULT_AGE = 20.0
MIN_COVERAGE = 0.5


def anti_trafo(x: float, adult_age: float = ADULT_AGE) -> float:
    """Horvath's piecewise inverse age transform (meffonym ``anti.trafo``)."""
    if x < 0:
        return (1 + adult_age) * math.exp(x) - 1
    return (1 + adult_age) * x + adult_age


@dataclass(frozen=True)
class ClockModel:
    """A linear methylation age clock.

    ``cpg_coefs`` maps probe ID -> coefficient (beta-value scale).
    ``covariate_coefs`` maps covariate name (``age``, ``female``) ->
    coefficient for clocks that take non-methylation inputs.
    ``intercept`` is the model intercept. ``transform`` is ``"identity"``
    or ``"anti_trafo"``.
    """

    name: str
    citation: str
    cpg_coefs: dict[str, float]
    intercept: float
    covariate_coefs: dict[str, float]
    transform: str = "identity"

    @property
    def n_cpgs(self) -> int:
        return len(self.cpg_coefs)

    def predict(
        self,
        beta: pd.DataFrame,
        covariates: pd.DataFrame | None = None,
        *,
        min_coverage: float = MIN_COVERAGE,
    ) -> pd.Series:
        """Predict age-equivalent score per sample.

        ``beta``: probes x samples DataFrame of beta values (0..1).
        ``covariates``: samples x covariates DataFrame for clocks that
        require them (e.g. grimage needs ``age`` and ``female``).

        Missing clock CpGs are dropped from the predictor (matching the
        reference implementations' intersect behaviour); a sample whose
        observed clock probes fall below ``min_coverage`` gets NaN.
        Covariate-missing samples get NaN for covariate clocks.
        """
        present = [p for p in self.cpg_coefs if p in beta.index]
        if not present or not self.n_cpgs:
            return pd.Series(np.nan, index=beta.columns, dtype=float)

        sub = beta.loc[present].astype(float)
        weights = np.array([self.cpg_coefs[p] for p in present])
        linear = float(self.intercept) + sub.mul(weights, axis=0).sum(axis=0)

        for cov, coef in self.covariate_coefs.items():
            if covariates is None or cov not in covariates.columns:
                linear = linear * np.nan
                break
            vals = covariates.reindex(beta.columns)[cov].astype(float)
            linear = linear + coef * vals.to_numpy()

        linear = pd.Series(linear, index=beta.columns)
        if self.transform == "anti_trafo":
            linear = linear.map(anti_trafo)
        elif self.transform != "identity":
            raise ValueError(f"unknown transform {self.transform!r}")

        # Coverage is per sample: a probe present in the index but missing a
        # value for one sample contributes nothing to that sample's sum, so
        # the gate counts observed values rather than index hits.
        observed = sub.notna().sum(axis=0).reindex(beta.columns).fillna(0)
        coverage = observed / self.n_cpgs
        return linear.where(coverage >= min_coverage)


def _load_coef_csv(path: Path) -> tuple[float, dict[str, float], dict[str, float]]:
    """Parse a ``pred.var,coef`` table -> (intercept, cpg_coefs, covar_coefs)."""
    df = pd.read_csv(path)
    intercept = 0.0
    cpg_coefs: dict[str, float] = {}
    covar_coefs: dict[str, float] = {}
    covariate_names = {"age", "female"}
    for _, row in df.iterrows():
        name = str(row.iloc[0]).strip().lower().lstrip("(").rstrip(")")
        coef = float(row.iloc[1])
        if name == "intercept":
            intercept = coef
        elif name in covariate_names:
            covar_coefs[name] = coef
        else:
            cpg_coefs[str(row.iloc[0])] = coef
    return intercept, cpg_coefs, covar_coefs


_CLOCK_SPECS = {
    "horvath2013": ("horvath2013.csv", "Horvath 2013, Genome Biology 14:R115"),
    "hannum2013": ("hannum2013.csv", "Hannum 2013, Molecular Cell 49:359-367"),
    "phenoage2018": ("phenoage2018.csv", "Levine 2018, Aging 10:573"),
    "grimage2019": ("grimage2019.csv", "Lu 2019 GrimAge via biolearn merged DNAm surrogates"),
}

_TRANSFORMS = {
    "horvath2013": "anti_trafo",
    "hannum2013": "identity",
    "phenoage2018": "identity",
    "grimage2019": "identity",
}

_CACHE: dict[str, ClockModel] = {}


def load_clock(name: str) -> ClockModel:
    """Load a clock by name; raises KeyError listing valid names."""
    if name in _CACHE:
        return _CACHE[name]
    if name not in _CLOCK_SPECS:
        raise KeyError(f"unknown clock {name!r}; expected one of {sorted(_CLOCK_SPECS)}")
    filename, citation = _CLOCK_SPECS[name]
    intercept, cpg_coefs, covar_coefs = _load_coef_csv(DATA_DIR / filename)
    model = ClockModel(
        name=name,
        citation=citation,
        cpg_coefs=cpg_coefs,
        intercept=intercept,
        covariate_coefs=covar_coefs,
        transform=_TRANSFORMS[name],
    )
    _CACHE[name] = model
    return model


def list_clocks() -> list[str]:
    return sorted(_CLOCK_SPECS)
