"""Controls and covariate ablations for clock stress tests (PIX-5243).

The composition-only control is the bar every clock must beat: a ridge
regression from estimated cell-type proportions to chronological age,
evaluated with leave-one-group-out predictions so the control cannot
memorise its own cohort. ``residualize_on_covariates`` removes the
covariate-explainable component of every feature, which is how the
composition ablation is applied to the beta matrix before rescoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from epigenetics.clocks.evaluate import evaluate_clock


@dataclass
class CompositionControl:
    """Ridge regression age ~ cell-type proportions.

    ``fit`` learns on the provided samples; ``predict`` scores new
    proportion frames. ``loco_predictions`` refits per held-out group
    and returns out-of-fold predictions indexed like the input — the
    honest estimate of what composition alone explains.
    """

    alpha: float = 1.0
    _models: dict = field(default_factory=dict, repr=False)

    @staticmethod
    def _design(props: pd.DataFrame) -> np.ndarray:
        # sklearn's Ridge carries its own intercept; no ones column here.
        return props.to_numpy(dtype=float)

    def fit(self, props: pd.DataFrame, ages: pd.Series) -> CompositionControl:
        mask = ages.notna()
        x = self._design(props.loc[mask])
        y = ages.loc[mask].to_numpy(dtype=float)
        model = Ridge(alpha=self.alpha)
        model.fit(x, y)
        self._models["full"] = model
        return self

    def predict(self, props: pd.DataFrame) -> pd.Series:
        if "full" not in self._models:
            raise ValueError("CompositionControl not fitted; call fit() first")
        x = self._design(props)
        pred = self._models["full"].predict(x)
        return pd.Series(pred, index=props.index, dtype=float)

    def loco_predictions(
        self,
        props: pd.DataFrame,
        ages: pd.Series,
        groups: pd.Series,
    ) -> pd.Series:
        """Out-of-fold predictions: fit on all groups but one, predict it."""
        out = pd.Series(np.nan, index=props.index, dtype=float)
        for group in sorted(groups.dropna().unique()):
            held = groups == group
            train = ~held & ages.notna()
            if not train.any():
                continue
            model = Ridge(alpha=self.alpha)
            model.fit(self._design(props.loc[train]), ages.loc[train].to_numpy(dtype=float))
            out.loc[held] = model.predict(self._design(props.loc[held]))
        return out

    @staticmethod
    def metrics(pred: pd.Series, ages: pd.Series) -> dict:
        return evaluate_clock(pred, ages)


def residualize_on_covariates(
    mat: pd.DataFrame,
    covariates: pd.DataFrame,
) -> pd.DataFrame:
    """Remove the covariate-explainable part of every feature.

    ``mat``: features x samples. ``covariates``: samples x covariates
    (numeric; an intercept column is added automatically). Each feature
    is regressed on the covariates across samples and the residuals are
    returned in the same orientation. Features are residualised jointly
    via one least-squares solve on the transposed matrix.
    """
    cov = covariates.reindex(mat.columns)
    if cov.isna().any().any():
        raise ValueError("covariates contain missing values for some samples")
    design = np.column_stack([np.ones(len(cov)), cov.to_numpy(dtype=float)])
    y = mat.to_numpy(dtype=float).T  # samples x features
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    return pd.DataFrame(resid.T, index=mat.index, columns=mat.columns)


def residualize_vector(y: pd.Series, covariates: pd.DataFrame) -> pd.Series:
    """Residual of a single sample-level vector on covariates.

    Prediction-level counterpart to ``residualize_on_covariates``: used
    to ask whether a clock's *output* still predicts age after the
    composition-explainable part is removed.
    """
    cov = covariates.reindex(y.index)
    if cov.isna().any().any():
        raise ValueError("covariates contain missing values for some samples")
    design = np.column_stack([np.ones(len(cov)), cov.to_numpy(dtype=float)])
    vals = y.to_numpy(dtype=float)
    coef, *_ = np.linalg.lstsq(design, vals, rcond=None)
    resid = vals - design @ coef
    return pd.Series(resid, index=y.index, dtype=float)
