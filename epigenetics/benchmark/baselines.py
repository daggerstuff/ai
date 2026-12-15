"""Classical baselines for the epigenetics benchmark (PIX-5236).

A Phase 3 model that cannot beat these has learned nothing. All
predictors share one contract:

    fit(train_beta, *, site_features=None)   # train_beta: features x samples
    predict() -> DataFrame features x samples  # predictions for held-out samples

``site_features`` is an optional features x d matrix of per-site
sequence/context features (CpG density, GC, distance to TSS, repeat
class) used by the ridge and kNN-context baselines.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


class BaselineError(ValueError):
    pass


def _as_beta_frame(mat) -> pd.DataFrame:
    df = mat if isinstance(mat, pd.DataFrame) else pd.DataFrame(mat)
    return df.apply(pd.to_numeric, errors="coerce")


class GlobalMeanBaseline:
    """Predicts the scalar training mean for every feature/sample."""

    name = "global_mean"

    def fit(self, train_beta, *, site_features=None):
        self._site_features = site_features
        self._value = float(np.nanmean(_as_beta_frame(train_beta).to_numpy()))
        self._train = _as_beta_frame(train_beta)
        return self

    def predict(self) -> pd.DataFrame:
        return pd.DataFrame(
            self._value,
            index=self._train.index,
            columns=self._train.columns,
        )


class PerCpGMeanBaseline:
    """Predicts each feature's training mean, broadcast to held-out samples."""

    name = "per_cpg_mean"

    def fit(self, train_beta, *, site_features=None):
        self._site_features = site_features
        self._train = _as_beta_frame(train_beta)
        self._profile = self._train.mean(axis=1)
        return self

    def predict(self, sample_columns=None) -> pd.DataFrame:
        cols = sample_columns if sample_columns is not None else self._train.columns
        return pd.DataFrame(
            np.repeat(self._profile.to_numpy()[:, None], len(cols), axis=1),
            index=self._train.index,
            columns=cols,
        )


class SampleKNNBaseline:
    """kNN over samples in methylation space.

    Distance between samples is computed on shared observed CpGs;
    prediction is the distance-weighted mean of the k nearest training
    samples' beta vectors. Captures sample-level structure (cell type,
    donor) without any sequence model.
    """

    name = "sample_knn"

    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, train_beta, *, site_features=None):
        self._site_features = site_features
        self._train = _as_beta_frame(train_beta)
        return self

    def predict(self, query_beta, *, sample_columns=None) -> pd.DataFrame:
        """Predict held-out samples given their observed beta values.

        ``query_beta``: features x query-samples with NaN where unobserved.
        Only features observed in both train and query contribute to
        distance; predictions are emitted for all features.
        """
        train = self._train
        query = _as_beta_frame(query_beta)
        shared = train.index.intersection(query.index)
        if len(shared) == 0:
            raise BaselineError("no shared features between train and query")
        t_mat = train.loc[shared].to_numpy(dtype=float).T  # samples x features
        q_mat = query.loc[shared].to_numpy(dtype=float).T
        preds = np.empty((len(train.index), len(query.columns)))
        k = min(self.k, t_mat.shape[0])
        for qi in range(q_mat.shape[0]):
            mask = ~np.isnan(q_mat[qi])
            if mask.sum() == 0:
                preds[:, qi] = train.mean(axis=1).to_numpy()
                continue
            d = np.sqrt(np.mean((t_mat[:, mask] - q_mat[qi, mask]) ** 2, axis=1))
            nn = np.argsort(d)[:k]
            w = 1.0 / np.maximum(d[nn], 1e-6)
            preds[:, qi] = (train.to_numpy()[:, nn] * w).sum(axis=1) / w.sum()
        cols = sample_columns if sample_columns is not None else query.columns
        return pd.DataFrame(preds, index=train.index, columns=cols)


class FeatureRidgeBaseline:
    """Multi-output ridge regression: site features -> beta profile.

    Fits one ridge per output dimension via sklearn's multi-output
    support: X is n_sites x d sequence features, Y is n_sites x n_train
    samples (each site's beta across training samples). Prediction for a
    held-out site gives its expected beta vector across the training
    cohort — the classical 'sequence -> methylation' bar.
    """

    name = "feature_ridge"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, train_beta, *, site_features=None):
        if site_features is None:
            raise BaselineError("FeatureRidgeBaseline requires site_features")
        feats = _as_beta_frame(site_features)
        beta = _as_beta_frame(train_beta)
        shared = feats.index.intersection(beta.index)
        x_sites = feats.loc[shared].to_numpy(dtype=float)
        y_mat = beta.loc[shared].to_numpy(dtype=float)
        self._model = Ridge(alpha=self.alpha)
        self._model.fit(x_sites, y_mat)
        self._features = feats
        self._train = beta
        return self

    def predict_sites(self, site_index) -> pd.DataFrame:
        """Predict beta vectors (train-cohort columns) for given sites."""
        x_sites = self._features.loc[site_index].to_numpy(dtype=float)
        y_pred = self._model.predict(x_sites)
        return pd.DataFrame(y_pred, index=site_index, columns=self._train.columns)


class DistanceDecayBaseline:
    """Exponential distance-decay baseline for architecture/insulation
    tasks: signal ~ a * exp(-d / L) + c, fit by least squares on binned
    distances. The honest bar for 'does the model learn anything beyond
    polymer physics'."""

    name = "distance_decay"

    def __init__(self, n_bins: int = 20):
        self.n_bins = n_bins

    def fit_decay(self, distances: np.ndarray, signal: np.ndarray) -> dict:
        """Fit decay curve; returns {a, L, c} parameters."""
        d = np.asarray(distances, dtype=float)
        s = np.asarray(signal, dtype=float)
        order = np.argsort(d)
        d, s = d[order], s[order]
        bins = np.array_split(np.arange(len(d)), self.n_bins)
        bd = np.array([d[b].mean() for b in bins if len(b)])
        bs = np.array([s[b].mean() for b in bins if len(b)])
        # grid search L (robust, no scipy curve_fit dependency issues)
        best = None
        for length in np.logspace(0, 7, 200):
            x_mat = np.column_stack([np.exp(-bd / length), np.ones_like(bd)])
            coef, *_ = np.linalg.lstsq(x_mat, bs, rcond=None)
            pred = x_mat @ coef
            sse = float(np.sum((bs - pred) ** 2))
            if best is None or sse < best[0]:
                best = (sse, float(coef[0]), float(length), float(coef[1]))
        _, a, length, c = best
        return {"a": a, "L": length, "c": c}

    def predict_decay(self, params: dict, distances: np.ndarray) -> np.ndarray:
        return params["a"] * np.exp(-np.asarray(distances, dtype=float) / params["L"]) + params["c"]


BASELINES = {
    "global_mean": GlobalMeanBaseline,
    "per_cpg_mean": PerCpGMeanBaseline,
    "sample_knn": SampleKNNBaseline,
    "feature_ridge": FeatureRidgeBaseline,
    "distance_decay": DistanceDecayBaseline,
}
