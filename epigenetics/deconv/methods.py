"""Reference-based deconvolution methods.

Bulk beta at a site is approximately the proportion-weighted mean of
the constituent cell types' betas. Both methods solve for proportions
on the simplex; ``regularized_deconvolve`` adds an L2 pull toward the
uniform prior, which stabilises estimates when the reference panel is
incomplete or collinear.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from epigenetics.deconv.panel import ReferencePanel


def _sample_labels(bulk, n: int) -> pd.Index:
    if isinstance(bulk, pd.DataFrame):
        return bulk.columns
    return pd.Index([f"sample_{i}" for i in range(n)])


def _to_bulk(bulk, panel: ReferencePanel) -> np.ndarray:
    """Align a bulk beta vector/matrix to panel sites; returns (n_sites, n_samples)."""
    if isinstance(bulk, pd.DataFrame):
        shared = panel.sites
        missing = [s for s in shared if s not in bulk.index]
        if missing:
            raise ValueError(f"bulk missing {len(missing)} panel sites (e.g. {missing[:3]})")
        mat = bulk.loc[shared].to_numpy(dtype=float)
    else:
        arr = np.asarray(bulk, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.shape[0] != len(panel.sites):
            raise ValueError(f"bulk has {arr.shape[0]} rows, panel has {len(panel.sites)} sites")
        mat = arr
    if np.isnan(mat).any():
        raise ValueError("bulk contains NaN")
    return mat


def _normalize(props: np.ndarray) -> np.ndarray:
    """Project raw NNLS weights onto the simplex (clip negatives, sum to 1)."""
    props = np.clip(props, 0.0, None)
    total = props.sum()
    if total <= 0:
        return np.full(props.shape, 1.0 / props.shape[0])
    return props / total


def nnls_deconvolve(bulk, panel: ReferencePanel) -> pd.DataFrame:
    """Constrained NNLS per sample, proportions normalised to sum 1.

    ``bulk``: sites x samples (DataFrame indexed like the panel, or a
    raw array in panel-site order). Returns samples x cell_types.
    """
    mat = _to_bulk(bulk, panel)
    x = panel.matrix  # sites x types
    out = np.zeros((mat.shape[1], x.shape[1]))
    for j in range(mat.shape[1]):
        coef, _ = nnls(x, mat[:, j])
        out[j] = _normalize(coef)
    labels = _sample_labels(bulk, mat.shape[1])
    cols = pd.Index(panel.cell_types, name="cell_type")
    return pd.DataFrame(out, index=labels, columns=cols)


def regularized_deconvolve(bulk, panel: ReferencePanel, *, lam: float = 0.05) -> pd.DataFrame:
    """NNLS with an L2 penalty toward the uniform proportion prior.

    Solved as NNLS on the augmented system [X; sqrt(lam) I] w = [y; 0]
    plus a small ridge target: the uniform prior enters as an extra
    pseudo-observation row so proportions shrink toward 1/K rather than
    0 when the reference is uninformative.
    """
    mat = _to_bulk(bulk, panel)
    x = panel.matrix
    k = x.shape[1]
    ridge_scale = np.sqrt(lam)
    x_aug = np.vstack([x, ridge_scale * np.eye(k)])
    uniform = np.full(k, 1.0 / k)
    out = np.zeros((mat.shape[1], k))
    for j in range(mat.shape[1]):
        y_aug = np.concatenate([mat[:, j], ridge_scale * uniform])
        coef, _ = nnls(x_aug, y_aug)
        out[j] = _normalize(coef)
    labels = _sample_labels(bulk, mat.shape[1])
    cols = pd.Index(panel.cell_types, name="cell_type")
    return pd.DataFrame(out, index=labels, columns=cols)
