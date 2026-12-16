"""Diffusion-map pseudotime for single-cell trajectories (PIX-5247).

kNN graph -> Gaussian kernel affinities -> normalized graph Laplacian
eigenmaps -> diffusion-map coordinates -> pseudotime oriented from a
root cell. This is a documented simplification of Haghverdi-style DPT:
pseudotime is the position along the dominant diffusion component,
which is exact for tree-like 1D manifolds and degrades gracefully on
branches (reported, not hidden).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

EPSILON = 1e-12


def standardize(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    return (x - mu) / sd


def pca(x: np.ndarray, n_components: int = 20) -> np.ndarray:
    x = standardize(x)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:n_components].T


def knn_affinity(x: np.ndarray, k: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric Gaussian kNN affinity matrix and neighbor indices."""
    n = x.shape[0]
    k = min(k, n - 1)
    tree = cKDTree(x)
    dist, idx = tree.query(x, k=k + 1)
    dist, idx = dist[:, 1:], idx[:, 1:]  # drop self
    sigma = dist[:, -1:] + EPSILON  # local bandwidth = k-th neighbor distance
    w = np.exp(-0.5 * (dist / sigma) ** 2)

    rows = np.repeat(np.arange(n), k)
    cols = idx.ravel()
    vals = w.ravel()
    w_mat = np.zeros((n, n))
    np.add.at(w_mat, (rows, cols), vals)
    w_mat = np.maximum(w_mat, w_mat.T)  # symmetrize (max of directed affinities)
    return w_mat, idx


def diffusion_embedding(w: np.ndarray, t: int = 1, n_components: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Diffusion map: eigenpairs of the normalized Laplacian.

    Returns (eigenvalues_desc, coords) where coords[:, i] is the i-th
    nontrivial diffusion component scaled by lambda_i^t.
    """
    d = w.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    s_mat = w * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]
    evals, evecs = np.linalg.eigh(s_mat)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    # skip the trivial constant eigenvector (index 0)
    evals_nt = evals[1 : n_components + 1]
    evecs_nt = evecs[:, 1 : n_components + 1]
    coords = evecs_nt * (np.maximum(evals_nt, 0.0) ** t)[None, :]
    return evals_nt, coords


@dataclass(frozen=True)
class PseudotimeConfig:
    """Options for diffusion pseudotime."""

    k: int = 15
    root_idx: int | None = None
    orient_by: np.ndarray | None = None
    n_pcs: int = 20
    t: int = 1


def diffusion_pseudotime(
    x: np.ndarray,
    config: PseudotimeConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pseudotime per cell plus the diffusion embedding used.

    The dominant diffusion component has arbitrary sign; orientation
    is fixed by ``orient_by`` (e.g. known developmental stage or an
    early-marker score) so pseudotime increases along it. ``root_idx``
    optionally pins the root cell explicitly. With neither, orientation
    is arbitrary and callers must not interpret direction.
    """
    cfg = config or PseudotimeConfig()
    x_pca = pca(x, n_components=cfg.n_pcs)
    w_mat, _ = knn_affinity(x_pca, k=cfg.k)
    _, coords = diffusion_embedding(w_mat, t=cfg.t)
    if coords.shape[1] == 0:
        raise ValueError("diffusion embedding produced no components")

    psi1 = coords[:, 0].copy()
    if cfg.orient_by is not None:
        if spearmanr(psi1, cfg.orient_by).statistic < 0:
            psi1 = -psi1
    else:
        root_idx = cfg.root_idx if cfg.root_idx is not None else int(np.argmin(psi1))
        if psi1[root_idx] > np.median(psi1):
            psi1 = -psi1
    pt = psi1 - psi1.min()
    pt = pt / pt.max() if pt.max() > 0 else pt
    return pt, coords


def ordering_correlation(pt_a: np.ndarray, pt_b: np.ndarray) -> float:
    """Spearman rank correlation between two pseudotime assignments."""
    return float(spearmanr(pt_a, pt_b).statistic)
