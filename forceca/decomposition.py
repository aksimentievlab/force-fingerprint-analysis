"""PCA, TICA and PCA-then-TICA with a common result type.

Patterns are computed the same way for every method: by regressing the centered
data onto each component's projection. For TICA this equals C00 @ m_i (the
"activation pattern" of the linear filter m_i), it is independent of deeptime's
scaling option and internals, and it works when epsilon truncates C00. For
PCA-then-TICA the regression uses the full data, so patterns are always in the
original feature space. Patterns are scaled to one standard deviation of the
component, so they have the units of the input data and are comparable across
modes and methods.
"""
import ast
import json
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ComponentResult:
    method: str
    mean: np.ndarray            # (n_features,)
    patterns: np.ndarray        # (n_features, k): change in data per +1 sigma of component
    component_std: np.ndarray   # (k,)
    eigenvalues: np.ndarray     # PCA: variances. TICA: autocorrelations at the lag
    projections: np.ndarray     # (n_frames, k)
    frames: np.ndarray          # raw frame index of each projection row
    lag_frames: Optional[int] = None   # TICA lag in raw trajectory frames
    params: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    @property
    def n_components(self) -> int:
        return self.patterns.shape[1]

    def timescales(self) -> Optional[np.ndarray]:
        """Implied timescales in raw trajectory frames (TICA only)."""
        if self.lag_frames is None:
            return None
        with np.errstate(divide="ignore"):
            return -self.lag_frames / np.log(np.abs(self.eigenvalues))

    def save(self, path) -> None:
        np.savez_compressed(
            path, method=self.method, mean=self.mean, patterns=self.patterns,
            component_std=self.component_std, eigenvalues=self.eigenvalues,
            projections=self.projections, frames=self.frames,
            lag_frames=-1 if self.lag_frames is None else self.lag_frames,
            params=np.array(repr(sorted(self.params.items()))),
            provenance=np.array(json.dumps(self.provenance, default=str)),
        )

    @classmethod
    def load(cls, path) -> "ComponentResult":
        d = np.load(path, allow_pickle=False)
        lag = int(d["lag_frames"])
        return cls(method=str(d["method"]), mean=d["mean"], patterns=d["patterns"],
                   component_std=d["component_std"], eigenvalues=d["eigenvalues"],
                   projections=d["projections"], frames=d["frames"],
                   lag_frames=None if lag < 0 else lag,
                   params=dict(ast.literal_eval(str(d["params"]))),
                   provenance=(json.loads(str(d["provenance"]))
                               if "provenance" in d.files else {}))


def _patterns_from_projections(Xc: np.ndarray, Y: np.ndarray):
    Yc = Y - Y.mean(axis=0)
    ss = (Yc ** 2).sum(axis=0)
    coeffs = Xc.T @ Yc / ss                      # least-squares data change per unit of y
    std = np.sqrt(ss / (len(Yc) - 1))
    return coeffs * std, std


def _check_sampling(n_frames: int, n_features: int, method: str) -> None:
    if n_frames < 5 * n_features:
        logger.warning(
            "%s: %d frames for %d features. Covariance estimates will be noisy%s. "
            "Consider --residue or pca_then_tica with a smaller --n-pca.",
            method, n_frames, n_features,
            " and C00 is rank-deficient" if n_frames <= n_features else "")


def _lag_rows(lag_frames: int, stride: int, n_rows: int) -> int:
    if lag_frames % stride:
        raise ValueError(f"lag ({lag_frames}) must be a multiple of block/stride ({stride})")
    lag_rows = lag_frames // stride
    if lag_rows < 1 or lag_rows >= n_rows // 2:
        raise ValueError(f"lag of {lag_rows} rows is unusable for {n_rows} rows")
    return lag_rows


def _pca_basis(Xc: np.ndarray, n_pca: int) -> np.ndarray:
    """Top n_pca principal axes as columns, (n_features, n_pca)."""
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    n_pca = min(n_pca, len(s))
    retained = (s[:n_pca] ** 2).sum() / (s ** 2).sum()
    logger.info("PCA pre-reduction to %d components retains %.1f%% of variance",
                n_pca, 100 * retained)
    return Vt[:n_pca].T


def _fit_tica_transform(X: np.ndarray, lag_rows: int, dim: int, epsilon: float,
                        n_pca: Optional[int]) -> tuple[Callable, np.ndarray]:
    """Fit (optionally PCA-reduced) TICA; return data -> IC projection and eigenvalues."""
    from deeptime.decomposition import TICA

    mean = X.mean(axis=0)
    Xc = X - mean
    V = _pca_basis(Xc, n_pca) if n_pca else None
    Z = Xc @ V if V is not None else Xc
    _check_sampling(len(Z), Z.shape[1], "TICA" if V is None else "PCA->TICA")
    if dim > Z.shape[1]:
        logger.info("Requested %d components but TICA input has %d dimensions; using %d",
                    dim, Z.shape[1], Z.shape[1])
        dim = Z.shape[1]

    # scaling=None: projections are unit-variance ICs. epsilon > 0 discards
    # near-null directions of C00 (e.g. those removed by alignment).
    # deeptime orders ICs by |eigenvalue|, so strongly anticorrelated (oscillatory)
    # directions outrank slow ones and can push them out of a truncated model.
    # Fit all dimensions, then keep the most positive eigenvalues (slowest) first.
    model = TICA(lagtime=lag_rows, dim=None, epsilon=epsilon,
                 scaling=None).fit(Z).fetch_model()
    n_out = model.transform(Z[:2]).shape[1]
    eig_all = np.asarray(model.singular_values)[:n_out]
    order = np.argsort(-eig_all)[:dim]
    n_neg = int((eig_all < 0).sum())
    if n_neg:
        logger.info("%d of %d TICA eigenvalues are negative (anticorrelated at this lag); "
                    "most negative: %s", n_neg, n_out, np.round(np.sort(eig_all)[:5], 3))

    def transform(data: np.ndarray) -> np.ndarray:
        d = data - mean
        return model.transform(d @ V if V is not None else d)[:, order]

    return transform, eig_all[order]


def fit_pca(X: np.ndarray, n_components: int, frames: np.ndarray,
            device: str = "cpu", params: Optional[dict] = None) -> ComponentResult:
    import torch
    from torch_pca import PCA

    _check_sampling(*X.shape, "PCA")
    mean = X.mean(axis=0)
    Xc = X - mean
    pca = PCA(n_components=n_components)
    Y = pca.fit_transform(torch.from_numpy(Xc).to(device)).cpu().numpy()

    patterns, std = _patterns_from_projections(Xc, Y)
    variances = std ** 2
    total = (Xc ** 2).sum() / (len(Xc) - 1)
    logger.info("PCA cumulative variance ratio (first 10): %s",
                np.round(np.cumsum(variances / total)[:10], 3))
    return ComponentResult("pca", mean, patterns, std, variances, Y, frames,
                           params=params or {})


def fit_tica(X: np.ndarray, lag_frames: int, stride: int, n_components: int,
             frames: np.ndarray, epsilon: float = 1e-6, n_pca: Optional[int] = None,
             params: Optional[dict] = None) -> ComponentResult:
    """TICA on a single trajectory, optionally after PCA reduction to n_pca dimensions.

    lag_frames is in raw trajectory frames and must be a multiple of stride
    (the block size), because each row of X represents stride raw frames.
    """
    lag_rows = _lag_rows(lag_frames, stride, len(X))
    transform, eig = _fit_tica_transform(X, lag_rows, n_components, epsilon, n_pca)
    Y = transform(X)
    k = Y.shape[1]
    if k < min(n_components, n_pca or n_components):
        logger.warning("TICA returned %d components; C00 rank was limited", k)

    mean = X.mean(axis=0)
    patterns, std = _patterns_from_projections(X - mean, Y)
    method = "tica" if n_pca is None else "pca_then_tica"
    result = ComponentResult(method, mean, patterns, std, eig[:k], Y, frames,
                             lag_frames=lag_frames, params=params or {})
    logger.info("%s lag %d frames; eigenvalues (first 10): %s", method, lag_frames,
                np.round(eig[:10], 4))
    logger.info("Implied timescales in frames (first 10): %s",
                np.round(result.timescales()[:10], 1))
    if np.any(eig[:k] <= 0):
        logger.warning("Some kept ICs have eigenvalue <= 0: no slow (positively "
                       "autocorrelated) structure in those directions at this lag")
    return result


def heldout_autocorrelation(X: np.ndarray, lag_frames: int, stride: int,
                            n_components: int, epsilon: float = 1e-6,
                            n_pca: Optional[int] = None) -> np.ndarray:
    """Fit on the first half, evaluate on the second.

    Returns (k, 2): lag autocorrelation of each IC on the training half and on the
    held-out half. ICs whose held-out value collapses relative to training are overfit
    (or reflect behaviour that is not reproduced within the trajectory).
    """
    train, test = np.array_split(X, 2)
    lag_rows = _lag_rows(lag_frames, stride, len(train))
    transform, _ = _fit_tica_transform(train, lag_rows, n_components, epsilon, n_pca)
    out = []
    for data in (train, test):
        Y = transform(data)
        Y = Y - Y.mean(axis=0)
        out.append((Y[:-lag_rows] * Y[lag_rows:]).mean(axis=0) / Y.var(axis=0))
    return np.column_stack(out)
