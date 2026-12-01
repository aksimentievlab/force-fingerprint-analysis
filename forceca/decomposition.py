"""PCA and TICA with a common result type.

Patterns are computed the same way for both methods: by regressing the centered
data onto each component's projection. For TICA this equals C00 @ m_i (the
"activation pattern" of the linear filter m_i), it is independent of deeptime's
scaling option and internals, and it works when epsilon truncates C00.
Patterns are scaled to one standard deviation of the component, so they have
the units of the input data and are comparable across modes and methods.
"""
import logging
from dataclasses import dataclass, field
from typing import Optional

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
        )

    @classmethod
    def load(cls, path) -> "ComponentResult":
        d = np.load(path, allow_pickle=False)
        lag = int(d["lag_frames"])
        import ast
        return cls(method=str(d["method"]), mean=d["mean"], patterns=d["patterns"],
                   component_std=d["component_std"], eigenvalues=d["eigenvalues"],
                   projections=d["projections"], frames=d["frames"],
                   lag_frames=None if lag < 0 else lag,
                   params=dict(ast.literal_eval(str(d["params"]))))


def _patterns_from_projections(Xc: np.ndarray, Y: np.ndarray):
    Yc = Y - Y.mean(axis=0)
    ss = (Yc ** 2).sum(axis=0)
    coeffs = Xc.T @ Yc / ss                      # least-squares data change per unit of y
    std = np.sqrt(ss / (len(Yc) - 1))
    return coeffs * std, std


def _check_sampling(X: np.ndarray, method: str) -> None:
    n_frames, n_features = X.shape
    if n_frames < 5 * n_features:
        logger.warning(
            "%s: %d frames for %d features. Covariance estimates will be noisy%s. "
            "Consider --residue or a PCA pre-reduction.", method, n_frames, n_features,
            " and C00 is rank-deficient" if n_frames <= n_features else "")


def fit_pca(X: np.ndarray, n_components: int, frames: np.ndarray,
            device: str = "cpu", params: Optional[dict] = None) -> ComponentResult:
    import torch
    from torch_pca import PCA

    _check_sampling(X, "PCA")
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


def fit_tica(X: np.ndarray, lag_frames: int, block: int, n_components: int,
             frames: np.ndarray, epsilon: float = 1e-6,
             params: Optional[dict] = None) -> ComponentResult:
    """TICA on a single trajectory.

    lag_frames is in raw trajectory frames and must be a multiple of block,
    because X holds every block-th frame.
    """
    from deeptime.decomposition import TICA

    if lag_frames % block:
        raise ValueError(f"lag ({lag_frames}) must be a multiple of block ({block})")
    lag_rows = lag_frames // block
    if lag_rows < 1 or lag_rows >= len(X) // 2:
        raise ValueError(f"lag of {lag_rows} rows is unusable for {len(X)} rows")

    _check_sampling(X, "TICA")
    mean = X.mean(axis=0)
    Xc = X - mean
    # scaling=None: projections are unit-variance ICs. epsilon > 0 discards
    # near-null directions of C00 (e.g. those removed by alignment).
    model = TICA(lagtime=lag_rows, dim=n_components, epsilon=epsilon,
                 scaling=None).fit(Xc).fetch_model()
    Y = model.transform(Xc)
    k = Y.shape[1]
    if k < n_components:
        logger.warning("TICA returned %d components (requested %d); C00 rank was limited",
                       k, n_components)

    patterns, std = _patterns_from_projections(Xc, Y)
    eig = np.asarray(model.singular_values[:k])
    result = ComponentResult("tica", mean, patterns, std, eig, Y, frames,
                             lag_frames=lag_frames, params=params or {})
    logger.info("TICA lag %d frames; eigenvalues (first 10): %s", lag_frames,
                np.round(eig[:10], 4))
    logger.info("Implied timescales in frames (first 10): %s",
                np.round(result.timescales()[:10], 1))
    if np.any(eig[:k] < 0):
        logger.warning("Negative TICA eigenvalues: those components are noise at this lag")
    return result
