"""Per-residue features from force (and optional velocity) trajectories, in one pass.

Feature groups (column names and units in COLUMNS; `describe_columns` writes them out):

- QC: virial ratio per residue (should be ~1).
- Translational stiffness: covariance of the residue force SUM / kT, i.e. the average
  Hessian for rigid translation of the residue. Trace, anisotropy in a local N-CA-C
  frame, and orientation of the stiffest axis relative to CA->CB.
- Positional fluctuation and the local-to-effective stiffness ratio
  <|dF|^2><|dR|^2>/(3kT)^2 >= 1 (mixes anisotropy, coupling to collective motion and
  anharmonicity; not a pure anharmonicity measure).
- Distribution shape: Mardia multivariate excess kurtosis of residue force (local
  frame) and of position (aligned frame); 0 for a Gaussian.
- Coupling network: blocks of the full force covariance / kT between residues
  (direct mechanical coupling): total, long-range fraction, effective partner count,
  betweenness centrality.
- Force PCA: participation in the stiffest collective force modes.
- Side-chain torsions: chi1/chi2 torsional stiffness, torque kurtosis, |<tau>| z-score
  (QC: should be ~0), angle spread.
- Force autocorrelation (contiguous frames): decorrelation time, positive-lobe
  integral, negative-lobe depth and time.
- Optional velocity spectrum: fraction of residue velocity power per frequency band.
- Optional slow modes from a coordinate PCA->TICA result: participation, amplitude,
  and the slow mean force (regression of block-averaged forces onto the ICs).

Equal-time features use every `sample_stride`-th frame; time-correlation features use
every frame. All features are also computed on each half of the trajectory, and the
between-half correlation across residues is reported as a stability check.
"""
import logging
from dataclasses import dataclass, field
from typing import Optional

import MDAnalysis as mda
import numpy as np

from .decomposition import ComponentResult
from .residue_forces import (KB, ChiCalculator, ChiTorques, _alignment_correction,
                             find_chi_torsions)
from .trajectory import SiteReader, frame_range, kabsch

logger = logging.getLogger(__name__)

_trapezoid = getattr(np, "trapezoid", None) or np.trapz   # NumPy < 2.0 fallback

ID_COLUMNS = ["segid", "resid", "resname", "terminus"]

# name: (units, description)
COLUMNS = {
    "virial_ratio": ("1", "observed / expected <dR.F> virial; QC, should be ~1"),
    "virial_sem": ("1", "standard error of virial_ratio (10 contiguous chunks)"),
    "stiff_trace": ("kcal/mol/A^2", "trace of <dF dF^T>/kT for the residue force sum"),
    "stiff_max_frac": ("1", "largest eigenvalue / trace of the stiffness tensor (1/3 = isotropic)"),
    "stiff_fa": ("1", "fractional anisotropy of the stiffness tensor (0 = isotropic)"),
    "stiff_axis_cb_cos": ("1", "|cos| between stiffest axis and CA->CB, in the local N-CA-C frame (NaN for Gly)"),
    "pos_msf": ("A^2", "<|dR|^2> of the residue mean position, aligned frame"),
    "stiffness_ratio": ("1", "<|dF|^2><|dR|^2>/(3kT)^2; local vs effective stiffness (>=1)"),
    "force_kurtosis": ("1", "Mardia excess kurtosis of the residue force (local frame); 0 = Gaussian"),
    "pos_kurtosis": ("1", "Mardia excess kurtosis of residue position; <0 flat/multimodal, >0 heavy tails"),
    "coupling_total": ("kcal/mol/A^2", "sqrt(sum_j ||<dF_i dF_j^T>||^2)/kT over other residues, noise-debiased"),
    "coupling_longrange_frac": ("1", "share of squared coupling to residues > seq_cut apart or in other segments"),
    "coupling_partners": ("1", "effective number of significant coupling partners (participation ratio; 0 if none)"),
    "coupling_betweenness": ("1", "weighted betweenness on the significant-coupling network (needs networkx)"),
    "stiff_mode_participation": ("1", "share of the top-k force PCA modes (stiffest directions) on this residue"),
    "chi1_stiffness": ("kcal/mol/rad^2", "<tau^2>/kT for chi1"),
    "chi1_kurtosis": ("1", "excess kurtosis of the chi1 torque"),
    "chi1_mean_z": ("1", "<tau>/SEM for chi1; QC, |z| >> 3 means poor equilibration"),
    "chi1_circstd": ("deg", "circular standard deviation of the chi1 angle"),
    "chi2_stiffness": ("kcal/mol/rad^2", "<tau^2>/kT for chi2"),
    "chi2_kurtosis": ("1", "excess kurtosis of the chi2 torque"),
    "chi2_mean_z": ("1", "<tau>/SEM for chi2; QC"),
    "chi2_circstd": ("deg", "circular standard deviation of the chi2 angle"),
    "facf_t0": ("ps", "first zero crossing of the residue force autocorrelation"),
    "facf_int": ("ps", "integral of the normalized force ACF up to its zero crossing"),
    "facf_lobe": ("1", "minimum of the normalized force ACF after the zero crossing (cage rebound)"),
    "facf_lobe_t": ("ps", "time of facf_lobe"),
    "slow_participation": ("1", "eigenvalue-weighted share of the slow coordinate modes (sums to 1)"),
    "slow_amplitude": ("A^2", "sum of squared 1-sigma slow-mode pattern amplitudes"),
    "slow_mean_force": ("kcal/mol/A", "magnitude of block-averaged force change per 1 sigma of the slow ICs"),
}


# ------------------------------------------------------------------------- topology

@dataclass
class ResidueTable:
    ids: dict                 # ID_COLUMNS -> list
    resindex: np.ndarray      # universe residue indices, row order
    idx_n: np.ndarray         # universe atom indices of N, CA, C, CB (CB = -1 if absent)
    idx_ca: np.ndarray
    idx_c: np.ndarray
    idx_cb: np.ndarray
    seq_sep: np.ndarray       # (N, N); large across segments

    @property
    def n(self) -> int:
        return len(self.resindex)


def residue_table(sites: SiteReader) -> ResidueTable:
    residues = [a.residue for a in sites.sites]       # one CA per residue, row order

    def index(res, name):
        sel = res.atoms.select_atoms(f"name {name}")
        return int(sel[0].index) if len(sel) == 1 else -1

    seg = [r.segment.segid for r in residues]
    resid = np.array([r.resid for r in residues])
    term = []
    for i in range(len(residues)):
        first = i == 0 or seg[i - 1] != seg[i]
        last = i == len(residues) - 1 or seg[i + 1] != seg[i]
        term.append("N" if first else "C" if last else "")
    idx = {name: np.array([index(r, name) for r in residues]) for name in ("N", "CA", "C", "CB")}
    if (idx["N"] < 0).any() or (idx["C"] < 0).any():
        raise ValueError("Every residue needs N, CA and C atoms for its local frame")
    same = np.equal.outer(seg, seg)
    sep = np.where(same, np.abs(np.subtract.outer(resid, resid)), 10 ** 6)
    return ResidueTable(
        ids={"segid": seg, "resid": list(resid), "resname": [r.resname for r in residues],
             "terminus": term},
        resindex=np.array([r.resindex for r in residues]),
        idx_n=idx["N"], idx_ca=idx["CA"], idx_c=idx["C"], idx_cb=idx["CB"], seq_sep=sep)


def local_frames(X: np.ndarray, tab: ResidueTable) -> np.ndarray:
    """(N, 3, 3) rotation per residue; columns: CA->C, in-plane normal, plane normal."""
    u = X[tab.idx_c] - X[tab.idx_ca]
    v = X[tab.idx_n] - X[tab.idx_ca]
    e1 = u / np.linalg.norm(u, axis=1, keepdims=True)
    e3 = np.cross(u, v)
    e3 /= np.linalg.norm(e3, axis=1, keepdims=True)
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3], axis=2)


# ------------------------------------------------------------- time-series helpers

class SegmentSpectra:
    """Per-site ACF or PSD of 3-vectors over contiguous segments, kept per half."""

    def __init__(self, n_sites: int, segment: int, mid_frame: int, kind: str,
                 max_lag: Optional[int] = None):
        self.kind, self.segment, self.mid = kind, segment, mid_frame
        self.max_lag = max_lag
        self.buf = np.empty((segment, n_sites, 3))
        self.fill = 0
        self.first = self.last = None
        size = max_lag if kind == "acf" else segment // 2 + 1
        self.acc = np.zeros((2, size, n_sites))
        self.count = np.zeros(2, dtype=int)

    def add(self, values: np.ndarray, frame: int) -> None:
        if self.fill and frame != self.last + 1:
            self.fill = 0                                   # gap: restart the segment
        if self.fill == 0:
            self.first = frame
        self.buf[self.fill] = values
        self.fill += 1
        self.last = frame
        if self.fill == self.segment:
            self._flush()

    def _flush(self) -> None:
        S = self.segment
        seg = self.buf - self.buf.mean(axis=0)
        if self.kind == "acf":
            f = np.fft.rfft(seg, 2 * S, axis=0)
            c = np.fft.irfft((f * f.conj()).real.sum(-1), 2 * S, axis=0)[:self.max_lag]
            c /= (S - np.arange(self.max_lag))[:, None]
        else:
            f = np.fft.rfft(seg * np.hanning(S)[:, None, None], axis=0)
            c = (np.abs(f) ** 2).sum(-1)
        h = 0 if self.first < self.mid else 1
        self.acc[h] += c
        self.count[h] += 1
        self.fill = 0

    def mean(self, halves=(0, 1)) -> Optional[np.ndarray]:
        n = self.count[list(halves)].sum()
        return self.acc[list(halves)].sum(0) / n if n else None


def acf_features(acf: Optional[np.ndarray], n_sites: int, dt: float) -> dict:
    keys = ["facf_t0", "facf_int", "facf_lobe", "facf_lobe_t"]
    out = {k: np.full(n_sites, np.nan) for k in keys}
    if acf is None:
        return out
    acf = acf / acf[0]
    for j in range(n_sites):
        neg = np.nonzero(acf[:, j] < 0)[0]
        if len(neg) == 0:
            continue
        z = neg[0]
        # linear interpolation of the crossing; trapezoid integral up to it
        t0 = (z - 1 + acf[z - 1, j] / (acf[z - 1, j] - acf[z, j])) * dt
        lobe = z + np.argmin(acf[z:, j])
        out["facf_t0"][j] = t0
        out["facf_int"][j] = _trapezoid(acf[:z, j], dx=dt) if z > 1 else 0.0
        out["facf_lobe"][j] = acf[lobe, j]
        out["facf_lobe_t"][j] = lobe * dt
    return out


def band_names(edges) -> list:
    def fmt(x):
        return "nyq" if x is None or np.isinf(x) else f"{x:g}"
    return [f"vdos_{fmt(lo)}_{fmt(hi)}THz" for lo, hi in zip(edges[:-1], edges[1:])]


def psd_features(psd: Optional[np.ndarray], n_sites: int, dt: float, segment: int,
                 edges) -> dict:
    names = band_names(edges)
    if psd is None:
        return {k: np.full(n_sites, np.nan) for k in names}
    freq = np.fft.rfftfreq(segment, dt)                      # THz for dt in ps
    total = psd[1:].sum(axis=0)
    out = {}
    for name, lo, hi in zip(names, edges[:-1], edges[1:]):
        hi = np.inf if hi is None else hi
        m = (freq > 0) & (freq >= lo) & (freq < hi)
        out[name] = psd[m].sum(axis=0) / total
    return out


class SlowModeForces:
    """Slow-mode participation from a coordinate PCA->TICA result, and the slow mean
    force: block-averaged aligned forces regressed onto the same ICs."""

    def __init__(self, result: ComponentResult, n_slow: int, n_sites: int):
        p = result.params
        if p.get("quantity") != "coordinates" or not p.get("residue"):
            raise ValueError("--slow-modes needs a residue-mode coordinate analysis result")
        if result.patterns.shape[0] != 3 * n_sites:
            raise ValueError(f"Slow-mode result has {result.patterns.shape[0] // 3} sites, "
                             f"this system has {n_sites}")
        if result.lag_frames is None:
            raise ValueError("--slow-modes needs a TICA or PCA->TICA result")
        self.r, self.k, self.n = result, min(n_slow, result.n_components), n_sites
        self.block = int(p["block"])
        self.first = int(result.frames[0])
        self.acc = np.zeros((len(result.frames), 3 * n_sites))
        self.cnt = np.zeros(len(result.frames), dtype=int)

    def add(self, F_al: np.ndarray, frame: int) -> None:
        if frame < self.first:
            return
        j = (frame - self.first) // self.block
        if j < len(self.cnt):
            self.acc[j] += F_al.ravel()
            self.cnt[j] += 1

    def features(self) -> dict:
        r, k, N = self.r, self.k, self.n
        amp2 = (r.patterns[:, :k].reshape(N, 3, k) ** 2).sum(axis=1)
        w = np.clip(r.eigenvalues[:k], 0, None)
        part = amp2 @ w
        out = {"slow_participation": part / part.sum() if part.sum() > 0 else part * np.nan,
               "slow_amplitude": amp2.sum(axis=1),
               "slow_mean_force": np.full(N, np.nan)}
        ok = self.cnt == self.block
        if ok.sum() < 10:
            logger.warning("Only %d complete blocks overlap the slow-mode result; "
                           "slow_mean_force not computed", ok.sum())
            return out
        Fb = self.acc[ok] / self.block
        Y = r.projections[ok, :k]
        Yc, Fc = Y - Y.mean(axis=0), Fb - Fb.mean(axis=0)
        B = Fc.T @ Yc / (Yc ** 2).sum(axis=0) * Yc.std(axis=0, ddof=1)   # per 1 sigma
        out["slow_mean_force"] = np.sqrt((B.reshape(N, 3, k) ** 2).sum(axis=(1, 2)))
        return out


# --------------------------------------------------------------- equal-time features

def _mardia_excess(d: np.ndarray) -> np.ndarray:
    """Mardia multivariate kurtosis minus its Gaussian value (15 in 3D), per site."""
    cov = np.einsum("tni,tnj->nij", d, d) / len(d)
    inv = np.linalg.inv(cov)
    m = np.einsum("tni,nij,tnj->tn", d, inv, d)
    return (m ** 2).mean(axis=0) - 15.0


def _betweenness(K: np.ndarray) -> np.ndarray:
    """Weighted betweenness on the significant-coupling graph (distance = 1/weight)."""
    try:
        import networkx as nx
    except ImportError:
        return np.full(len(K), np.nan)
    if not (K > 0).any():
        return np.zeros(len(K))
    G = nx.from_numpy_array(K)
    for _, _, d in G.edges(data=True):
        d["dist"] = 1.0 / d["weight"]
    bc = nx.betweenness_centrality(G, weight="dist")
    return np.array([bc[i] for i in range(len(K))])


def equal_time_features(F_al, P_al, F_loc, cb_loc, tab: ResidueTable, kT: float,
                        seq_cut: int, n_stiff_modes: int, edge_z: float):
    """Features from sampled frames. Returns (columns dict, arrays dict)."""
    n, N, _ = F_al.shape
    F_al, P_al, F_loc = (np.asarray(a, dtype=np.float64) for a in (F_al, P_al, F_loc))
    dF, dP, dL = F_al - F_al.mean(0), P_al - P_al.mean(0), F_loc - F_loc.mean(0)
    f2 = (dF ** 2).sum(-1).mean(0)
    msf = (dP ** 2).sum(-1).mean(0)

    K_loc = np.einsum("tni,tnj->nij", dL, dL) / (n - 1) / kT
    w, V = np.linalg.eigh(K_loc)                                  # ascending
    fa = np.sqrt(1.5 * ((w - w.mean(1, keepdims=True)) ** 2).sum(1) / (w ** 2).sum(1))
    cols = {
        "stiff_trace": f2 * n / (n - 1) / kT,
        "stiff_max_frac": w[:, 2] / w.sum(1),
        "stiff_fa": fa,
        "stiff_axis_cb_cos": np.abs(np.einsum("ni,ni->n", V[:, :, 2], cb_loc)),
        "pos_msf": msf,
        "stiffness_ratio": f2 * msf / (3 * kT) ** 2,
        "force_kurtosis": _mardia_excess(dL),
        "pos_kurtosis": _mardia_excess(dP),
    }

    # Full force covariance / kT: diagonal blocks are self stiffness, off-diagonal blocks
    # are direct mechanical coupling between residues. Norms of noisy blocks are biased
    # upward, and summed over all residues the bias swamps sparse couplings. So:
    # - S_ij, an unbiased estimate of ||block_ij||^2, is the elementwise product of the
    #   covariance blocks from two independent halves of the data (zero-mean noise);
    # - per-residue totals sum S before any clipping, so noise cancels across partners;
    # - edges for partner counts and centrality are those significant at z > edge_z, with
    #   the noise scale calibrated from the negative tail of standardized S.
    X = dF.reshape(n, 3 * N)
    C = X.T @ X / (n - 1) / kT

    def blocks(M):
        return M.reshape(N, 3, N, 3).transpose(0, 2, 1, 3)

    A, B = np.array_split(X, 2)
    A, B = A - A.mean(0), B - B.mean(0)
    CA, CB = A.T @ A / (len(A) - 1) / kT, B.T @ B / (len(B) - 1) / kT
    S = (blocks(CA) * blocks(CB)).sum(axis=(2, 3))
    np.fill_diagonal(S, 0.0)
    var = np.diag(C).reshape(N, 3)                       # per-component variances / kT
    q = (var ** 2).sum(axis=1)
    z = S / np.sqrt(np.outer(q, q) / (len(A) * len(B)))  # ~ null-standardized
    off = ~np.eye(N, dtype=bool)
    neg = z[off & (z < 0)]
    scale = np.sqrt((neg ** 2).mean()) if len(neg) else 1.0   # absorbs autocorrelation
    sig = off & (z > edge_z * scale)
    K = np.where(sig, np.sqrt(np.clip(S, 0, None)), 0.0)

    total = S.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cols["coupling_total"] = np.sqrt(np.clip(total, 0, None))
        cols["coupling_longrange_frac"] = np.clip(
            (S * (tab.seq_sep > seq_cut)).sum(1) / total, 0, 1)
        cols["coupling_partners"] = np.where(
            K.sum(1) > 0, K.sum(1) ** 2 / (K ** 2).sum(1), 0.0)
    cols["coupling_betweenness"] = _betweenness(K)
    evals, evecs = np.linalg.eigh(C)
    k = min(n_stiff_modes, 3 * N)
    top = evecs[:, -k:].reshape(N, 3, k)
    cols["stiff_mode_participation"] = (top ** 2).sum(axis=(1, 2)) / k
    return cols, {"coupling": K, "coupling_sq_unbiased": S, "coupling_z": z / scale,
                  "force_pca_eigenvalues": evals[::-1][:max(k, 50)]}


def virial_columns(F_al, P_al, temperature: float, n_chunks: int = 10) -> dict:
    """Residue virial ratio in the aligned frame (see residue_forces.virial_check)."""
    F_al, P_al = np.asarray(F_al, np.float64), np.asarray(P_al, np.float64)
    expected = _alignment_correction(P_al.mean(axis=0))
    denom = -3 * KB * temperature * expected

    def ratio(F, P):
        return ((P * F).sum(-1).mean(0) - (P.mean(0) * F.mean(0)).sum(-1)) / denom

    chunks = [ratio(f, p) for f, p in zip(np.array_split(F_al, n_chunks),
                                          np.array_split(P_al, n_chunks))]
    return {"virial_ratio": ratio(F_al, P_al),
            "virial_sem": np.std(chunks, axis=0, ddof=1) / np.sqrt(n_chunks)}


def chi_columns(torque, angle, labels, torsion_rows, n_rows: int, temperature: float) -> dict:
    cols = {f"chi{c}_{s}": np.full(n_rows, np.nan) for c in (1, 2)
            for s in ("stiffness", "kurtosis", "mean_z", "circstd")}
    if not labels:
        return cols
    st = ChiTorques(labels, torque, angle, np.arange(len(torque)), temperature).compute_stats()
    for j, (row, chi) in enumerate(torsion_rows):
        cols[f"chi{chi}_stiffness"][row] = st["stiffness"][j]
        cols[f"chi{chi}_kurtosis"][row] = st["excess_kurtosis"][j]
        cols[f"chi{chi}_mean_z"][row] = st["mean_z"][j]
        cols[f"chi{chi}_circstd"][row] = st["angle_circstd"][j]
    return cols


# ----------------------------------------------------------------------- extraction

@dataclass
class FeatureResult:
    ids: dict
    columns: dict                       # feature name -> (N,) array
    half_columns: list                  # [dict, dict] for the two halves
    arrays: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def stability(self) -> list:
        """Pearson and Spearman correlation across residues between the two halves."""
        rows = []

        def rank(x):
            return np.argsort(np.argsort(x)).astype(float)

        for name in self.columns:
            a, b = self.half_columns[0].get(name), self.half_columns[1].get(name)
            if a is None or b is None:
                continue
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() < 5 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
                rows.append((name, int(m.sum()), np.nan, np.nan))
                continue
            rows.append((name, int(m.sum()), np.corrcoef(a[m], b[m])[0, 1],
                         np.corrcoef(rank(a[m]), rank(b[m]))[0, 1]))
        return rows

    def write_tsv(self, path) -> None:
        names = list(self.columns)
        with open(path, "w") as fh:
            fh.write("\t".join(ID_COLUMNS + names) + "\n")
            for i in range(len(self.ids["resid"])):
                ids = [str(self.ids[c][i]) for c in ID_COLUMNS]
                vals = [f"{self.columns[c][i]:.6g}" for c in names]
                fh.write("\t".join(ids + vals) + "\n")

    def write_columns(self, path) -> None:
        with open(path, "w") as fh:
            fh.write("column\tunits\tdescription\n")
            for c in ID_COLUMNS:
                fh.write(f"{c}\t\tresidue identifier\n")
            for c in self.columns:
                units, desc = COLUMNS.get(c, ("1", "fraction of residue velocity power in "
                                                   "this band (aliasing above Nyquist)"))
                fh.write(f"{c}\t{units}\t{desc}\n")

    def write_stability(self, path) -> None:
        with open(path, "w") as fh:
            fh.write("column\tn\tpearson_halves\tspearman_halves\n")
            for name, n, p, s in self.stability():
                fh.write(f"{name}\t{n}\t{p:.4f}\t{s:.4f}\n")


def extract_features(force_u: mda.Universe, coord_u: mda.Universe, selection: str, *,
                     start: int = 0, stop=None, sample_stride: int = 10,
                     coord_stride: int = 1, temperature: float = 300.0,
                     dt_ps: Optional[float] = None, acf: bool = True,
                     acf_max_lag_ps: float = 6.0, acf_segment: int = 4096,
                     vel_u: Optional[mda.Universe] = None, vdos_edges=(0, 1, 3, None),
                     slow_result: Optional[ComponentResult] = None, n_slow: int = 5,
                     n_stiff_modes: int = 10, seq_cut: int = 4,
                     edge_z: float = 4.0, chis=(1, 2)) -> FeatureResult:
    kT = KB * temperature
    frc = SiteReader(force_u, selection, True, "sum")
    pos = SiteReader(coord_u, selection, True, "mean")
    vel = SiteReader(vel_u, selection, True, "mean") if vel_u is not None else None
    tab = residue_table(pos)
    N = tab.n

    n_total = len(force_u.trajectory)
    start, stop = frame_range(n_total, start, stop)
    if (stop - 1) * coord_stride >= len(coord_u.trajectory):
        raise ValueError("Coordinate trajectory is too short for this frame range")
    if vel_u is not None and len(vel_u.trajectory) < stop:
        raise ValueError("Velocity trajectory is shorter than the force trajectory")
    dt = dt_ps if dt_ps is not None else force_u.trajectory.dt
    mid = start + (stop - start) // 2

    coord_u.trajectory[0]
    ref = pos()                      # same reference as build_features (frame 0)

    need_all = acf or vel is not None or slow_result is not None
    step = 1 if need_all else sample_stride
    segment = min(acf_segment, 2 ** int(np.log2(max(2, (stop - start) // 2))))
    max_lag = min(int(round(acf_max_lag_ps / dt)) + 1, segment // 2)
    facf = SegmentSpectra(N, segment, mid, "acf", max_lag) if acf else None
    vpsd = SegmentSpectra(N, segment, mid, "psd") if vel is not None else None
    slow = SlowModeForces(slow_result, n_slow, N) if slow_result is not None else None

    torsions = find_chi_torsions(coord_u, selection, chis)[0] if chis else []
    chi = ChiCalculator(torsions) if torsions else None
    row_of = {ri: i for i, ri in enumerate(tab.resindex)}
    torsion_rows = [(row_of[t.resindex], t.chi) for t in torsions]

    n_s = len(range(start, stop, sample_stride))
    F_al_s = np.empty((n_s, N, 3), np.float32)
    P_al_s = np.empty((n_s, N, 3), np.float32)
    F_loc_s = np.empty((n_s, N, 3), np.float32)
    tau_s = np.empty((n_s, len(torsions)))
    ang_s = np.empty((n_s, len(torsions)))
    has_cb = tab.idx_cb >= 0
    cb_acc = np.zeros((N, 3))

    logger.info("Reading frames %d-%d (step %d; sampling every %d for equal-time "
                "features; dt = %.4g ps)", start, stop, step, sample_stride, dt)
    for i, ts in enumerate(force_u.trajectory[start:stop:step]):
        f = ts.frame
        coord_u.trajectory[f * coord_stride]
        P, F = pos(), frc()
        R, cp, cr = kabsch(P, ref)
        F_al = F @ R
        if facf is not None:
            facf.add(F_al, f)
        if vpsd is not None:
            vel_u.trajectory[f]
            vpsd.add(vel() @ R, f)
        if slow is not None:
            slow.add(F_al, f)
        if (f - start) % sample_stride == 0:
            k = (f - start) // sample_stride
            X = coord_u.atoms.positions.astype(np.float64)
            Q = local_frames(X, tab)
            F_al_s[k], P_al_s[k] = F_al, (P - cp) @ R + cr
            F_loc_s[k] = np.einsum("ni,nij->nj", F, Q)
            cb = X[tab.idx_cb[has_cb]] - X[tab.idx_ca[has_cb]]
            cb = np.einsum("ni,nij->nj", cb, Q[has_cb])
            cb_acc[has_cb] += cb / np.linalg.norm(cb, axis=1, keepdims=True)
            if chi is not None:
                tau_s[k], ang_s[k] = chi(X, force_u.atoms.positions.astype(np.float64))
        if i and i % 20000 == 0:
            logger.info("  frame %d", f)

    cb_loc = np.full((N, 3), np.nan)
    cb_loc[has_cb] = cb_acc[has_cb] / np.linalg.norm(cb_acc[has_cb], axis=1, keepdims=True)

    def compute(sl, halves):
        cols, arrays = equal_time_features(F_al_s[sl], P_al_s[sl], F_loc_s[sl], cb_loc, tab,
                                           kT, seq_cut, n_stiff_modes, edge_z)
        cols = {**virial_columns(F_al_s[sl], P_al_s[sl], temperature), **cols}
        cols.update(chi_columns(tau_s[sl], ang_s[sl], [t.label for t in torsions],
                                torsion_rows, N, temperature))
        if facf is not None:
            cols.update(acf_features(facf.mean(halves), N, dt))
        if vpsd is not None:
            cols.update(psd_features(vpsd.mean(halves), N, dt, segment, vdos_edges))
        return cols, arrays

    columns, arrays = compute(slice(None), (0, 1))
    halves = [compute(slice(0, n_s // 2), (0,))[0], compute(slice(n_s // 2, None), (1,))[0]]
    if slow is not None:
        columns.update(slow.features())
    if facf is not None and facf.mean() is not None:
        arrays["force_acf"] = facf.mean() / facf.mean()[0]
        arrays["force_acf_lag_ps"] = np.arange(max_lag) * dt
    if vpsd is not None and vpsd.mean() is not None:
        arrays["velocity_psd"] = vpsd.mean()
        arrays["velocity_psd_freq_THz"] = np.fft.rfftfreq(segment, dt)

    meta = {"n_residues": N, "n_sampled_frames": n_s, "dt_ps": dt, "frames": [start, stop],
            "n_chi_torsions": len(torsions), "acf_segment": segment, "acf_max_lag": max_lag,
            "acf_segments_per_half": facf.count.tolist() if facf else None,
            "median_virial_ratio": float(np.nanmedian(columns["virial_ratio"]))}
    if facf is not None and facf.count.min() == 0:
        logger.warning("A trajectory half has no complete ACF segment; reduce --acf-segment")
    logger.info("Extracted %d features for %d residues; median virial ratio %.3f",
                len(columns), N, meta["median_virial_ratio"])
    return FeatureResult(tab.ids, columns, halves, arrays, meta)
