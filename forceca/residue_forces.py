"""Force diagnostics on raw (unaligned) frames: virial check and side-chain chi torques.

Both quantities are invariant to global rotation, so no alignment is used.
Units assume NAMD output: positions in Angstrom, forces in kcal/mol/Angstrom.
Forces and positions must come from the same time step; if the coordinate DCD holds
time-averaged positions, expect small deviations, which the virial check will show.
"""
import logging
from collections import deque
from dataclasses import dataclass, field

import MDAnalysis as mda
import numpy as np

from .trajectory import SiteReader, frame_range

logger = logging.getLogger(__name__)

KB = 0.0019872041  # kcal/mol/K


def _paired_frames(force_u, coord_u, start, stop, stride, coord_stride):
    """Iterate over force frames, moving the coordinate trajectory along with them."""
    start, stop = frame_range(len(force_u.trajectory), start, stop)
    n_coord = len(coord_u.trajectory)
    if (stop - 1) * coord_stride >= n_coord:
        raise ValueError(f"Force frame {stop - 1} needs coordinate frame "
                         f"{(stop - 1) * coord_stride}, but only {n_coord} exist")
    for ts in force_u.trajectory[start:stop:stride]:
        coord_u.trajectory[ts.frame * coord_stride]
        yield ts.frame


def _chunk_index(n: int, n_chunks: int) -> np.ndarray:
    return np.minimum(np.arange(n) * n_chunks // n, n_chunks - 1)


def _n_frames(n_total, start, stop, stride) -> int:
    start, stop = frame_range(n_total, start, stop)
    return len(range(start, stop, stride))


# ----------------------------------------------------------------------------- virial

@dataclass
class VirialResult:
    labels: list
    ratio: np.ndarray             # observed / expected; should be ~1
    ratio_sem: np.ndarray         # standard error from contiguous chunks
    expected: np.ndarray          # <dp_i . f_i> / (-3 kT) predicted for this geometry
    mean_force_ratio: np.ndarray  # |<f_i>| / sqrt(<|f_i|^2>) in the aligned frame
    n_frames: int
    temperature: float
    level: str

    def summary(self, n_worst: int = 5) -> str:
        r = self.ratio
        worst = np.argsort(-np.abs(r - 1))[:n_worst]
        return (f"Virial check ({self.level}, {self.n_frames} frames, T={self.temperature} K): "
                f"median ratio {np.median(r):.3f}, 5-95% range "
                f"[{np.percentile(r, 5):.3f}, {np.percentile(r, 95):.3f}], "
                f"{np.mean(np.abs(r - 1) < 2 * self.ratio_sem):.0%} within 2 SEM of 1, "
                f"median SEM {np.median(self.ratio_sem):.3f}\n  largest deviations: "
                + ", ".join(f"{self.labels[i]} {r[i]:.3f}+-{self.ratio_sem[i]:.3f}"
                            for i in worst))

    def save(self, path) -> None:
        with open(path, "w") as fh:
            fh.write(f"# virial ratio = <dp_i . f_i> / (-3 kT * expected_i), aligned frame; "
                     f"T={self.temperature} K, level={self.level}, frames={self.n_frames}\n")
            fh.write("# label ratio sem expected mean_force_ratio\n")
            for row in zip(self.labels, self.ratio, self.ratio_sem, self.expected,
                           self.mean_force_ratio):
                fh.write(row[0] + " " + " ".join(f"{v:.4f}" for v in row[1:]) + "\n")


def _alignment_correction(ref: np.ndarray) -> np.ndarray:
    """Expected <dp_i . f_i> / (-3 kT) after removing translation and rotation.

    Integration by parts gives <dp_i . f_i> = -kT * div_i(dp_i), and the divergence is
    3 minus what the alignment removes: 3/N for the centre and r_i^T K_i r_i-type
    terms for rotation, with r_i the site's position in the (unweighted) reference.
    The losses sum to 6 over all sites, i.e. the 6 rigid-body degrees of freedom.
    """
    r = ref - ref.mean(axis=0)
    N = len(r)
    inertia = (r ** 2).sum() * np.eye(3) - r.T @ r          # unweighted, as in Kabsch
    inv = np.linalg.inv(inertia)
    # tr([r_i]x^T I^-1 [r_i]x) = |r_i|^2 tr(I^-1) - r_i^T I^-1 r_i
    rot = (r ** 2).sum(axis=1) * np.trace(inv) - np.einsum("ij,jk,ik->i", r, inv, r)
    return 1 - 1 / N - rot / 3


def virial_check(force_u: mda.Universe, coord_u: mda.Universe, selection: str,
                 level: str = "residue", start: int = 0, stop=None, stride: int = 1,
                 coord_stride: int = 1, temperature: float = 300.0,
                 n_chunks: int = 10) -> VirialResult:
    """Check the equipartition virial <dp_i . f_i> = -3 kT * expected_i for every site.

    level='residue': p_i = mean position of residue i's atoms, f_i = SUM of its forces;
    constraint forces within a residue (e.g. SHAKE on X-H bonds) cancel at this level.
    level='atom': per atom; constrained atoms are expected to deviate.

    Each frame is aligned on the sites (rotation for forces, rotation + translation for
    positions) and dp_i = p_i - <p_i>. The lab-frame identity <(R_i - R_c) . F_i> =
    -3 kT (1 - 1/N) is exact but useless in practice: the static offset R_i - R_c times
    force noise swamps the 3 kT signal. Using the covariance in the aligned frame removes
    that, at the cost of a small, computable geometric correction (expected_i, about
    1 - O(1/N)); ratio = observed / expected should then be 1 within its SEM.

    Deviations point to: time-averaged rather than instantaneous forces or positions,
    thermostat (Langevin) forces in the output, missing force terms, wrong units or
    temperature, positions and forces from different steps, or molecules broken by PBC.
    """
    from .trajectory import kabsch

    if level not in ("residue", "atom"):
        raise ValueError("level must be 'residue' or 'atom'")
    residue = level == "residue"
    pos = SiteReader(coord_u, selection, residue, "mean")
    frc = SiteReader(force_u, selection, residue, "sum")
    N = pos.n_sites
    n = _n_frames(len(force_u.trajectory), start, stop, stride)
    n_chunks = max(2, min(n_chunks, n // 2))
    chunk = _chunk_index(n, n_chunks)

    s_pf = np.zeros((n_chunks, N))        # sums of p.f, p, f per chunk
    s_p = np.zeros((n_chunks, N, 3))
    s_f = np.zeros((n_chunks, N, 3))
    counts = np.zeros(n_chunks)
    f_sq = np.zeros(N)
    s_p_all = np.zeros((N, 3))
    ref = None
    for i, _ in enumerate(_paired_frames(force_u, coord_u, start, stop, stride,
                                         coord_stride)):
        if i in (0, n - 1) and pos.max_residue_spread() > 15.0:
            logger.warning("A residue spans >15 A: molecules may be broken by periodic "
                           "wrapping, which invalidates the virial check")
        P, F = pos(), frc()
        if ref is None:
            ref = P - P.mean(axis=0)
        R, cp, cr = kabsch(P, ref)
        P = (P - cp) @ R
        F = F @ R
        c = chunk[i]
        s_pf[c] += (P * F).sum(axis=1)
        s_p[c] += P
        s_f[c] += F
        counts[c] += 1
        f_sq += (F ** 2).sum(axis=1)

    def cov(pf, p, f, m):                 # <p.f> - <p>.<f>
        return pf / m - (p / m * f / m).sum(axis=-1)

    expected = _alignment_correction(s_p.sum(axis=0) / counts.sum())
    denom = -3 * KB * temperature * expected
    total = cov(s_pf.sum(0), s_p.sum(0), s_f.sum(0), counts.sum()) / denom
    per_chunk = np.array([cov(s_pf[c], s_p[c], s_f[c], counts[c])
                          for c in range(n_chunks)]) / denom
    result = VirialResult(
        labels=pos.labels, ratio=total,
        ratio_sem=per_chunk.std(axis=0, ddof=1) / np.sqrt(n_chunks),
        expected=expected,
        mean_force_ratio=np.linalg.norm(s_f.sum(0) / n, axis=1) / np.sqrt(f_sq / n),
        n_frames=n, temperature=temperature, level=level)
    logger.info(result.summary())
    return result


# ------------------------------------------------------------------------- chi torques

HIS_NAMES = ("HIS", "HSD", "HSE", "HSP", "HID", "HIE", "HIP")
NO_CHI1 = {"GLY", "ALA", "PRO"}
# gamma atom: defines chi1 (N-CA-CB-G) and the chi2 rotation axis (CB->G)
GAMMA = {"SER": ["OG"], "THR": ["OG1"], "CYS": ["SG"], "VAL": ["CG1"], "ILE": ["CG1"]}
# delta atom: defines chi2 (CA-CB-G-D); residues absent here have no heavy-atom chi2
DELTA = {"ARG": ["CD"], "ASN": ["OD1"], "ASP": ["OD1"], "GLN": ["CD"], "GLU": ["CD"],
         "ILE": ["CD", "CD1"], "LEU": ["CD1"], "LYS": ["CD"], "MET": ["SD"],
         "PHE": ["CD1"], "TRP": ["CD1"], "TYR": ["CD1"],
         **{h: ["ND1"] for h in HIS_NAMES}}


@dataclass
class ChiTorsion:
    label: str
    chi: int
    resindex: int          # universe residue index
    axis: tuple            # (a, b): rotation about a->b, moving atoms on b's side
    dihedral: tuple        # 4 atom indices defining the chi angle
    moving: np.ndarray     # universe atom indices rotated by this torsion


def _first(residue, names):
    for name in names:
        sel = residue.atoms.select_atoms(f"name {name}")
        if len(sel) == 1:
            return sel[0]
    return None


def _moving_side(residue, a, b):
    """Atoms reachable from b without passing through a, if confined to the residue."""
    in_res = set(residue.atoms.indices)
    seen, queue = {b.index}, deque([b])
    while queue:
        atom = queue.popleft()
        for nb in atom.bonded_atoms:
            if nb.index == a.index or nb.index in seen:
                continue
            if nb.index not in in_res:
                return None          # ring back to backbone (Pro) or disulfide
            seen.add(nb.index)
            queue.append(nb)
    seen.discard(b.index)            # on the axis: contributes no torque
    return np.array(sorted(seen))


def find_chi_torsions(universe: mda.Universe, selection: str, chis=(1, 2)):
    """Return (torsions, skipped). Requires bonds in the topology (PSF has them)."""
    torsions, skipped = [], []
    for res in universe.select_atoms(selection).residues:
        name = res.resname
        if name in NO_CHI1:
            continue
        lab = f"{res.segment.segid}:{name}{res.resid}"
        N_, CA, CB = (_first(res, [n]) for n in ("N", "CA", "CB"))
        G = _first(res, GAMMA.get(name, ["CG"]))
        if any(x is None for x in (N_, CA, CB, G)):
            skipped.append((lab, "missing N/CA/CB/gamma atom"))
            continue
        specs = []
        if 1 in chis:
            specs.append((1, (CA, CB), (N_, CA, CB, G)))
        if 2 in chis and name in DELTA:
            D = _first(res, DELTA[name])
            if D is None:
                skipped.append((f"{lab}:chi2", "missing delta atom"))
            else:
                specs.append((2, (CB, G), (CA, CB, G, D)))
        for chi, (a, b), dih in specs:
            moving = _moving_side(res, a, b)
            if moving is None:
                skipped.append((f"{lab}:chi{chi}", "side chain bonded outside residue"))
                continue
            torsions.append(ChiTorsion(f"{lab}:chi{chi}", chi, int(res.resindex),
                                       (a.index, b.index),
                                       tuple(x.index for x in dih), moving))
    logger.info("Found %d chi torsions; skipped %d", len(torsions), len(skipped))
    for lab, why in skipped:
        logger.debug("  skipped %s: %s", lab, why)
    return torsions, skipped


def _dihedral(p0, p1, p2, p3) -> np.ndarray:
    """IUPAC dihedral angles in degrees, vectorized over the first axis."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    v = b0 - (b0 * b1n).sum(1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(1, keepdims=True) * b1n
    x = (v * w).sum(1)
    y = (np.cross(b1n, v) * w).sum(1)
    return np.degrees(np.arctan2(y, x))


@dataclass
class ChiTorques:
    labels: list
    torque: np.ndarray        # (n_frames, n_torsions), kcal/mol/rad; = -dU/dchi
    angle: np.ndarray         # (n_frames, n_torsions), degrees
    frames: np.ndarray
    temperature: float
    stats: dict = field(default_factory=dict)

    def compute_stats(self, n_chunks: int = 10) -> dict:
        t = self.torque
        n_chunks = max(2, min(n_chunks, len(t) // 2))
        chunk_means = np.array([c.mean(axis=0) for c in np.array_split(t, n_chunks)])
        sem = chunk_means.std(axis=0, ddof=1) / np.sqrt(n_chunks)
        tc = t - t.mean(axis=0)
        var = (tc ** 2).mean(axis=0)
        self.stats = dict(
            mean=t.mean(axis=0),                       # exactly 0 in equilibrium
            mean_z=t.mean(axis=0) / sem,               # |z| >> 3 suggests a problem
            rms=np.sqrt((t ** 2).mean(axis=0)),
            stiffness=(t ** 2).mean(axis=0) / (KB * self.temperature),  # kcal/mol/rad^2
            excess_kurtosis=(tc ** 4).mean(axis=0) / var ** 2 - 3,
            angle_circstd=np.degrees(np.sqrt(-2 * np.log(np.abs(
                np.exp(1j * np.radians(self.angle)).mean(axis=0))))),
        )
        return self.stats

    def save(self, prefix: str) -> None:
        if not self.stats:
            self.compute_stats()
        np.savez_compressed(f"{prefix}.chi.npz", labels=np.array(self.labels),
                            torque=self.torque.astype(np.float32),
                            angle=self.angle.astype(np.float32), frames=self.frames,
                            temperature=self.temperature, **self.stats)
        keys = list(self.stats)
        with open(f"{prefix}.chi.txt", "w") as fh:
            fh.write(f"# chi torques, T={self.temperature} K, {len(self.frames)} frames; "
                     "torque in kcal/mol/rad, stiffness = <tau^2>/kT in kcal/mol/rad^2\n")
            fh.write("# label " + " ".join(keys) + "\n")
            for j, lab in enumerate(self.labels):
                fh.write(lab + " " + " ".join(f"{self.stats[k][j]:.4f}" for k in keys) + "\n")


class ChiCalculator:
    """Per-frame chi torques and angles for a fixed set of torsions.

    tau = e . sum_i (r_i - r_b) x F_i over moving atoms, e = unit(r_b - r_a). Bond and
    angle forces drop out (the rotation preserves them), as do forces internal to the
    moving group; <tau^2> = kT <d2U/dchi2> exactly. Sign: tau = -dU/dchi for the IUPAC
    chi angle. X and F are full-universe positions and forces from the same step.
    """

    def __init__(self, torsions):
        self.n = len(torsions)
        self.labels = [t.label for t in torsions]
        self.tid = np.concatenate([np.full(len(t.moving), j) for j, t in enumerate(torsions)])
        self.mov = np.concatenate([t.moving for t in torsions])
        self.a = np.array([t.axis[0] for t in torsions])
        self.b = np.array([t.axis[1] for t in torsions])
        self.dih = np.array([t.dihedral for t in torsions])
        self.b_of = self.b[self.tid]

    def __call__(self, X: np.ndarray, F: np.ndarray):
        e = X[self.b] - X[self.a]
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        per_atom = (np.cross(X[self.mov] - X[self.b_of], F[self.mov]) * e[self.tid]).sum(1)
        torque = np.bincount(self.tid, weights=per_atom, minlength=self.n)
        angle = _dihedral(*(X[self.dih[:, k]] for k in range(4)))
        return torque, angle


def extract_chi_torques(force_u: mda.Universe, coord_u: mda.Universe, torsions,
                        start: int = 0, stop=None, stride: int = 1, coord_stride: int = 1,
                        temperature: float = 300.0) -> ChiTorques:
    """Chi torques and angles over a frame range (see ChiCalculator)."""
    calc = ChiCalculator(torsions)
    n = _n_frames(len(force_u.trajectory), start, stop, stride)
    torque = np.empty((n, calc.n))
    angle = np.empty((n, calc.n))
    frames = np.empty(n, dtype=int)
    for i, f in enumerate(_paired_frames(force_u, coord_u, start, stop, stride,
                                         coord_stride)):
        torque[i], angle[i] = calc(coord_u.atoms.positions.astype(np.float64),
                                   force_u.atoms.positions.astype(np.float64))
        frames[i] = f
    result = ChiTorques(calc.labels, torque, angle, frames, temperature)
    st = result.compute_stats()
    logger.info("Chi torques: median stiffness %.1f kcal/mol/rad^2; %d of %d torsions "
                "have |<tau>| > 3 SEM", np.median(st["stiffness"]),
                int((np.abs(st["mean_z"]) > 3).sum()), calc.n)
    return result
