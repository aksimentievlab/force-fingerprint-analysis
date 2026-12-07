"""Open trajectories and build aligned per-site feature matrices."""
import logging
from dataclasses import dataclass

import MDAnalysis as mda
import numpy as np

from .config import SystemFiles

logger = logging.getLogger(__name__)

QUANTITIES = ("force", "coordinates", "velocities")
REDUCTIONS = ("mean", "sum")


class SiteReader:
    """Per-frame (n_sites, 3) values: per-atom values, or a per-residue mean or sum.

    For forces, the per-residue SUM is the force conjugate to rigidly translating the
    residue: internal forces cancel, and its covariance is kT times the average Hessian
    for that translation. Positions should use the mean (any weights summing to 1 work).
    """

    def __init__(self, universe: mda.Universe, selection: str, residue: bool,
                 reduce: str = "mean"):
        if reduce not in REDUCTIONS:
            raise ValueError(f"reduce must be one of {REDUCTIONS}")
        self.atoms = universe.select_atoms(selection)
        if len(self.atoms) == 0:
            raise ValueError(f"Selection {selection!r} matched no atoms")
        self.residue = residue
        self.reduce = reduce
        if residue:
            # Atoms used to represent each site in output structures
            self.sites = universe.select_atoms(f"({selection}) and name CA")
            resindices, self._site_of_atom = np.unique(self.atoms.resindices,
                                                       return_inverse=True)
            self._counts = np.bincount(self._site_of_atom).astype(np.float64)
            if not np.array_equal(resindices, self.sites.resindices):
                raise ValueError("Each selected residue needs exactly one CA atom, "
                                 "in residue order")
        else:
            self.sites = self.atoms

    @property
    def n_sites(self) -> int:
        return len(self.sites)

    @property
    def labels(self) -> list[str]:
        if self.residue:
            return [f"{a.segid}:{a.resname}{a.resid}" for a in self.sites]
        return [f"{a.segid}:{a.resname}{a.resid}:{a.name}" for a in self.sites]

    def _reduce(self, values: np.ndarray) -> np.ndarray:
        n = len(self._counts)
        out = np.empty((n, 3))
        for k in range(3):
            out[:, k] = np.bincount(self._site_of_atom, weights=values[:, k], minlength=n)
        return out if self.reduce == "sum" else out / self._counts[:, None]

    def __call__(self) -> np.ndarray:
        values = self.atoms.positions.astype(np.float64)
        return self._reduce(values) if self.residue else values

    def max_residue_spread(self) -> float:
        """Largest atom-to-residue-centre distance in the current frame (PBC check)."""
        if not self.residue:
            return 0.0
        x = self.atoms.positions.astype(np.float64)
        centres = self._reduce(x) / (self._counts[:, None] if self.reduce == "sum" else 1)
        return float(np.linalg.norm(x - centres[self._site_of_atom], axis=1).max())


def kabsch(current: np.ndarray, ref: np.ndarray):
    """Rotation R (row-vector convention) minimizing |(current - cc) @ R - (ref - cr)|."""
    cc, cr = current.mean(axis=0), ref.mean(axis=0)
    H = (current - cc).T @ (ref - cr)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))               # avoid improper rotations
    return U @ np.diag([1.0, 1.0, d]) @ Vt, cc, cr


def make_aligner(ref_coords: np.ndarray, translate: bool):
    """Coordinates get rotation + translation; vectors (forces, velocities) only rotation."""
    def align(values: np.ndarray, current_coords: np.ndarray) -> np.ndarray:
        R, com_cur, com_ref = kabsch(current_coords, ref_coords)
        if translate:
            return (values - com_cur) @ R + com_ref
        return values @ R
    return align


@dataclass
class Trajectories:
    quantity: str
    selection: str
    data_u: mda.Universe
    coord_u: mda.Universe
    data_sites: SiteReader
    coord_sites: SiteReader

    @property
    def topology(self) -> mda.AtomGroup:
        return self.coord_sites.sites

    def reference_coords(self, frame: int = 0) -> np.ndarray:
        self.coord_u.trajectory[frame]
        return self.coord_sites()


def open_universes(files: SystemFiles, quantity: str):
    """Return (data_universe, coordinate_universe) for a quantity."""
    if quantity not in QUANTITIES:
        raise ValueError(f"quantity must be one of {QUANTITIES}")
    psf = str(files.psf)
    coord_u = mda.Universe(psf, str(files.coord_dcd))
    if quantity == "coordinates":
        return coord_u, coord_u
    if quantity == "velocities":
        if files.vel_dcd is None:
            raise FileNotFoundError(f"No velocity DCD for {files.name}")
        return mda.Universe(psf, str(files.vel_dcd)), coord_u
    return mda.Universe(psf, str(files.force_dcd)), coord_u


def open_trajectories(files: SystemFiles, quantity: str, residue: bool,
                      force_reduce: str = "sum") -> Trajectories:
    data_u, coord_u = open_universes(files, quantity)
    reduce = force_reduce if (quantity == "force" and residue) else "mean"
    coord_sites = SiteReader(coord_u, files.selection, residue, "mean")
    data_sites = (coord_sites if data_u is coord_u
                  else SiteReader(data_u, files.selection, residue, reduce))
    return Trajectories(quantity, files.selection, data_u, coord_u, data_sites, coord_sites)


def frame_range(n_total: int, start: int = 0, stop: int | None = None) -> tuple[int, int]:
    stop = n_total if stop is None else (n_total + stop if stop < 0 else stop)
    if not (0 <= start < stop <= n_total):
        raise ValueError(f"Bad frame range start={start} stop={stop} (n={n_total})")
    return start, stop


def build_features(traj: Trajectories, start: int = 0, stop: int | None = None,
                   block: int = 1, coord_stride: int = 1):
    """Return (X, frames): aligned, block-averaged, uncentered features.

    Every frame is aligned before averaging. frames holds the first raw frame of each
    block; the coordinate frame used to align data frame f is f * coord_stride.
    """
    start, stop = frame_range(len(traj.data_u.trajectory), start, stop)
    if traj.data_u is traj.coord_u and coord_stride != 1:
        raise ValueError("coord_stride must be 1 when analysing coordinates")
    n_blocks = (stop - start) // block
    if n_blocks < 2:
        raise ValueError(f"Only {n_blocks} complete blocks of {block} frames")
    stop = start + n_blocks * block                    # drop the incomplete last block

    align = make_aligner(traj.reference_coords(0),
                         translate=(traj.quantity == "coordinates"))
    X = np.zeros((n_blocks, 3 * traj.data_sites.n_sites))
    logger.info("Reading %d frames in %d blocks of %d, %d sites (%s, %s)",
                stop - start, n_blocks, block, traj.data_sites.n_sites, traj.quantity,
                traj.data_sites.reduce if traj.data_sites.residue else "atoms")
    for f, _ in enumerate(traj.data_u.trajectory[start:stop], start):
        if traj.data_u is not traj.coord_u:
            traj.coord_u.trajectory[f * coord_stride]
        X[(f - start) // block] += align(traj.data_sites(), traj.coord_sites()).ravel()
    X /= block
    frames = start + block * np.arange(n_blocks)
    return X, frames
