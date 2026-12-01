"""Open trajectories and build the aligned (n_frames, 3*n_sites) feature matrix."""
import logging
from dataclasses import dataclass

import MDAnalysis as mda
import numpy as np

from .config import SystemFiles

logger = logging.getLogger(__name__)

QUANTITIES = ("force", "coordinates", "velocities")


class SiteReader:
    """Per-frame (n_sites, 3) values: atom positions, or per-residue means."""

    def __init__(self, universe: mda.Universe, selection: str, residue: bool):
        self.atoms = universe.select_atoms(selection)
        self.residue = residue
        # Atoms used to represent each site in output structures
        self.sites = (universe.select_atoms(f"({selection}) and name CA")
                      if residue else self.atoms)
        if residue and len(self.sites) != self.atoms.n_residues:
            raise ValueError(f"{len(self.sites)} CA atoms but "
                             f"{self.atoms.n_residues} residues in selection")

    @property
    def n_sites(self) -> int:
        return len(self.sites)

    def __call__(self) -> np.ndarray:
        if self.residue:
            # Unweighted mean over each residue's atoms (same as the original script).
            # For forces, a sum (net force on the residue) may be more physical.
            return self.atoms.center(None, compound="residues")
        return self.atoms.positions.astype(np.float64)


def _kabsch(current: np.ndarray, ref: np.ndarray):
    """Rotation R (row-vector convention) minimizing |(current - cc) @ R - (ref - cr)|."""
    cc, cr = current.mean(axis=0), ref.mean(axis=0)
    H = (current - cc).T @ (ref - cr)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))               # avoid improper rotations (reflections)
    return U @ np.diag([1.0, 1.0, d]) @ Vt, cc, cr


def make_aligner(ref_coords: np.ndarray, translate: bool):
    """Coordinates get rotation + translation; vectors (forces, velocities) only rotation."""
    def align(values: np.ndarray, current_coords: np.ndarray) -> np.ndarray:
        R, com_cur, com_ref = _kabsch(current_coords, ref_coords)
        if translate:
            return (values - com_cur) @ R + com_ref
        return values @ R
    return align


@dataclass
class Trajectories:
    quantity: str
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


def open_trajectories(files: SystemFiles, quantity: str, residue: bool) -> Trajectories:
    if quantity not in QUANTITIES:
        raise ValueError(f"quantity must be one of {QUANTITIES}")
    psf = str(files.psf)
    coord_u = mda.Universe(psf, str(files.coord_dcd))

    if quantity == "coordinates":
        data_u = coord_u
    elif quantity == "velocities":
        if files.vel_dcd is None:
            raise FileNotFoundError(f"No velocity DCD for {files.name}")
        data_u = mda.Universe(psf, str(files.vel_dcd))
    else:
        data_u = mda.Universe(psf, str(files.force_dcd))

    coord_sites = SiteReader(coord_u, files.selection, residue)
    data_sites = (coord_sites if data_u is coord_u
                  else SiteReader(data_u, files.selection, residue))
    return Trajectories(quantity, data_u, coord_u, data_sites, coord_sites)



def build_features(traj: Trajectories, start: int = 10, stop: int | None = None,
                   block: int = 1, coord_stride: int = 1):
    """Return (X, frames): aligned, uncentered features and the raw frame indices.

    Frame indices refer to the data trajectory; the matching coordinate frame
    used for alignment is frame * coord_stride.
    """
    n_total = len(traj.data_u.trajectory)
    stop = n_total if stop is None else (n_total + stop if stop < 0 else stop)
    if not (0 <= start < stop <= n_total):
        raise ValueError(f"Bad frame range start={start} stop={stop} (n={n_total})")
    if traj.data_u is traj.coord_u and coord_stride != 1:
        raise ValueError("coord_stride must be 1 when analysing coordinates")

    n_blocks = (stop - start) // block
    stop = start + n_blocks * block                    # drop the incomplete last block
    align = make_aligner(traj.reference_coords(0), translate=(traj.quantity == "coordinates"))
    
    n_sites = traj.data_sites.n_sites
    X = np.zeros((n_blocks, 3 * n_sites))
    logger.info("Reading %d frames x %d sites (%s)", n_total, n_sites, traj.quantity)
    for f, _ in enumerate(traj.data_u.trajectory[start:stop], start):
        if traj.data_u is not traj.coord_u:
            traj.coord_u.trajectory[f * coord_stride]
        X[(f - start) // block] += align(traj.data_sites(), traj.coord_sites()).ravel()
        if f and f % 1000 == 0:
            logger.debug("  frame %d/%d", f, stop-start)
    X /= block
    frames = start + block * np.arange(n_blocks)      # first raw frame of each block
    return X, frames
