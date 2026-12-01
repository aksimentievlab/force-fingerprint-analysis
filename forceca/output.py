"""Writing mode-animation trajectories and simple force statistics."""
import logging

import MDAnalysis as mda
import numpy as np

from .decomposition import ComponentResult

logger = logging.getLogger(__name__)


def write_mode_trajectories(result: ComponentResult, topology: mda.AtomGroup,
                            ref_coords: np.ndarray, prefix: str, modes=range(8),
                            peak_displacement: float = 3.0, n_phases: int = 180,
                            write_structure: bool = True) -> None:
    """Animate each mode as a sinusoidal displacement around ref_coords.

    Each mode is scaled so its largest per-site displacement is peak_displacement
    (Angstrom). This makes force and velocity modes viewable without guessing a
    force-to-length factor; the true 1-sigma magnitudes are in result.patterns.
    """
    u = mda.Merge(topology)
    phases = np.linspace(0, 2 * np.pi, n_phases, endpoint=False)  # loops seamlessly
    if write_structure:
        u.atoms.positions = ref_coords
        u.atoms.write(prefix + ".gro")
        u.atoms.write(prefix + ".pdb", bonds="all")

    for mode in modes:
        if mode >= result.n_components:
            break
        disp = result.patterns[:, mode].reshape(-1, 3)
        disp = disp * (peak_displacement / np.linalg.norm(disp, axis=1).max())
        coords = ref_coords[None] + np.sin(phases)[:, None, None] * disp[None]
        u.load_new(coords.astype(np.float32), order="fac")
        filename = f"{prefix}-{mode}.xtc"
        logger.info("Writing %s", filename)
        u.atoms.write(filename, frames="all")


def save_force_statistics(X: np.ndarray, prefix: str) -> None:
    """Mean aligned force per site and RMS force magnitude per site."""
    v = X.reshape(len(X), -1, 3)
    np.save(f"{prefix}.avgforce.npy", v.mean(axis=0))
    np.save(f"{prefix}.rmsforce.npy", np.sqrt((v ** 2).sum(axis=-1).mean(axis=0)))
