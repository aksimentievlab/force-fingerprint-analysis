"""Where systems live, and how their files are named.

Systems are directories under a root (default $FORCECA_ROOT). Scripts take a system
name, a path to a system directory, or --all-systems (every directory containing .done).
Adapt `_system_files` to your file naming; nothing else depends on it.
"""
import os
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Optional

DEFAULT_ROOT = os.environ.get("FORCECA_ROOT",
                              "/data/server5/cmaffeo2/2026-force-fingerprinting-traj/2-run")


@dataclass(frozen=True)
class SystemFiles:
    name: str
    path: Path
    psf: Path
    force_dcd: Path
    coord_dcd: Path
    vel_dcd: Optional[Path]
    selection: str


def _selection(name: str) -> str:
    return "protein"


# --- file naming -------------------------------------------------------------------
# <system>/<stem>.psf, <system>/output/solute.dcd (coordinates),
# <system>/output/solute.force.dcd and optional <system>/output/solute.vels.dcd
_PSF_STEM: dict[str, str] = {}      # per-system overrides of the default "solute"
_DCD_STEM = "output/solute"


def _system_files(name: str, path: Path) -> SystemFiles:
    psf_stem = _PSF_STEM.get(name, "solute")

    def dcd(kind: str) -> Path:
        return path / (f"{_DCD_STEM}.dcd" if kind == "" else f"{_DCD_STEM}.{kind}.dcd")

    vel = dcd("vels")
    return SystemFiles(name=name, path=path, psf=path / f"{psf_stem}.psf",
                       force_dcd=dcd("force"), coord_dcd=dcd(""),
                       vel_dcd=vel if vel.exists() else None, selection=_selection(name))
# ----------------------------------------------------------------------------------


def discover_systems(root=DEFAULT_ROOT) -> dict[str, Path]:
    """Systems under root: <name> directories (containing an underscore) with a force DCD."""
    found = sorted(glob(f"{root}/*_*/{_DCD_STEM}.force.dcd"))
    return {Path(f).parents[1].name: Path(f).parents[1] for f in found}


def resolve_system(spec: str, root=DEFAULT_ROOT) -> tuple[str, Path]:
    """Accept a system name under root, or a path to a system directory."""
    if os.sep in spec and Path(spec).is_dir():
        path = Path(spec).resolve()
        return path.name, path
    systems = discover_systems(root)
    if spec not in systems:
        raise KeyError(f"unknown system {spec!r} under {root}; available: "
                       f"{', '.join(systems) or 'none'}")
    return spec, systems[spec]


def get_system(spec: str, root=DEFAULT_ROOT) -> SystemFiles:
    name, path = resolve_system(spec, root)
    files = _system_files(name, path)
    missing = [str(p) for p in (files.psf, files.force_dcd, files.coord_dcd) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{name}: missing {', '.join(missing)}")
    return files
