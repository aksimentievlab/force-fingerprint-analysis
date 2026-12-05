"""System-specific paths, file naming and atom selections."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from glob import glob
import os

DEFAULT_ROOT = os.environ.get("FORCECA_ROOT", "/data/server5/cmaffeo2/2026-force-fingerprinting-traj/2-run")
    
# PSF stems for systems that don't follow the default "run-imd" naming
# _PSF_STEM = dict(
#     titin="titin_ion",
#     ubiquitin="ubq_ion",
#     barnasebarstar="bar2_ion",
#     barnase="nase_ion",
#     barstar="star_ion",
# )
_PSF_STEM = dict() # override default "solute"

def _selection(name: str) -> str:
    return "protein"


@dataclass(frozen=True)
class SystemFiles:
    name: str
    psf: Path
    force_dcd: Path
    coord_dcd: Path
    vel_dcd: Optional[Path]
    selection: str

def discover_systems(root=DEFAULT_ROOT) -> dict[str, Path]:
    """Systems under root, found by their <name>/output/force.dcd."""
    found = sorted(glob(f"{root}/*_*/output/force.dcd"))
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


def get_system(spec: str, root=DEFAULT_ROOT) -> SystemFiles
    name, path = resolve_system(spec, root)

def get_system(name: str) -> SystemFiles:
    root = Path(PATH_TO_SYSTEM[name])
    psf_stem = _PSF_STEM.get(name, "solute")
    dcd_stem = "output/solute"

    def dcd(kind: str) -> Path:
        if kind == "":
            return root / f"{dcd_stem}.dcd"
        else:
            return root / f"{dcd_stem}.{kind}.dcd"

    vel = dcd("vels")
    return SystemFiles(
        name=name,
        psf=root / f"{psf_stem}.psf",
        force_dcd=dcd("force"),
        coord_dcd=dcd(""),
        vel_dcd=vel if vel.exists() else None,
        selection=_selection(name),
    )
