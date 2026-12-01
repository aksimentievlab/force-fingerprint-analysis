"""System-specific paths, file naming and atom selections."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from glob import glob

PATH_TO_SYSTEM: dict[str, str] = {
    # "titin": "/path/to/titin",
    # ...
}

_pre_path = '/data/storage01/yl190/prot-force/2-run'
_dcds = glob(f'{_pre_path}/*_*/output/force.dcd')
_keys = [f.replace(_pre_path+'/','').split('/')[0] for f in _dcds]
PATH_TO_SYSTEM = {k:f'{_pre_path}/{k}' for k in _keys}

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
