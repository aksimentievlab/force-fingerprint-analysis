"""Extract per-residue features from force (and optional velocity) trajectories to TSV."""
import argparse
import logging
import os
from glob import glob
from pathlib import Path

import numpy as np

from forceca import provenance
from forceca.cli import add_system_arguments, run_for_systems
from forceca.decomposition import ComponentResult
from forceca.features import extract_features
from forceca.trajectory import open_universes

logger = logging.getLogger("calc_features")


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="calc_features", description=__doc__)
    add_system_arguments(p)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=None)
    p.add_argument("-s", "--sample-stride", type=int, default=10,
                   help="frame stride for equal-time features (time-correlation "
                        "features always use every frame)")
    p.add_argument("--coord-stride", type=int, default=1)
    p.add_argument("-T", "--temperature", type=float, default=300.0)
    p.add_argument("--dt-ps", type=float, default=None,
                   help="time between frames; default: read from the DCD header")
    p.add_argument("--no-acf", action="store_true",
                   help="skip force autocorrelation features (then only sampled frames "
                        "are read, unless --vdos or --slow-modes)")
    p.add_argument("--acf-max-lag-ps", type=float, default=6.0)
    p.add_argument("--acf-segment", type=int, default=4096,
                   help="segment length in frames for ACF and spectra")
    p.add_argument("--vdos", action="store_true",
                   help="velocity power in frequency bands (needs the velocity DCD)")
    p.add_argument("--vdos-edges", type=float, nargs="+", default=[0, 1, 3],
                   help="band edges in THz; the last band runs to the Nyquist frequency")
    p.add_argument("--slow-modes", default=None,
                   help="components.npz from a residue-mode coordinate PCA->TICA run; may "
                        "contain {system} and wildcards, e.g. "
                        "'pcatica-10-100-1000-res-coor_*/{system}.components.npz' "
                        "(must match exactly one file)")
    p.add_argument("--n-slow", type=int, default=5,
                   help="number of slow ICs to use (choose from --validate output)")
    p.add_argument("--n-stiff-modes", type=int, default=10)
    p.add_argument("--seq-cut", type=int, default=4,
                   help="residues further apart than this count as long range")
    p.add_argument("--edge-z", type=float, default=4.0,
                   help="significance threshold (noise-calibrated z) for coupling-network "
                        "edges used in partner counts and betweenness")
    p.add_argument("--chis", type=int, nargs="*", default=[1, 2], choices=[1, 2])
    p.add_argument("--directional", action="store_true",
                   help="also split stiffness, force kurtosis, force ACF and velocity bands "
                        "into components along and perpendicular to the chain tangent, and "
                        "add the longitudinal share of coupling")
    p.add_argument("-o", "--output-root", default=".")
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p, p.parse_args(argv)


def slow_modes_path(args):
    """Resolve --slow-modes for this system: fill {system}, expand wildcards."""
    if not args.slow_modes:
        return None
    pattern = args.slow_modes.format(system=args.system)
    if not any(ch in pattern for ch in "*?["):
        return Path(pattern)
    matches = sorted(glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"{args.system}: --slow-modes pattern {pattern!r} matched "
            f"{len(matches)} files{': ' + ', '.join(matches) if matches else ''}; "
            "it must match exactly one (add more of the directory name to narrow it)")
    return Path(matches[0])


def run_params(args, files) -> dict:
    params = {k: getattr(args, k) for k in
              ("system", "start", "stop", "sample_stride", "coord_stride", "temperature",
               "dt_ps", "n_stiff_modes", "seq_cut", "edge_z")}
    params.update(selection=files.selection, chis=sorted(args.chis), acf=not args.no_acf)
    if args.directional:
        params.update(directional=True)
    if not args.no_acf:
        params.update(acf_max_lag_ps=args.acf_max_lag_ps)
    if not args.no_acf or args.vdos:
        params.update(acf_segment=args.acf_segment)
    if args.vdos:
        params.update(vdos_edges=args.vdos_edges)
    if args.slow_modes:
        # hash the pattern, not the resolved file: one output directory per settings for
        # all systems; the resolved file is tracked through the input fingerprints
        params.update(slow_modes=os.path.abspath(args.slow_modes), n_slow=args.n_slow)
    return params


def run_system(args) -> None:
    files = args.files
    if args.vdos and files.vel_dcd is None:
        raise FileNotFoundError(f"{files.name}: --vdos needs a velocity DCD")
    inputs = [files.psf, files.coord_dcd, files.force_dcd,
              files.vel_dcd if args.vdos else None, slow_modes_path(args)]

    params = run_params(args, files)
    readable = f"residue-features-s{args.sample_stride}"
    if args.directional:
        readable += "-dir"
    if args.slow_modes:
        readable += f"-slow{args.n_slow}"
    prefix = provenance.output_prefix(readable, params, args.output_root)
    record = provenance.read(prefix)
    if (record and not args.recompute and not provenance.inputs_changed(record, inputs)
            and Path(f"{prefix}.features.tsv").exists()):
        logger.info("Up to date: %s.features.tsv (created %s); use --recompute to redo",
                    prefix, record["created"])
        return

    force_u, coord_u = open_universes(files, "force")
    vel_u = open_universes(files, "velocities")[0] if args.vdos else None
    slow = None
    if args.slow_modes:
        path = slow_modes_path(args)
        if not path.exists():
            raise FileNotFoundError(f"{files.name}: no slow-mode result at {path}")
        slow = ComponentResult.load(path)
        logger.info("Slow modes from %s (%s, lag %s frames); using %d ICs with "
                    "eigenvalues %s", path, slow.method, slow.lag_frames,
                    args.n_slow, np.round(slow.eigenvalues[:args.n_slow], 3))

    res = extract_features(
        force_u, coord_u, files.selection, start=args.start, stop=args.stop,
        sample_stride=args.sample_stride, coord_stride=args.coord_stride,
        temperature=args.temperature, dt_ps=args.dt_ps, acf=not args.no_acf,
        acf_max_lag_ps=args.acf_max_lag_ps, acf_segment=args.acf_segment, vel_u=vel_u,
        vdos_edges=tuple(args.vdos_edges) + (None,), slow_result=slow, n_slow=args.n_slow,
        n_stiff_modes=args.n_stiff_modes, seq_cut=args.seq_cut, edge_z=args.edge_z,
        chis=tuple(args.chis), directional=args.directional)

    res.write_tsv(f"{prefix}.features.tsv")
    res.write_columns(f"{prefix}.columns.tsv")
    res.write_stability(f"{prefix}.stability.tsv")
    np.savez_compressed(f"{prefix}.arrays.npz", **res.arrays)
    provenance.write(prefix, provenance.collect(params, inputs, {"meta": res.meta}))
    unstable = [r[0] for r in res.stability() if np.isfinite(r[3]) and r[3] < 0.5]
    logger.info("Wrote %s.features.tsv; features with half-split Spearman < 0.5: %s",
                prefix, ", ".join(unstable) or "none")


def main(argv=None):
    p, args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    if args.slow_modes and args.all_systems and "{system}" not in args.slow_modes:
        p.error("with --all-systems, --slow-modes must contain {system}")
    run_for_systems(p, args, run_system)


if __name__ == "__main__":
    main()
