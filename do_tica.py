"""Run TICA, PCA and/or PCA-then-TICA on force, coordinate or velocity trajectories."""
import argparse
import logging
from pathlib import Path

import numpy as np

from forceca import provenance
from forceca.cli import add_system_arguments, run_for_systems
from forceca.decomposition import (ComponentResult, fit_pca, fit_tica,
                                   heldout_autocorrelation)
from forceca.output import save_force_statistics, write_mode_trajectories
from forceca.trajectory import build_features, open_trajectories

logger = logging.getLogger("do_tica")

ANALYSES = ["tica", "pca", "pca_then_tica"]
TICA_LIKE = {"tica", "pca_then_tica"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="do_tica", description=__doc__)
    add_system_arguments(p)
    p.add_argument("-a", "--analysis", "--algorithm", dest="analysis",
                   choices=ANALYSES + ["all"], default="all")
    p.add_argument("-l", "--lagtime", type=int, default=None,
                   help="TICA lag in raw trajectory frames (multiple of --block; default = block)")
    p.add_argument("-b", "--block", type=int, default=10)
    p.add_argument("--start", type=int, default=0, help="first raw frame to use")
    p.add_argument("--coord-stride", type=int, default=1)
    p.add_argument("-n", "--num-components", type=int, default=50,
                   help="components to keep (capped at --n-pca for pca_then_tica)")
    p.add_argument("-p", "--n-pca", type=int, default=20,
                   help="PCA dimensions passed to TICA in pca_then_tica")
    p.add_argument("-e", "--epsilon", type=float, default=1e-6,
                   help="TICA cutoff for small eigenvalues of C00")
    p.add_argument("--validate", action="store_true",
                   help="for TICA analyses, fit on the first half and report held-out "
                        "autocorrelation of each IC")
    p.add_argument("-r", "--residue", action="store_true", help="per-residue sites")
    p.add_argument("--force-reduce", choices=["sum", "mean"], default="sum",
                   help="how residue-mode forces combine atoms (sum = net force on the "
                        "residue; ignored for atoms, coordinates and velocities)")
    q = p.add_mutually_exclusive_group()
    q.add_argument("-c", "--coordinates", action="store_true")
    q.add_argument("-v", "--velocities", action="store_true")
    p.add_argument("--peak-displacement", type=float, default=3.0,
                   help="largest per-site displacement in mode animations (Angstrom)")
    p.add_argument("-o", "--output-root", default=".", help="where output directories go")
    p.add_argument("--recompute", action="store_true", help="ignore cached results")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    if args.lagtime is None:
        args.lagtime = args.block
    args.quantity = ("coordinates" if args.coordinates
                     else "velocities" if args.velocities else "force")
    if not (args.residue and args.quantity == "force"):
        args.force_reduce = None          # not applicable; kept out of names and hashes
    return p, args


def torch_device() -> str:
    import torch
    try:
        if torch.accelerator.is_available():
            return torch.accelerator.current_accelerator().type
    except AttributeError:
        pass
    return "cuda" if torch.cuda.is_available() else "cpu"


def feature_params(args) -> dict:
    """Everything that determines the feature matrix X."""
    keys = ["system", "quantity", "residue", "force_reduce", "block", "start",
            "coord_stride"]
    return {k: getattr(args, k) for k in keys if getattr(args, k) is not None}


def run_params(args, alg: str) -> dict:
    """Everything that determines an analysis result."""
    keys = ["num_components"]
    if alg in TICA_LIKE:
        keys += ["lagtime", "epsilon"]
    if alg == "pca_then_tica":
        keys += ["n_pca"]
    return {"analysis": alg, **feature_params(args), **{k: getattr(args, k) for k in keys}}


def _site_tag(args) -> str:
    quantity = {"coordinates": "-coor", "velocities": "-vels", "force": ""}[args.quantity]
    return (f"{'-res' if args.residue else ''}"
            f"{'-' + args.force_reduce if args.force_reduce else ''}{quantity}")


def output_prefix(args, alg: str) -> str:
    # Readable part for browsing; the hash covers every setting in run_params
    name = {"tica": f"tica-{args.block}-{args.lagtime}",
            "pca_then_tica": f"pcatica-{args.n_pca}-{args.block}-{args.lagtime}",
            "pca": f"pca-{args.block}"}[alg]
    return provenance.output_prefix(name + _site_tag(args), run_params(args, alg),
                                    args.output_root)


def feature_prefix(args) -> str:
    return provenance.output_prefix(f"features-{args.block}{_site_tag(args)}",
                                    feature_params(args), args.output_root)


def input_files(files, quantity) -> list:
    data = {"force": files.force_dcd, "coordinates": None,
            "velocities": files.vel_dcd}[quantity]
    return [files.psf, files.coord_dcd, data]


def fit(alg: str, X, frames, args, params) -> ComponentResult:
    if alg == "pca":
        return fit_pca(X, args.num_components, frames, device=torch_device(), params=params)
    return fit_tica(X, args.lagtime, args.block, args.num_components, frames,
                    epsilon=args.epsilon,
                    n_pca=args.n_pca if alg == "pca_then_tica" else None,
                    params=params)


def validate(alg: str, X, args, prefix: str) -> None:
    ac = heldout_autocorrelation(X, args.lagtime, args.block, args.num_components,
                                 epsilon=args.epsilon,
                                 n_pca=args.n_pca if alg == "pca_then_tica" else None)
    path = f"{prefix}.heldout.txt"
    np.savetxt(path, np.column_stack([np.arange(len(ac)), ac]), fmt=["%d", "%.4f", "%.4f"],
               header="IC train_autocorr heldout_autocorr")
    lines = "\n".join(f"  IC {i:2d}: train {tr:6.3f}  held-out {te:6.3f}"
                      for i, (tr, te) in enumerate(ac[:10]))
    logger.info("Held-out lag autocorrelation (%s, first 10), saved to %s:\n%s",
                alg, path, lines)


def load_cached(cache: Path, params: dict, inputs: list):
    if not cache.exists():
        return None
    result = ComponentResult.load(cache)
    if result.params != params:
        logger.info("Cache %s was made with different parameters; recomputing", cache)
        return None
    if provenance.inputs_changed(result.provenance, inputs):
        logger.info("Input files changed since %s was made; recomputing", cache)
        return None
    logger.info("Using cached %s (created %s)", cache, result.provenance.get("created", "?"))
    return result


def modes_current(prefix: str, args, n_components: int) -> bool:
    record = provenance.read(prefix, "modes")
    if record is None or record.get("peak_displacement") != args.peak_displacement:
        return False
    return all(Path(f"{prefix}-{m}.xtc").exists() for m in range(min(8, n_components)))


def run_system(args) -> None:
    files = args.files
    inputs = input_files(files, args.quantity)
    algs = ANALYSES if args.analysis == "all" else [args.analysis]

    traj = X = frames = None  # opened and read lazily, at most once for all analyses

    def trajectories():
        nonlocal traj
        if traj is None:
            traj = open_trajectories(files, args.quantity, args.residue,
                                     force_reduce=args.force_reduce or "mean")
        return traj

    def features():
        nonlocal X, frames
        if X is None:
            X, frames = build_features(trajectories(), start=args.start, block=args.block,
                                       coord_stride=args.coord_stride)
            fprefix = feature_prefix(args)
            if args.quantity == "force":
                save_force_statistics(X, fprefix)
            provenance.write(fprefix, provenance.collect(
                feature_params(args), inputs, {"n_rows": len(X), "n_features": X.shape[1]}))
        return X, frames

    for alg in algs:
        prefix = output_prefix(args, alg)
        cache = Path(f"{prefix}.components.npz")
        params = run_params(args, alg)

        result = None if args.recompute else load_cached(cache, params, inputs)
        fresh = result is None
        if fresh:
            result = fit(alg, *features(), args, params)
            result.provenance = provenance.collect(params, inputs,
                                                   {"n_rows": len(features()[0])})
            result.save(cache)
            provenance.write(prefix, result.provenance)

        if args.validate and alg in TICA_LIKE and (fresh or not
                                                   Path(f"{prefix}.heldout.txt").exists()):
            validate(alg, features()[0], args, prefix)

        if fresh or not modes_current(prefix, args, result.n_components):
            t = trajectories()
            write_mode_trajectories(result, t.topology, t.reference_coords(0), prefix,
                                    peak_displacement=args.peak_displacement)
            provenance.write(prefix, {"peak_displacement": args.peak_displacement,
                                      "argv": provenance.collect({}, [])["argv"]}, "modes")
        elif not fresh:
            logger.info("%s: %s up to date", args.system, alg)


def main(argv=None):
    p, args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    run_for_systems(p, args, run_system)


if __name__ == "__main__":
    main()
