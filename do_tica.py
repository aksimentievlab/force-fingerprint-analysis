"""Run TICA and/or PCA on force, coordinate or velocity trajectories."""
import argparse
import logging
import os
from pathlib import Path

from forceca.config import PATH_TO_SYSTEM, get_system
from forceca.decomposition import ComponentResult, fit_pca, fit_tica
from forceca.output import save_force_statistics, write_mode_trajectories
from forceca.trajectory import build_features, open_trajectories

logger = logging.getLogger("do_tica")


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="do_tica", description=__doc__)
    p.add_argument("system", choices=list(PATH_TO_SYSTEM))
    p.add_argument("-a", "--algorithm", choices=["tica", "pca", "all"], default="all")
    p.add_argument("-l", "--lagtime", type=int, default=None,
                   help="TICA lag in raw trajectory frames (multiple of --block; default = block)")
    p.add_argument("-b", "--block", type=int, default=10)
    p.add_argument("--start", type=int, default=0, help="first raw frame to use")
    p.add_argument("--coord-stride", type=int, default=1)
    p.add_argument("-n", "--num-components", type=int, default=50)
    p.add_argument("-e", "--epsilon", type=float, default=1e-6,
                   help="TICA cutoff for small eigenvalues of C00")
    p.add_argument("-r", "--residue", action="store_true", help="per-residue averages")
    q = p.add_mutually_exclusive_group()
    q.add_argument("-c", "--coordinates", action="store_true")
    q.add_argument("-v", "--velocities", action="store_true")
    p.add_argument("--peak-displacement", type=float, default=3.0,
                   help="largest per-site displacement in mode animations (Angstrom)")
    p.add_argument("--recompute", action="store_true", help="ignore cached results")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    if args.lagtime is None:
        args.lagtime = args.block
    args.quantity = ("coordinates" if args.coordinates
                     else "velocities" if args.velocities else "force")
    return args


def torch_device() -> str:
    import torch
    try:
        if torch.accelerator.is_available():
            return torch.accelerator.current_accelerator().type
    except AttributeError:
        pass
    return "cuda" if torch.cuda.is_available() else "cpu"


def output_prefix(args, alg: str) -> str:
    name = f"tica-{args.lagtime}" if alg == "tica" else alg
    suffix = {"coordinates": "-coor", "velocities": "-vels", "force": ""}[args.quantity]
    directory = f"{name}{'-res' if args.residue else ''}{suffix}"
    os.makedirs(directory, exist_ok=True)
    return f"{directory}/{args.system}"


def run_params(args, alg: str) -> dict:
    """Everything that affects the result; used to validate the cache."""
    keys = ["system", "block", "start", "coord_stride", "num_components",
            "residue", "quantity"]
    if alg == "tica":
        keys += ["lagtime", "epsilon"]
    return {k: getattr(args, k) for k in keys}


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")

    files = get_system(args.system)
    traj = open_trajectories(files, args.quantity, args.residue)
    algs = ["tica", "pca"] if args.algorithm == "all" else [args.algorithm]

    X = frames = None  # read lazily, at most once for both algorithms
    for alg in algs:
        prefix = output_prefix(args, alg)
        cache = Path(f"{prefix}.components.npz")
        params = run_params(args, alg)

        result = None
        if cache.exists() and not args.recompute:
            result = ComponentResult.load(cache)
            if result.params != params:
                logger.info("Cache %s was made with different parameters; recomputing", cache)
                result = None

        if result is None:
            if X is None:
                X, frames = build_features(traj, start=args.start, block=args.block,
                                           coord_stride=args.coord_stride)
                if args.quantity == "force":
                    save_force_statistics(X, prefix)
            if alg == "tica":
                result = fit_tica(X, args.lagtime, args.block, args.num_components,
                                  frames, epsilon=args.epsilon, params=params)
            else:
                result = fit_pca(X, args.num_components, frames,
                                 device=torch_device(), params=params)
            result.save(cache)

        write_mode_trajectories(result, traj.topology, traj.reference_coords(0), prefix,
                                peak_displacement=args.peak_displacement)


if __name__ == "__main__":
    main()
