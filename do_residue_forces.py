"""Force diagnostics: per-site virial check and side-chain chi torques."""
import argparse
import logging

from forceca import provenance
from forceca.cli import add_system_arguments, run_for_systems
from forceca.residue_forces import extract_chi_torques, find_chi_torsions, virial_check
from forceca.trajectory import open_universes

logger = logging.getLogger("do_residue_forces")


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="do_residue_forces", description=__doc__)
    add_system_arguments(p)
    p.add_argument("--virial", action="store_true", help="run the virial check")
    p.add_argument("--chi", action="store_true", help="extract chi1/chi2 torques")
    p.add_argument("--virial-level", choices=["residue", "atom"], default="residue")
    p.add_argument("--chis", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=None)
    p.add_argument("-s", "--stride", type=int, default=10,
                   help="equal-time statistics converge fast; striding is fine here")
    p.add_argument("--coord-stride", type=int, default=1)
    p.add_argument("-T", "--temperature", type=float, default=300.0)
    p.add_argument("-o", "--output-root", default=".")
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    if not (args.virial or args.chi):
        args.virial = args.chi = True
    return p, args


def common_params(args) -> dict:
    return {k: getattr(args, k) for k in
            ("system", "start", "stop", "stride", "coord_stride", "temperature")}


def up_to_date(prefix: str, inputs: list, args) -> bool:
    record = provenance.read(prefix)
    if args.recompute or record is None or provenance.inputs_changed(record, inputs):
        return False
    logger.info("Up to date: %s (created %s); use --recompute to redo",
                prefix, record["created"])
    return True


def run_system(args) -> None:
    files = args.files
    inputs = [files.psf, files.coord_dcd, files.force_dcd]
    frames = dict(start=args.start, stop=args.stop, stride=args.stride,
                  coord_stride=args.coord_stride)
    universes = None

    def open_once():
        nonlocal universes
        if universes is None:
            universes = open_universes(files, "force")
        return universes

    if args.virial:
        params = {"analysis": "virial", "level": args.virial_level, "selection":
                  files.selection, **common_params(args)}
        prefix = provenance.output_prefix(f"virial-{args.virial_level}-{args.stride}",
                                          params, args.output_root)
        if not up_to_date(prefix, inputs, args):
            force_u, coord_u = open_once()
            res = virial_check(force_u, coord_u, files.selection, level=args.virial_level,
                               temperature=args.temperature, **frames)
            res.save(f"{prefix}.virial.txt")
            provenance.write(prefix, provenance.collect(params, inputs,
                                                        {"summary": res.summary()}))

    if args.chi:
        params = {"analysis": "chi", "chis": sorted(args.chis), "selection":
                  files.selection, **common_params(args)}
        prefix = provenance.output_prefix(f"chi-{args.stride}", params, args.output_root)
        if not up_to_date(prefix, inputs, args):
            force_u, coord_u = open_once()
            torsions, skipped = find_chi_torsions(coord_u, files.selection, args.chis)
            res = extract_chi_torques(force_u, coord_u, torsions,
                                      temperature=args.temperature, **frames)
            res.save(prefix)
            provenance.write(prefix, provenance.collect(
                params, inputs, {"n_torsions": len(torsions), "skipped": skipped}))


def main(argv=None):
    p, args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    run_for_systems(p, args, run_system)


if __name__ == "__main__":
    main()
