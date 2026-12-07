"""Shared command-line handling: choosing one system or all finished systems."""
import argparse
import copy
import logging
import sys
from pathlib import Path

from .config import DEFAULT_ROOT, get_system

logger = logging.getLogger(__name__)

DONE_MARKER = ".done"


def add_system_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("system", nargs="?",
                   help="system name under --root, or a path to a system directory")
    p.add_argument("--root", default=DEFAULT_ROOT,
                   help="directory holding the systems (default: $FORCECA_ROOT or built-in)")
    p.add_argument("--all-systems", action="store_true",
                   help=f"run every system directory under --root containing {DONE_MARKER}; "
                        "systems already analysed with the same settings are skipped")


def done_systems(root) -> list[Path]:
    """System directories under root that contain a .done file or folder."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(d for d in root.iterdir() if d.is_dir() and (d / DONE_MARKER).exists())


def run_for_systems(p: argparse.ArgumentParser, args, run_one) -> None:
    """Call run_one(args) once per selected system, with args.system and args.files set.

    With --all-systems, a failure is logged and the batch continues; the process exits
    with status 1 at the end if any system failed.
    """
    if args.all_systems == bool(args.system):
        p.error("give either a system or --all-systems")

    if not args.all_systems:
        try:
            args.files = get_system(args.system, args.root)
        except KeyError as e:
            p.error(e.args[0])
        args.system = args.files.name
        try:
            run_one(args)
        except (FileNotFoundError, KeyError, ValueError) as e:
            logger.error("%s failed: %s", args.system, e)
            logger.debug("Traceback:", exc_info=True)
            sys.exit(1)
        return

    dirs = done_systems(args.root)
    if not dirs:
        p.error(f"no system directories with {DONE_MARKER} under {args.root}")
    logger.info("Running %d systems with %s under %s", len(dirs), DONE_MARKER, args.root)
    failed = []
    for i, d in enumerate(dirs, 1):
        a = copy.copy(args)
        logger.info("[%d/%d] %s", i, len(dirs), d.name)
        try:
            a.files = get_system(str(d), args.root)
            a.system = a.files.name
            run_one(a)
        except KeyboardInterrupt:
            raise
        except (FileNotFoundError, KeyError, ValueError) as e:
            logger.error("System %s failed: %s", d.name, e)   # expected problems: no traceback
            logger.debug("Traceback:", exc_info=True)
            failed.append(d.name)
        except Exception:
            logger.exception("System %s failed; continuing", d.name)
            failed.append(d.name)
    logger.info("Finished %d systems; %d failed%s", len(dirs), len(failed),
                f": {', '.join(failed)}" if failed else "")
    if failed:
        sys.exit(1)
