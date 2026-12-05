from .config import DEFAULT_ROOT, get_system

def add_system_arguments(p):
    p.add_argument("system", help="system name under --root, or a path to a system directory")
    p.add_argument("--root", default=DEFAULT_ROOT,
                   help="directory holding the systems (default: $FORCECA_ROOT or built-in)")


def resolve_system_args(p, args):
    """Attach args.files and canonicalize args.system; exit with a usage error if unknown."""
    try:
        args.files = get_system(args.system, args.root)
    except KeyError as e:
        p.error(e.args[0])
    args.system = args.files.name
    return args
