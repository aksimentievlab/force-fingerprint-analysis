# Example uv project

Here is an example scaffold of a uv project that you can clone to get
started using uv to manage your Python packages.

## What is uv?

uv is a Python package manager built on rust that provides a
per-project (directory tree) resolution of a Python interpreter and
associated packages. It features fast resolution of packages and
projects on the same filesystem can share a cache of downloaded
packages.

The project configuration, including the requisite packages, is
described in the `pyproject.toml` file. After instructing uv to
install packages to a `.venv` folder with `uv sync`, the `uv.lock`
file will be populated with the version of each resolved/installed
package. Committing the toml and lock files to git ensures that
package versions for the project are recorded in your project
history, improving provenance and reproducibility. Python scripts (and
installed executables) can be run with `uv run {script_or_exe} {args}`, and
uv will automatically handle the rest.

This means that you can safely and easily use a particular version of
a package under development in one project, update to the latest and
greatest version of that package for another, and not worry about
accidentally mixing environments or breaking your scripts in the
original project.

### What is uv not?

uv is __not__ a general purpose package manager like conda or mamba -
it can only install python packages. That means, for example, that uv
is not alone suitable for setting up a fenics environment for SEM.

## Getting started

You can install your own uv package or use mine
`/home/cmaffeo2/.local/bin/uv`.  I also highly recommend using a copy
of my wrapper script (`/home/cmaffeo2/bin/uv`) that checks which file
server you are using and sets the `UV_CACHE_DIR` environment variable
to a path on the filesystem before passing the rest of the command
along to uv.

You can either clone this project or start a fresh one with `uv init
my_new_project`. Then `cd` into the directory and run `uv sync` to
install things. Note that `uv init` initializes a local git repository
(if not already in one) that you can use to track changes.

As described above, you can then run `uv run {script_or_exe} {args}`
from within the directory to use your new environment without needing to explicitly load it.

For example you can call `uv run python` or `uv run -m pdb
{some_script.py}`

### Adding packages

Adding packages is easy for any package in pypi (which pip
uses). Simply run `uv add {package}{optional_version}`. For example:
`uv add numpy` or `uv add 'numpy>=2.0'`. Note the use of quotes to
avoid the shell from redirecting stdout to a file called "=2.0". The
commands will add the package as a dependency in your pyproject.toml
file also installs the package to `.venv`. After doing so, it is
strongly recommended that you commit changes to pyproject.toml and
uv.lock to your project repository.

### Updating packages

Need a newer version of a package? It is strongly recommended that you
make sure all changes to your pyproject.toml and uv.lock are
committed. Then run `uv sync --upgrade-package
{package_name}{optional_version}` or `uv sync -P {package1} -P
{package2} {...}` to _only_ upgrade the listed package(s), as well as
any required updates due to dependency changes.

If you want to upgrade and re-resolve everything at once, you can run
`uv sync --upgrade`.

## Advanced usage

### Using existing site packages

Before running `uv sync` in a project, you can run `uv venv --python
"{path/to/bin/python}" --system-site-packages`. 
**WARNING: it is crucial that the base Python version satisfies the
`requires-python` version declaration in pyproject.toml as well as in
an optional file .python-version, or else this step will fail with a
small warning, and uv will fall back to a working Python version, if
found.** 
You can check if this step worked with `grep
include-system-site-packages .venv/pyvenv.cfg` (should say true).

Packages in the base environment are then importable from the
project. But if any dependency in your project (direct or indirect)
requires a package, uv installs its own copy into .venv, and that copy
takes precedence over the base one. To force the base version, add an
override to pyproject.toml: ``` [tool.uv] override-dependencies =
[ "numpy; sys_platform == 'never'", "mdanalysis; sys_platform == 'never'", ]
```

For example, the above technique may be needed for SEM to use a conda
environment with legacy fenics, which depends on old numpy versions.

However, be aware that this essentially disables version checks on
packages listed in the override, which may result in a broken
environment.

### What if I want to nest uv projects?

For example, maybe you've run simulations already and realize you need
to update some package for your analysis. You don't want to change
existing packages that your simulation setup required, so you might
just create a new uv environment. By default `uv init analysis` when
executed from an existing project will make the new project a
"workspace member", essentially using the parent environment, which is
not what we would usually want for scientific workflows.

One fix is to run `uv init --no-workspace analysis` to set up a fresh
environment. Another option is to simply clone a uv project to the new
(but nested) analysis directory, and update the pyproject.toml,
including the analysis project's name. But be aware that latter option
creates a new, nested git repository. There is nothing inherently
dangerous about that, but it may be confusing depending on your
familiarity with git. If you instead use `uv init`, you should make
sure to add and commit the new analysis/pyproject.toml and (after
sync) uv.lock files to your repository.

If you want to use the new analysis environment _outside_ of that directory, you can use `uv run --project {path/to/analysis} ...`

### Switching between released and local development versionsW

This project uses "dependency groups" to use committed versions from git repositories for arbdmodel, mrdna and chrispy by default in the "release" group, but it also specifies a "local" group that switches to a checked out working directory of each package. 
A dev git branch switches the default group from `release` to `local`. Generally changes to the main branch should be merged into that dev branch and nothing else should be committed to it. For example:

```
git switch dev
git merge main
uv run {whatever}
git switch main
```
