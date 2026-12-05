# forceca: component analysis and residue-level force diagnostics

Tools for analysing short, finely sampled MD trajectories of forces, coordinates and
velocities (developed for ~10 ns runs written every 60 fs). There are two entry points:

| Script | Purpose |
|---|---|
| `do_tica.py` | PCA, TICA and PCA→TICA on aligned force, coordinate or velocity trajectories, with mode animations and held-out validation |
| `do_residue_forces.py` | Virial check of the force/coordinate data, and torques on side-chain χ1/χ2 torsions |
| `calc_features.py` | All per-residue features in one pass, exported as TSV |
| `normalize_features.py` | Combine feature TSVs from several systems and z-score within residue classes |

Each output directory is named so that different settings never collide, and every
result carries a provenance record (see [Outputs and provenance](#outputs-and-provenance)).

## Requirements

- Python ≥ 3.10, NumPy, MDAnalysis
- deeptime (TICA)
- PyTorch and `torch_pca` (PCA only; uses a GPU if one is available)
- networkx (optional; coupling betweenness) and pandas (`normalize_features.py` only)

Units follow NAMD output: positions in Å, forces in kcal/mol/Å.

## Layout

```
do_tica.py                 component analysis CLI
do_residue_forces.py       force diagnostics CLI
calc_features.py             per-residue feature extraction CLI
normalize_features.py      cross-system z-scoring of feature tables
forceca/
  config.py                system paths, file names, atom selections
  trajectory.py            site readers (atoms / residue mean / residue sum), alignment, block averaging
  decomposition.py         PCA, TICA, PCA→TICA, held-out validation, ComponentResult
  residue_forces.py        virial check, χ-torsion detection and torque extraction
  features.py              one-pass per-residue feature extraction
  output.py                mode animations, force statistics
  cli.py                   system selection and --all-systems batch runs
  provenance.py            hashed output directories, provenance records
```

## Configuration and choosing systems

Systems are directories under a root: `--root`, defaulting to `$FORCECA_ROOT` (or the
fallback in `forceca/config.py`). Each script takes one of:

- a system name under the root, e.g. `python do_tica.py sysA_1 ...`
- a path to a system directory, e.g. `python do_tica.py /data/runs/sysA_1 ...`
- `--all-systems`: every directory under the root that contains a `.done` file or
  folder

File naming within a system directory lives in one function, `_system_files` in
`forceca/config.py`, which returns the PSF, force, coordinate and optional velocity
paths and the atom selection (`protein`, or `segid P1 P2` for the sbd2 systems). The
coordinate trajectory must hold instantaneous positions written at the same steps as
the forces.

**Batch runs.** With `--all-systems`, each system is checked before any trajectory is
opened, and only missing or out-of-date outputs are computed: an output is current if
it exists for the same settings (same hashed directory) and the input files are
unchanged. In `do_tica.py`, a cached decomposition is reused, validation reruns only if
its output is missing, and animations are rewritten only if `--peak-displacement`
changed. A failing system is logged and skipped; the batch exits with status 1 if any
failed. `--recompute` forces everything. For `calc_features.py --slow-modes`, use a
`{system}` placeholder and a wildcard for the hash, e.g.
`--slow-modes "pcatica-10-100-1000-res-coor_*/{system}.components.npz"`.

## Component analysis: `do_tica.py`

```bash
python do_tica.py SYSTEM [-a {tica,pca,pca_then_tica,all}] [-r] [-c | -v] [options]
```

| Option | Default | Meaning |
|---|---|---|
| `-a`, `--analysis` | `all` | which analyses to run (`--algorithm` is an alias) |
| `-r`, `--residue` | off | one site per residue instead of per atom |
| `--force-reduce` | `sum` | residue-mode forces: `sum` (net force on the residue) or `mean`; ignored otherwise |
| `-c` / `-v` | forces | analyse coordinates / velocities instead of forces |
| `-b`, `--block` | 10 | block size in raw frames for temporal averaging |
| `-l`, `--lagtime` | = block | TICA lag in raw frames; must be a multiple of the block size |
| `-p`, `--n-pca` | 20 | PCA dimensions passed to TICA in `pca_then_tica` |
| `-n`, `--num-components` | 50 | components kept (capped at `--n-pca` for PCA→TICA) |
| `-e`, `--epsilon` | 1e-6 | cutoff for near-null directions of C00 in TICA |
| `--start` | 0 | first raw frame used |
| `--coord-stride` | 1 | coordinate frame = data frame × coord-stride |
| `--validate` | off | fit on the first half, report held-out autocorrelations |
| `--peak-displacement` | 3.0 | largest per-site displacement in mode animations (Å) |
| `-o`, `--output-root` | `.` | where output directories are created |
| `--recompute` | off | ignore cached results |

Example:

```bash
python do_tica.py ubiquitin -a pca_then_tica -r -b 100 -l 1000 -p 10 --validate
```

### What the pipeline does

1. **Site values.** Per atom, or per residue. Residue positions are the unweighted
   mean of the residue's atoms. Residue forces default to the sum: forces internal to
   the residue cancel, and the sum is the force conjugate to rigidly translating the
   residue, which keeps stiffness identities exact.
2. **Alignment.** Every frame is aligned to the first frame by an SVD (Kabsch)
   fit on the coordinate sites. Coordinates get rotation and translation; forces and
   velocities get rotation only.
3. **Block averaging.** Aligned frames are averaged over non-overlapping blocks of
   `-b` frames. This uses every frame (unlike striding), suppresses fast vibrational
   noise, and shrinks the number of rows. It is a low-pass filter: processes with
   timescales comparable to the block are suppressed, so keep the lag several blocks
   long.
4. **Decomposition.**
   - *PCA*: ranks directions by variance.
   - *TICA*: ranks directions by autocorrelation at the lag, after whitening (so it
     ignores amplitude). Uses deeptime with `scaling=None` and `epsilon > 0`.
   - *PCA→TICA*: TICA inside the top `--n-pca` principal components. Whitening
     amplifies poorly estimated low-variance directions, so plain TICA overfits badly
     when features are many and independent samples few; the PCA step removes those
     directions first.
   - ICs are ordered by **signed** eigenvalue, slowest first. (deeptime orders by
     magnitude, which lets strongly anticorrelated, oscillatory directions outrank
     slow ones.)
5. **Patterns.** For every method, each component's spatial pattern is the
   regression of the centred data onto its projection, scaled to one standard
   deviation of the component. Patterns are in data units, comparable across modes
   and methods, and always in the full per-site feature space (also for PCA→TICA).
   For TICA this equals C00·mᵢ, the activation pattern of the filter.

### Validation (`--validate`)

The model is fitted on the first half of the trajectory, and the lag
autocorrelation of each IC is measured on both halves (`<prefix>.heldout.txt`:
IC, train, held-out).

- **Real slow mode:** both values high and similar (held-out ≥ ~70–80% of train).
- **Overfit mode:** substantial train value, held-out near zero.
- **Noise floor:** the scatter of the tail ICs' held-out values.
- **Reproducible negative values** on both halves are genuine anticorrelation
  (oscillation or aliased vibration at that lag), not noise.
- To choose `--n-pca`, compare the sum of squared held-out autocorrelations of the
  top few ICs across several values; it rises, then plateaus or falls as noise enters.

Use validation to decide what to trust; use the full-data fit for features.

## Force diagnostics: `do_residue_forces.py`

```bash
python do_residue_forces.py SYSTEM [--virial] [--chi] [options]   # both by default
```

| Option | Default | Meaning |
|---|---|---|
| `--virial-level` | `residue` | `residue` or `atom` |
| `--chis` | `1 2` | which side-chain torsions to extract |
| `-s`, `--stride` | 10 | frame stride (equal-time statistics converge quickly) |
| `--start`, `--stop` | all | frame range |
| `--coord-stride` | 1 | as above |
| `-T`, `--temperature` | 300 | simulation temperature (K); set it to match the run |
| `-o`, `--output-root`, `--recompute` | | as above |

### Virial check

In canonical equilibrium, the position of a site and the force conjugate to moving it
satisfy ⟨δp·f⟩ = −3kT. The check computes this covariance in the aligned frame for
every site and divides by its expectation, which includes a small, computable
correction for the six rigid-body degrees of freedom removed by alignment. The ratio
should be 1 within its standard error. (The lab-frame form of the identity is exact
but unusable: the static offset of each site from the protein centre multiplies the
force noise and swamps the signal.)

Output `<prefix>.virial.txt`: label, ratio, SEM (from 10 contiguous chunks),
expected value, and |⟨f⟩|/rms(f) in the aligned frame.

Deviations point to time-averaged rather than instantaneous forces or positions,
thermostat forces in the output, missing force terms, wrong units or temperature,
positions and forces from different steps, or molecules broken by periodic wrapping.

**Run the residue-level check before trusting any force-derived feature.** At atom
level, atoms in constrained bonds (`rigidBonds all`: every bond to hydrogen) do not
satisfy the identity and come out below 1; atoms with no constrained bonds should
still be near 1. Constraint forces cancel within each residue, so the residue level is
unaffected.

### χ torques

χ1 (rotation about CA→CB) and χ2 (CB→Cγ) torsions are found from the PSF bonds.
Gly, Ala and Pro are skipped, as is any side chain bonded outside its residue (for
example a disulfide). For each torsion and frame:

τ = ê · Σᵢ (rᵢ − r_b) × Fᵢ over the atoms the torsion rotates, with ê along the axis.

- τ = −∂U/∂χ for the IUPAC χ angle (checked by finite differences).
- Bond and angle forces drop out, because the rotation preserves them, as do forces
  internal to the rotating group (including constraint forces). Only dihedral and
  nonbonded terms remain: packing, hydrogen bonds, salt bridges.
- ⟨τ²⟩/kT = ⟨∂²U/∂χ²⟩ exactly, a torsional stiffness in kcal/mol/rad².
- ⟨τ⟩ = 0 exactly (χ is periodic), so a large |z| for the mean flags a problem or
  non-stationarity.
- No alignment is needed: the axial torque is invariant to global rotation.

Outputs: `<prefix>.chi.npz` (per-frame torques and angles, labels, statistics) and
`<prefix>.chi.txt` (per torsion: mean, mean_z, rms, stiffness, excess kurtosis).

## Outputs and provenance

Each output directory is named `<readable>_<hash>/`. The readable part summarises the
main settings (e.g. `pcatica-10-100-1000-res-sum`); the 8-character hash covers
**every** setting that affects the result except the system name, so changing any
option, including ones not in the readable part, gives a new directory. Files inside
are named by system.

| Directory | Contents |
|---|---|
| `features-…` | `avgforce.npy`, `rmsforce.npy` (aligned mean force and RMS force per site) |
| `pca-…`, `tica-…`, `pcatica-…` | `components.npz`, `heldout.txt`, mode animations `-<k>.xtc` with `.gro`/`.pdb` |
| `virial-<level>-<stride>_…` | `virial.txt` |
| `chi-<stride>_…` | `chi.npz`, `chi.txt` |

Every directory has a `settings.json` with its full settings. Every computed result
has a `<system>.provenance.json` with:

- parameters, command line, host and creation time
- input files (path, size, modification time)
- code version: git commit and dirty flag when available, plus a hash of the
  package source either way
- library versions

Results are reused only if the parameters match and the input files are unchanged;
otherwise they are recomputed. `<system>.modes.json` records the animation scale,
which affects only the `.xtc` files.

`components.npz` loads as a `ComponentResult`:

```python
from forceca.decomposition import ComponentResult
r = ComponentResult.load("pcatica-10-100-1000-res-sum_33a98e9e/ubiquitin.components.npz")
r.patterns      # (n_features, k): data change per +1σ of each component
r.eigenvalues   # PCA: variances; TICA: autocorrelation at the lag
r.timescales()  # TICA implied timescales, in raw frames
r.projections   # (n_rows, k); r.frames gives the first raw frame of each row
r.provenance    # the provenance record
```

## Findings so far

- **TICA on forces finds little slow structure.** Forces decorrelate within tens of
  picoseconds. At lags of tens of ps the slow part is too weak to estimate in 10 ns;
  at sub-ps lags, unaveraged forces are dominated by reproducible oscillations
  (negative eigenvalues), consistent with vibrations aliased by 60 fs sampling.
- **Sampling limits.** In 10 ns, the number of independent samples at a lag is roughly
  T / lag. Implied timescales above ~1 ns are unreliable, and per-residue features
  should be checked for stability across trajectory halves.
- **Force TICA modes are real but fast.** At 600 fs lag, PCA→TICA ICs validate well
  (train ≈ held-out, autocorrelation up to ~0.26), but implied timescales stay at
  ~0.5 ps as the lag grows, and everything is noise by ~3 ps. The spectrum has no
  gap, so individual modes are poorly defined. This regime is captured more directly
  by the force-ACF features.
- **Mode patterns can look structured even when the ICs are noise**, because patterns
  are shaped by the covariance. Slowness must come from the autocorrelations, not from
  how a mode looks. Sheet-parallel force modes most likely reflect stiff backbone
  (peptide) terms along the strands.
- **Localized, anticorrelated clusters** in force modes are expected at residue level:
  each pairwise interaction pushes its two residues in opposite directions.
- **Virial check (one system, 17,000 frames, T = 293 K):** residue level passes
  (median ratio 1.011); atom level is ~0.8, explained by `rigidBonds all`. Phe106 is
  the largest outlier at both levels, with scattered ring-atom values suggesting ring
  flips or a slow rearrangement near residues 104–106.

## Per-residue features: `calc_features.py`

```bash
python calc_features.py SYSTEM -T 293 [--vdos] [--slow-modes PATH --n-slow K] [options]
```

One pass over the force and coordinate trajectories (and the velocity trajectory with
`--vdos`). Equal-time features use every `--sample-stride`-th frame (default 10);
time-correlation features use every frame, in contiguous segments of `--acf-segment`
frames (default 4096). Check the `dt` reported in the log, or pass `--dt-ps 0.06`.

| Option | Default | Meaning |
|---|---|---|
| `-s`, `--sample-stride` | 10 | stride for equal-time features |
| `-T`, `--temperature` | 300 | simulation temperature (K) |
| `--dt-ps` | DCD header | time between frames (ps) |
| `--no-acf` | off | skip force-ACF features (then only sampled frames are read) |
| `--acf-max-lag-ps`, `--acf-segment` | 6, 4096 | ACF range and segment length |
| `--vdos`, `--vdos-edges` | off, `0 1 3` | velocity power per band (THz; last band runs to Nyquist) |
| `--slow-modes`, `--n-slow` | none, 5 | `components.npz` from a residue-mode coordinate PCA→TICA run, and how many validated ICs to use; may contain `{system}` and wildcards (see below) |
| `--directional` | off | also split features along / perpendicular to the chain tangent (see below) |
| `--n-stiff-modes` | 10 | force PCA modes for `stiff_mode_participation` |
| `--seq-cut` | 4 | sequence separation counted as long range |
| `--edge-z` | 4 | significance threshold for coupling-network edges |
| `--chis` | `1 2` | side-chain torsions |

Outputs, in `residue-features-s<stride>[-dir][-slow<k>]_<hash>/`:

| File | Contents |
|---|---|
| `<system>.features.tsv` | one row per residue: `segid resid resname terminus` + features |
| `<system>.columns.tsv` | units and description of every column |
| `<system>.stability.tsv` | Pearson/Spearman correlation of each feature between trajectory halves |
| `<system>.arrays.npz` | 2D data for later use: coupling matrix (significant edges), unbiased squared couplings and their z-scores, force ACF curves, velocity spectra, force-PCA eigenvalues |
| `<system>.provenance.json` | as above |

### Features

| Group | Columns | Notes |
|---|---|---|
| QC | `virial_ratio`, `virial_sem` | should be ~1 |
| Translational stiffness | `stiff_trace`, `stiff_max_frac`, `stiff_fa`, `stiff_axis_cb_cos` | ⟨δF δFᵀ⟩/kT of the residue force sum; anisotropy in a local N–CA–C frame; stiffest axis vs CA→CB. Dominated by covalent backbone terms |
| Fluctuation | `pos_msf`, `stiffness_ratio` | ⟨\|δR\|²⟩; local-to-effective stiffness ratio ≥ 1 (mixes anisotropy, collective coupling and anharmonicity; slowest to converge) |
| Distribution shape | `force_kurtosis`, `pos_kurtosis` | Mardia excess kurtosis, 0 for a Gaussian; negative position kurtosis suggests flat or multimodal wells |
| Coupling network | `coupling_total`, `coupling_longrange_frac`, `coupling_partners`, `coupling_betweenness` | off-diagonal blocks of the force covariance / kT (direct mechanical coupling) |
| Force PCA | `stiff_mode_participation` | share of the stiffest collective force modes |
| Side chains | `chi{1,2}_stiffness`, `_kurtosis`, `_mean_z`, `_circstd` | NaN where the torsion does not exist; large \|mean_z\| flags poor equilibration |
| Force ACF | `facf_t0`, `facf_int`, `facf_lobe`, `facf_lobe_t` | decorrelation time, positive-lobe integral, cage-rebound depth and time |
| Velocity spectrum | `vdos_<lo>_<hi>THz` | fraction of power per band; affected by aliasing above Nyquist (8.3 THz at 60 fs) |
| Slow modes | `slow_participation`, `slow_amplitude`, `slow_mean_force` | from validated coordinate ICs; slow mean force = block-averaged forces regressed onto them |

**Directional split (`--directional`).** Each frame, every residue gets a chain frame:
the tangent t = CA(i−1)→CA(i+1) (one-sided at chain ends and gaps) and two perpendicular
directions. Features with `_par` use the force component along t, `_perp` the
perpendicular plane (averaged per direction): `stiff_par`/`stiff_perp`,
`force_kurtosis_par`/`_perp`, the four force-ACF features, and velocity bands with
`--vdos`. The tangent component carries most of the covalent peptide-link forces; the
perpendicular one is more environment-dominated, so this is a cheap partial substitute
for a nonbonded-only rerun. `coupling_long_frac` is the share of squared coupling
along the axis between the two residues: ≈1 for central, contact-like coupling, ≈1/3
for isotropic coupling. For a central pair potential the longitudinal part reflects the
contact's curvature and the transverse part its tension. Projections onto fixed axes
avoid the eigenvector ambiguity of `stiff_max_frac`/`stiff_axis_cb_cos` for nearly
isotropic tensors. Check `stability.tsv` and the correlation between `_par` and `_perp`
versions before keeping both.

**Slow modes for many systems.** `--slow-modes` takes a `{system}` placeholder and
wildcards, so the hash in a `do_tica.py` directory name need not be typed:
`--slow-modes "pcatica-10-100-1000-res-coor_*/{system}.components.npz"`. The pattern
must match exactly one file per system; if several runs share the readable name
(different `--epsilon`, say), add more of the directory name. The pattern, not the
resolved path, goes into the settings hash, so all systems share one output directory;
the resolved file is recorded among the inputs, and a change to it triggers a recompute.

**Coupling noise.** Block norms of a noisy covariance are biased upward, and summed over
all residues that bias swamps sparse couplings. The extractor therefore estimates each
squared block norm without bias, as the elementwise product of covariances from two
independent halves of the data, and sums those before taking square roots. Partner
counts and betweenness use only edges significant at `--edge-z`, with the noise scale
calibrated from the data. A small positive floor remains in `coupling_total` for
uncoupled residues.

**Stability.** Every feature is also computed on each trajectory half. Low
between-half correlation means a feature mostly reflects sampling noise for this
system, or that residues genuinely don't differ in it. Equal-time features converge
fastest; `stiffness_ratio`, `pos_kurtosis` and slow-mode features need the most sampling.

### Normalization across systems

```bash
python normalize_features.py all.tsv sysA/*.features.tsv sysB/*.features.tsv ...
```

Concatenates the tables (adding `system` and `source` columns) and adds a `<name>_z`
column for each feature, z-scored within residue classes: residue name (HSD/HSE/HSP
kept distinct), with N- and C-terminal residues as their own classes. Classes with
fewer than `--min-count` residues (default 10) get NaN. Keep the raw values too, and
use ablations to see what each contributes.

### Not yet implemented

- Nonbonded-only stiffness from a force rerun with bonded and nonbonded terms split
  (e.g. OpenMM force groups), to separate environment from covalent connectivity.
- Force→motion coupling (time-lagged force/coordinate analysis).
