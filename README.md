# tau_mech

Code and numerical records for the paper *Local Contact Networks Set Tau
Amyloidogenic Motif Accessibility and Predict Shear-Induced Exposure in
Condensates*.

The study follows the solvent exposure of Tau's two amyloidogenic
hexapeptides, ${}^{275}$VQIINK and ${}^{306}$VQIVYK, under condensate
deformation. Three parts, each computed from deposited or simulated data:

1. **Exposure and its determinants.** Accessibility of both motifs is computed
   for 2,075 deposited conformers from three Protein Ensemble Database entries,
   together with the non-local contacts that bury them. Global size (radius of
   gyration) accounts for about 1% of exposure variance, while transient
   contacts bury a motif by 1.35 and 1.24 ensemble standard deviations after
   adjusting for compaction.
2. **Deformation at the coordinate level.** Eighty full-length conformers are
   affinely deformed to $D = 0.2$, $0.3$ and $0.5$, accessibility is
   recomputed from the transformed atoms, and motif contacts are recounted on
   the deformed structures. The measured response is six to seven times the
   equilibrium regression prediction, and the map increases the contact count,
   so the gain is local surface geometry.
3. **Droplet mechanics.** A two-dimensional smoothed-particle-hydrodynamics
   solver measures how a viscous droplet deforms under shear in a Couette
   channel. Interpolating between converged plateaus places $D = 0.5$ at
   $Ca_s = 0.037$, which is 5.7 Pa for a micrometre-scale droplet at the
   measured interfacial tension.

The mutation panel compares matched residues in wild-type and mutant K18
conformations built in place, which isolates the static packing effect of
$\Delta$K280 and of P301L on a fixed backbone.

## Data

| Entry | Construct | Conformers | Residues | Source |
|---|---|---|---|---|
| PED00422 | Tau-441 (2N4R), residues 1-441 | 1,000 | 441 | IDPConformerGenerator |
| PED00192 | K18, residues 243-372 | 75 | 130 | SAXS-reweighted MD |
| PED00443 | K18, residues 243-372 | 1,000 | 130 | idpGAN |

The three archives sit in `data/` (136 MB) under Git LFS because
`PED00422_ensembles.tar.gz` exceeds GitHub's per-file limit. They are stored
byte for byte, so the SHA-256 digests in `outputs/provenance.json` verify them.
Each archive is a pair of nested gzip tarballs around a PDB file, and
`tau_mech/io.py::open_ensemble_pdb` streams the PDB without extracting it.

```bash
git lfs install
git clone https://github.com/amywang2010/tau-mechanobiology
cd tau-mechanobiology
git lfs pull          # only if the data/ files are pointers
```

The Bayesian weights of PED00192 are not distributed with the coordinates, so
its 75 conformers carry equal weight throughout. PED00443 is generative and is
more compact than the SAXS-refined K18 ensemble, which is why it is retained as
a stress test of the contact analysis and enters no structural conclusion.

## Install

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows
.venv/bin/python -m pip install -r requirements.txt       # POSIX
```

The analyses run on Python 3.15 with the versions pinned in
`requirements.lock`. Only the five direct dependencies in `requirements.txt`
are required, and the test suite runs without the PED archives.

## Reproduce

Run from the repository root. Each stage writes a JSON record under `outputs/`
and every number in the paper is read from those records.

```bash
# 1. per-conformer descriptors and rASA (the longest data stage)
python scripts/preprocess.py --all
python scripts/summarize.py

# 2. exposure, contacts, kinematics, stress mapping (about 2 min)
python scripts/positive_channel_analysis.py

# 3. affine deformation and contact dose-response, 80 conformers
#    (about 7 min with 10 workers)
python scripts/affine_exposure.py --n-models 80 --workers 10

# 4. mutation panel on the SAXS-refined K18 ensemble, 75 conformers
python scripts/mutation_sasa_validation.py --n-models 75

# 5. droplet validation and shear sweep (about 30 h of CPU across 6 rates)
python scripts/diag_surface_tension.py
python scripts/sph_audit.py --steps 50765     # single core, about 5 h
python scripts/sph_sweep_parallel.py --max-workers 6

# 6. SASA probe-point convergence, 40 conformers
python scripts/sasa_convergence.py --n-models 40 --workers 10

# 7. figures
python scripts/make_conference_figures.py
```

Stages 2 to 4, 6 and 7 read the committed records and the PED archives, and
stage 5 needs no data at all because the solver builds its own lattice. The
per-conformer arrays in `outputs/PED00*/ensemble_data.npz` are committed, so
stages 2 to 4 rerun in minutes without repeating stage 1.

```bash
python -m pytest tests/ -q
```

## Method parameters

| Parameter | Value |
|---|---|
| PDB parsing | fixed-width columns, hydrogens dropped |
| SASA | Shrake-Rupley, 480 Fibonacci probe points, 1.4 Å probe |
| van der Waals radii | C 1.80, N 1.65, O 1.40, S 1.85 Å (Chothia) |
| rASA reference | Tien et al. 2013 maximum residue accessibility |
| Contact | minimum heavy-atom distance below 4, 5 or 6 Å, sequence separation of at least 5 |
| Motifs | VQIINK = 275-280, VQIVYK = 306-311 (Tau-441 numbering, offset +242 for K18) |
| Affine map | volume-preserving prolate, principal stretches from $D$, gyration-tensor frame |
| Droplet | 2D WCSPH, $R^{*} = 3$, $\lambda = 10$, $h = 1.0$, spacing 0.5, time step 0.008 |
| Material | $R = 1\,\mu$m, $\sigma = 1.56\times10^{-4}$ N/m, $\mu_d = 3.5$ Pa s |

## Records

| Record | Contents |
|---|---|
| `outputs/positive_channel/positive_channel.json` | ensemble statistics, burial with and without the compaction adjustment, contact dose-response, exposure fractions, viscosity and Weissenberg sensitivity, stress mapping |
| `outputs/affine/affine_exposure.json` | per-conformer accessibility at each deformation, clashes, contacts on the base and deformed coordinates, contact accounting |
| `outputs/mutation/mutation_sasa_n75.json` | per-conformer wild type and mutant exposure for the 75 K18 conformers |
| `outputs/sph/sph_shear_sweep.json` | per-rate deformation traces and plateau fits |
| `outputs/sph/laplace_calibration.json` | effective surface tension and its radius dependence |
| `outputs/sasa_convergence.json` | motif rASA at 480, 960 and 1,920 probe points per atom |
| `outputs/provenance.json` | SHA-256, size and source URL of each archive |

## Validation

The test suite covers PDB parsing (multi-model, hydrogen filtering, nested
archive streaming), residue numbering and motif mapping, geometry (radius of
gyration, end-to-end distance, contacts), SASA (analytic single-sphere limit,
occlusion, order invariance), graph construction, the SPH core (kernel
normalisation, pair search, lattice density, deformation descriptors, step
stability, wall pinning) and the Couette measurement layer. Continuous
integration runs the suite and a byte-compile of every module on each push.

The droplet solver is checked against analytic limits before any sweep data
are used: permutation invariance, the six-criterion zero-shear gate over the
full run, the Laplace law against radius (linear, with an effective tension of
106.4% of nominal), and linear Couette profiles. Capillary numbers use the
measured local shear rate across the channel centre. `sph_audit.py` writes the
zero-shear gate to `outputs/sph/audits/` and takes about five hours for the
full 50,765 steps used in the paper.

The exposure measurement is checked for sampling convergence: quadrupling the
probe-point count from 480 to 1,920 moves motif rASA by less than 0.004 on
average, against ensemble standard deviations of 0.076 and 0.086.

## Scope and limits

The droplet is two-dimensional, Newtonian and simulated at one resolution, so
the stress threshold belongs to that geometry. The material parameters come
from a PEG-containing full-length Tau condensate. The affine map is unrelaxed
and the mutation panel is static packing on fixed backbones. The exposure
percentages come from dilute single-chain sensitivity, which a dense condensate
will modify through inter-chain excluded volume.

## Layout

```
tau_mech/        core library (io, sasa, geometry, descriptors, sph, pipeline)
scripts/         analysis, solver drivers and figure generation
outputs/         canonical JSON records and per-conformer arrays
figures/         paper figures, regenerated by scripts/make_conference_figures.py
data/            PED archives (Git LFS)
tests/           unit tests, no data required
.github/         continuous integration
```
