# Calderon Problem: Numerical Solvers

Numerical comparison of three reconstruction methods for the 2D Calderon inverse conductivity problem on the unit disk.

Given boundary voltage-to-current measurements (the Dirichlet-to-Neumann map), recover the interior conductivity distribution.

## Methods

| Label | Method | Type |
|-------|--------|------|
| **A** | Linearized (Calderon/Born) | Non-iterative, small-contrast baseline |
| **B** | Gauss-Newton with Tikhonov | Iterative, general-purpose workhorse |
| **B-TV** | Gauss-Newton with Total Variation | Iterative, edge-preserving variant |
| **C** | D-bar (Nachman) | Non-iterative, mathematically exact in principle |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the full experiment matrix (3 methods x 4 phantoms x 4 noise levels) and generate all plots:

```bash
python run_experiments.py
```

Results (plots and metrics) are saved to `results/`.

## Project Structure

```
calderon/
  mesh.py        Domain meshing (Triangle), pixel grids, interpolation
  forward.py     P1 FEM forward solver, stiffness assembly, DtN map
  phantoms.py    Test conductivity phantoms (circular, two-blob, Shepp-Logan, Gaussian)
  data.py        Synthetic data generation and noise model
  method_a.py    Linearized reconstruction (truncated SVD / Tikhonov)
  method_b.py    Gauss-Newton reconstruction (Tikhonov and TV regularization)
  method_c.py    D-bar reconstruction (Faddeev Green's function, CGO solutions)
  metrics.py     Quantitative metrics (L2 error, SSIM, contrast recovery, etc.)
  plots.py       All plotting routines
docs/
  plan.md        Detailed implementation plan and mathematical background
results/         Output directory for plots and saved metrics
```

## Test Phantoms

1. **Single circular inclusion** -- conductivity bump inside a disk
2. **Two inclusions** -- one conductive, one resistive, non-symmetric
3. **Shepp-Logan style** -- multiple elliptical inclusions at varying contrasts
4. **Smooth Gaussian** -- smooth conductivity variation

## Outputs

The experiment runner produces seven plot types:

1. **Reconstruction gallery** -- side-by-side comparison across methods and phantoms
2. **Noise sensitivity curves** -- L2 error and SSIM vs. noise level
3. **Gauss-Newton convergence** -- cost functional vs. iteration
4. **D-bar resolution tradeoff** -- reconstruction quality vs. spectral cutoff K
5. **Computation time** -- wall-clock comparison across methods
6. **Contrast recovery scatter** -- recovered vs. true contrast
7. **Cross-section profiles** -- 1D slices through reconstructions

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| Fine mesh area | 0.0005 | For data generation (avoids inverse crime) |
| Coarse mesh area | 0.005 | For inverse solves |
| Boundary points | 64 | Discretization of the unit circle |
| Fourier truncation M | 10 | Modes for Method A |
| Excitations L | 16 | Trigonometric patterns for Method B |
| D-bar K_max | 4.0 | Spectral cutoff for Method C |
| Noise levels | 0.01%-5% | Relative Gaussian noise on DtN data |
