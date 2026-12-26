# Computational Physics & Scientific ML Lab

CPU-verifiable PyTorch and NumPy reference implementations, **61 passing CPU unit tests**, and reproducible benchmarks spanning symplectic integrators, Hamiltonian Neural Networks, PINNs, Fourier Neural Operators (zero-shot super-resolution), D2Q9 Lattice Boltzmann fluids, and 2D Lennard-Jones molecular dynamics.

> **Scope note:** All results in this repo are single-threaded **CPU numerical/SciML simulations**, **not** GPU kernel timings.

## Implemented Modules

| Module | Technique & Scope | Headline Result (`RESULTS.md`) |
|---|---|---|
| [`hamiltonian_nn.py`](src/physics_sciml_lab/hamiltonian_nn.py) | Symplectic integrators (Euler, Verlet, Yoshida4) + HNN vs MLP | Kepler `L_z` conserved to `1.121e-14` (`yoshida4`); noisy pendulum HNN cuts true energy drift `8.043e-02 → 1.148e-02` |
| [`pinn_pde.py`](src/physics_sciml_lab/pinn_pde.py) | Autograd PINNs for 1D Poisson, Heat, and viscous Burgers PDEs | Poisson hard-BC rel L2 `4.839e-07` vs soft `2.601e-05`; Heat `8.600e-05` vs CN `6.236e-05`; Burgers vs IF-RK4 `1.335e-02` |
| [`fno_navier.py`](src/physics_sciml_lab/fno_navier.py) | Dealiased spectral Burgers/2D Navier-Stokes + 1D FNO operator | Taylor-Green rel L2 `8.264e-16`; zero-shot SR `FNO1d`: `0.0292 (N=64) → 0.0239 (N=128/256)` vs `CNN1d` `0.4835` |
| [`lbm_verlet.py`](src/physics_sciml_lab/lbm_verlet.py) | D2Q9 BGK LBM fluids + 2D Lennard-Jones Velocity Verlet MD | Equilibrium moments `<=4.441e-16`; Poiseuille rel L2 `1.249e-03`; NVE energy drift `7.287e-05`, `g(r)` peak `2.897` |

## Docs & Reproducibility

- [`RESULTS.md`](RESULTS.md) — Generated benchmark tables across all 4 modules.
- Research notes: [`hamiltonian_nn`](docs/research/hamiltonian_nn.md) · [`pinn_pde`](docs/research/pinn_pde.md) · [`fno_navier`](docs/research/fno_navier.md) · [`lbm_verlet`](docs/research/lbm_verlet.md).

```bash
pip install -e ".[dev]"
OMP_NUM_THREADS=1 pytest -q
PYTHONPATH=src OMP_NUM_THREADS=1 python -m benchmarks.run_all
```
