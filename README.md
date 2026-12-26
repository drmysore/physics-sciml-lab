# Computational Physics & Scientific ML Lab

CPU-verifiable PyTorch and NumPy reference implementations, **102 passing CPU unit tests**, and reproducible benchmarks spanning symplectic integrators, Hamiltonian/Lagrangian NNs, PINNs, Fourier Neural Operators, D2Q9 LBM fluids, 2D Lennard-Jones MD, `O(1)`-memory continuous-time adjoint Neural ODEs, DDPM vs Rectified Flow Matching on phase space, and Split-Operator FFT Schrödinger TDSE.

> **Scope note:** All results in this repo are single-threaded **CPU numerical/SciML simulations**, **not** GPU kernel timings.

## Implemented Modules (8)

| Module | Technique & Scope | Headline Result (`RESULTS.md`) |
|---|---|---|
| [`hamiltonian_nn.py`](src/physics_sciml_lab/hamiltonian_nn.py) | Symplectic integrators (Euler, Verlet, Yoshida4) + HNN vs MLP | Kepler `L_z` conserved to `1.121e-14` (`yoshida4`); noisy pendulum HNN cuts true energy drift `8.043e-02 → 1.148e-02` |
| [`pinn_pde.py`](src/physics_sciml_lab/pinn_pde.py) | Autograd PINNs for 1D Poisson, Heat, and viscous Burgers PDEs | Poisson hard-BC rel L2 `4.839e-07` vs soft `2.601e-05`; Heat `8.600e-05` vs CN `6.236e-05`; Burgers vs IF-RK4 `1.335e-02` |
| [`fno_navier.py`](src/physics_sciml_lab/fno_navier.py) | Dealiased spectral Burgers/2D Navier-Stokes + 1D FNO operator | Taylor-Green rel L2 `8.264e-16`; zero-shot SR `FNO1d`: `0.0292 (N=64) → 0.0239 (N=128/256)` vs `CNN1d` `0.4835` |
| [`lbm_verlet.py`](src/physics_sciml_lab/lbm_verlet.py) | D2Q9 BGK LBM fluids + 2D Lennard-Jones Velocity Verlet MD | Equilibrium moments `<=4.441e-16`; Poiseuille rel L2 `1.249e-03`; NVE energy drift `7.287e-05`, `g(r)` peak `2.897` |
| [`lagrangian_nn.py`](src/physics_sciml_lab/lagrangian_nn.py) | Euler-Lagrange autograd LNN on single & chaotic double pendulum | Double pendulum `λ_max=1.606 ± 0.309 s⁻¹`; noisy LNN cuts true energy drift `1.674e+02 → 3.521` |
| [`neural_ode_adjoint.py`](src/physics_sciml_lab/neural_ode_adjoint.py) | Custom `O(1)`-memory adjoint RK4 sensitivity + Lotka-Volterra | `N=1024`: `7,045×` saved-tensor reduction (`5,136 B` vs `36.2 MB`); parity `3.56e-11`; `1,520×` better LV extrap MSE |
| [`diffusion_phys.py`](src/physics_sciml_lab/diffusion_phys.py) | DDPM vs Rectified Flow Matching + physics guidance (2D phase space) | Double-well `NFE=4`: `fm_rk2` `SW1=0.0303` vs DDPM `0.4430` (`14.6×`); guidance cuts energy MAE `30.3×` |
| [`spectral_schrodinger.py`](src/physics_sciml_lab/spectral_schrodinger.py) | Split-operator FFT TDSE: coherent state, tunneling & 2D double-slit | Heisenberg `0.500000000020`; tunneling `0.00979` vs `0.00977`; double-slit visibility `0.9641` |

## Docs & Reproducibility

- [`RESULTS.md`](RESULTS.md) — Generated benchmark tables across all 8 modules.
- Research notes: [`hamiltonian_nn`](docs/research/hamiltonian_nn.md) · [`pinn_pde`](docs/research/pinn_pde.md) · [`fno_navier`](docs/research/fno_navier.md) · [`lbm_verlet`](docs/research/lbm_verlet.md) · [`lagrangian_nn`](docs/research/lagrangian_nn.md) · [`neural_ode_adjoint`](docs/research/neural_ode_adjoint.md) · [`diffusion_phys`](docs/research/diffusion_phys.md) · [`spectral_schrodinger`](docs/research/spectral_schrodinger.md).

```bash
pip install -e ".[dev]"
OMP_NUM_THREADS=1 pytest -q
PYTHONPATH=src OMP_NUM_THREADS=1 python -m benchmarks.run_all
```
