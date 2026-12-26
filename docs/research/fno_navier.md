# Fourier Neural Operator and Pseudo-Spectral Burgers / Navier-Stokes

CPU SciML reference implementation in [fno_navier.py](../../src/physics_sciml_lab/fno_navier.py) with tests in [test_fno_navier.py](../../tests/test_fno_navier.py). All runs were executed on CPU with `OMP_NUM_THREADS=1` and `torch.set_num_threads(1)` (`torch 2.16.0+cpu`, `numpy 2.5.5`, `pytest 9.2.0`).

## Mathematical Formulation

### 1D Viscous Burgers (Pseudo-Spectral)

On the periodic domain $[0, L)$ (default $L = 2\pi$), the conservative form is:

$$\partial_t u + \frac{1}{2} \partial_x (u^2) = \nu \partial_{xx} u$$

In Fourier space with 2/3-rule dealiasing mask $M_{2/3}$ (`|k_idx| < N/3`):

$$\partial_t \hat{u} = -\nu k^2 \hat{u} - i k M_{2/3} \mathcal{F}\!\left(\frac{1}{2} u_d^2\right), \quad u_d = \mathcal{F}^{-1}(M_{2/3} \hat{u})$$

The conservative flux form makes the $k = 0$ mode identically stationary ($\partial_t \hat{u}_0 = 0$), conserving mean mass to machine precision. For $\nu > 0$, kinetic energy $E(t) = \frac{1}{2L} \int u^2\, dx$ satisfies $\frac{dE}{dt} = -\frac{\nu}{L} \int u_x^2\, dx \le 0$.

Exact analytical verification uses the periodic Cole-Hopf solution from $\phi(x, t) = c + e^{-\nu t} \cos(x)$ ($c = 2 > 1$):

$$u(x, t) = -\frac{2\nu \phi_x}{\phi} = \frac{2\nu e^{-\nu t} \sin(x)}{c + e^{-\nu t} \cos(x)}$$

### 2D Incompressible Navier-Stokes (Vorticity-Streamfunction)

On the doubly periodic domain $[0, L)^2$:

$$\partial_t \omega + \nabla \cdot (\mathbf{u} \omega) = \nu \nabla^2 \omega + f$$

The streamfunction satisfies $-\nabla^2 \psi = \omega$ ($\hat{\psi} = \hat{\omega} / |\mathbf{k}|^2$ for $\mathbf{k} \ne 0$, $\hat{\psi}(0, 0) = 0$), giving velocity $\hat{u} = i k_y \hat{\psi}$ and $\hat{v} = -i k_x \hat{\psi}$. Velocity is divergence-free by construction ($\nabla \cdot \mathbf{u} = 0$ in spectral space). The conservative flux form $-\left(i k_x \mathcal{F}(u_d \omega_d) + i k_y \mathcal{F}(v_d \omega_d)\right)$ with 2/3 dealiasing preserves mean vorticity (net circulation) to machine precision.

For unforced viscous decay ($f = 0, \nu > 0$), both kinetic energy $E(t) = \frac{1}{2}\langle u^2 + v^2 \rangle$ and enstrophy $Z(t) = \frac{1}{2}\langle \omega^2 \rangle$ decay monotonically, obeying:

$$\frac{dE}{dt} = -2\nu Z(t)$$

Exact analytical verification uses the decaying Taylor-Green vortex $\omega(x, y, t) = 2 \sin(x) \sin(y) e^{-2\nu t}$, whose advective term vanishes identically and whose energy and enstrophy decay as $e^{-4\nu t}$.

### Time Stepping (ETD-RK4 and RK4)

Both solvers support classical RK4 and Cox-Matthews ETD-RK4 (`method="etdrk4"`, default). ETD-RK4 treats the stiff viscous diffusion operator $L = -\nu |\mathbf{k}|^2$ exactly and evaluates coefficients via Kassam-Trefethen (2005) contour averaging on the unit circle for $|\Delta t L| < 1$ to eliminate cancellation near $\mathbf{k} = 0$.

### Compact 1D Fourier Neural Operator (`FNO1d`)

- `SpectralConv1d`: retains the lowest `modes` Fourier modes using `norm="forward"` `rfft`/`irfft` (discretization-invariant normalization), storing real and imaginary weights with shape `(modes, in_channels, out_channels)` and evaluating the mode-wise linear map via `torch.bmm`.
- `FNO1d`: concatenates periodic coordinate features $(\sin x, \cos x)$ to $u_0(x)$, applies a pointwise `1x1` lifting layer, `n_layers` Fourier blocks `GELU(SpectralConv1d(x) + Conv1x1(x))`, and a pointwise projection head. With no fixed-grid spatial convolutions, the learned operator evaluates directly at arbitrary grid resolutions `N`.
- Baselines:
  - **Persistence**: $\hat{u}(x, T) = u_0(x)$.
  - **`MLP1d`**: fixed-grid MLP trained at `N=64`; evaluated at `N=128/256` via linear interpolation down to 64 and back up.
  - **`CNN1d`**: circular-padded local 1D CNN (`kernel_size=5`). Unlike the MLP it executes directly at `N=128/256`, but its physical receptive field shrinks by $2\times$ at `N=128` and $4\times$ at `N=256`.

## Measured CPU Benchmark Results

Command:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -c "from physics_sciml_lab.fno_navier import run_benchmark; print(run_benchmark())"
```

### Overview (CPU SciML Simulation)

Pseudo-spectral 1D viscous Burgers and 2D incompressible vorticity-streamfunction Navier-Stokes solvers (2/3-dealiased FFT + Cox-Matthews ETD-RK4) paired with a compact 1D Fourier Neural Operator (`FNO1d`), executed on CPU (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`).

### 1D Viscous Burgers Pseudo-Spectral Verification

Exact Cole-Hopf solution (`nu=0.05`, `T=0.5`, `dt=0.005`), plus ETD-RK4 empirical temporal convergence order `3.99` across `dt=[0.04, 0.02, 0.01]` (expected ~4.0).

| Grid N | Cole-Hopf rel L2 | Max mass drift | Energy change |
| ---: | ---: | ---: | ---: |
| 32 | 1.341e-06 | 1.952e-18 | -4.636e-05 |
| 64 | 5.334e-13 | 2.148e-18 | -4.636e-05 |
| 128 | 3.600e-15 | 2.102e-18 | -4.636e-05 |

### 2D Navier-Stokes Vorticity-Streamfunction Verification

Exact decaying Taylor-Green vortex (`nu=0.05`, `T=0.5`, `dt=0.01`). Multi-mode unforced decay (`48x48`, `nu=0.02`, `T=0.6`) energy-enstrophy balance relative error: `6.222e-08`.

| Grid | Taylor-Green rel L2 | Max mean-w drift | Max abs(div u) | E(T)/E(0) | Z(T)/Z(0) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 32x32 | 1.045e-15 | 7.210e-18 | 1.592e-32 | 0.9048 | 0.9048 |
| 48x48 | 8.264e-16 | 9.059e-18 | 2.746e-32 | 0.9048 | 0.9048 |

### 1D Burgers Operator Benchmark and Zero-Shot Super-Resolution

Models trained strictly at `N=64` on `192` samples (`nu=0.05`, `T=0.5`, 90 epochs, batch size 64, AdamW + cosine schedule) and evaluated on `64` unseen continuous initial conditions sampled at `N=64`, `N=128`, and `N=256` against pseudo-spectral truth.

| Model | Params | Train (s) | rel L2 N=64 | rel L2 N=128 (zero-shot) | rel L2 N=256 (zero-shot) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Persistence (`u_0`) | 0 | 0.00 | 0.6389 | 0.6386 | 0.6386 |
| MLP1d (interp resize) | 33088 | 0.60 | 0.2678 | 0.2574 | 0.2572 |
| CNN1d (circular k=5) | 5977 | 3.08 | 0.0715 | 0.3653 | 0.4835 |
| FNO1d (modes=12, w=24) | 44617 | 7.64 | 0.0292 | 0.0239 | 0.0239 |

CPU batch inference latency (`64` trajectories): FNO1d `7.51 ms` (`N=64`), `43.74 ms` (`N=256`) vs pseudo-spectral ETD-RK4 `64.13 ms` (`N=64`), `137.77 ms` (`N=256`).

## Interpretation and Scope

- **Spectral accuracy and invariants**: Both solvers achieve machine-precision conservation of mass/circulation (`~1e-18`), spectral convergence to exact analytical solutions (`3.600e-15` for Cole-Hopf at `N=128`; `8.264e-16` for Taylor-Green at `48x48`), `3.99` empirical ETD-RK4 temporal order, and `6.222e-08` energy-enstrophy balance error during multi-mode 2D decay.
- **Zero-shot super-resolution**: `FNO1d` trained strictly at `N=64` reaches `0.0292` relative $L^2$ error on unseen `N=64` inputs and `0.0239` at both `N=128` and `N=256` (a 26.7x error reduction vs persistence). By contrast, `CNN1d` degrades sharply from `0.0715` (`N=64`) to `0.3653` (`N=128`) and `0.4835` (`N=256`) because its fixed grid-space kernel shrinks in physical space. The slightly lower error at `N=128`/`256` relative to `N=64` reflects reduced aliasing of high-frequency harmonics produced by the pointwise `GELU` nonlinearities.
- **Scope limits**: Experiments are small-scale CPU SciML benchmarks with fixed viscosity ($\nu = 0.05$) and smooth bandlimited periodic initial conditions ($K = 6$). They do not benchmark GPU kernels, shock-dominated inviscid regimes, or parametric viscosity generalization.

## Verification

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_fno_navier.py -q
```

Result: `13 passed in 33.66s`.
