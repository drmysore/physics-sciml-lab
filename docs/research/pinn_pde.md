# Physics-Informed Neural Networks for 1D PDEs (`pinn_pde`)

## Overview

`physics_sciml_lab.pinn_pde` implements Physics-Informed Neural Networks (PINNs) in pure PyTorch (`float64`, CPU) using higher-order reverse-mode automatic differentiation (`torch.autograd.grad(..., create_graph=True, retain_graph=True)`) and compares them honestly against exact analytical solutions and classical numerical solvers (pure NumPy, no SciPy).

All timings below are single-threaded CPU SciML simulation measurements (`PyTorch 2.16.0+cpu`, `NumPy 2.5.5`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`), not GPU training benchmarks.

## Mathematical Formulation

A smooth `tanh` MLP with built-in affine input normalization to `[-1, 1]` parameterizes the trial field $u_\theta$. Differentiation is always performed with respect to physical coordinates `(x, t)` so autograd applies the chain rule automatically through input scaling. Optimization uses a two-stage schedule: Adam warmup followed by strong-Wolfe L-BFGS in `float64` (avoiding `float32` rounding floors in line searches).

### 1. 1D Poisson Equation (`-u''(x) = f(x)` on `[0, 1]`)

Test solution: $u(x) = \sin(\pi x) + 0.5\sin(2\pi x)$ with forcing $f(x) = \pi^2 \sin(\pi x) + 2\pi^2 \sin(2\pi x)$ and Dirichlet boundaries $u(0) = g_0$, $u(1) = g_1$.

- **Hard-BC ansatz**: $u(x) = (1 - x)g_0 + x g_1 + x(1 - x) N_\theta(x)$, enforcing endpoints identically to machine precision.
- **Soft-BC penalty**: $u(x) = N_\theta(x)$ trained with $\mathcal{L} = \mathcal{L}_{\mathrm{PDE}} + w_{\mathrm{BC}} \cdot \frac{1}{2}\big((u(0)-g_0)^2 + (u(1)-g_1)^2\big)$.

| Method (`N_c = 64`) | Rel L2 | Max Abs Err | BC Err | PDE RMS | CPU Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hard-BC ansatz | 4.839e-07 | 8.343e-07 | 0.000e+00 | 2.145e-03 | 3.905 |
| Soft-BC penalty (`w=100`) | 2.601e-05 | 3.750e-05 | 2.739e-05 | 2.828e-02 | 2.497 |

Eliminating the competing boundary penalty lowers relative L2 error by ~54x and removes boundary residual completely.

#### Collocation-Point Sensitivity (`N_c`, Hard-BC)

| `N_c` | Rel L2 | Max Abs Err | BC Err | PDE RMS | CPU Time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8.718e-03 | 1.328e-02 | 0.000e+00 | 2.329e+00 | 1.438 |
| 16 | 2.930e-04 | 4.659e-04 | 0.000e+00 | 1.927e-01 | 2.541 |
| 32 | 1.402e-05 | 1.606e-05 | 0.000e+00 | 7.949e-03 | 3.360 |
| 64 | 1.242e-06 | 2.258e-06 | 0.000e+00 | 1.383e-03 | 3.604 |
| 128 | 1.422e-06 | 2.560e-06 | 0.000e+00 | 1.046e-03 | 5.035 |

Between `N_c = 8` and `N_c = 64`, relative L2 drops by ~7,000x as aliasing/under-sampling vanishes. Above `N_c = 64`, accuracy saturates around `~1e-6`, bounded by the network/optimizer budget (`adam_steps=250`, `lbfgs_steps=200`) rather than collocation density.

### 2. 1D Heat Equation (`u_t = alpha * u_xx` on `[0, 1] x [0, 0.5]`)

With `alpha = 0.1`, zero Dirichlet BCs, and $u(x, 0) = \sin(\pi x) + 0.5\sin(2\pi x)$:

$$u(x, t) = e^{-\alpha \pi^2 t} \sin(\pi x) + 0.5 e^{-4\alpha \pi^2 t} \sin(2\pi x)$$

- **PINN hard IC+BC ansatz**: $u(x, t) = u_0(x) + (t / T)\, x(1 - x)\, N_\theta(x, t)$, using 2D Latin hypercube collocation points.
- **Crank-Nicolson FD baseline**: pure-NumPy second-order implicit scheme using a pre-factored tridiagonal Thomas solver.

| Solver | Discretization | Rel L2 | Max Abs Err | IC Err | BC Err | CPU Time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PINN (hard IC+BC) | `N_c=400` | 8.600e-05 | 1.850e-04 | 0.000e+00 | 0.000e+00 | 15.991 |
| Crank-Nicolson FD | `nx=101, nt=200` | 6.236e-05 | 7.119e-05 | 0.000e+00 | 0.000e+00 | 0.0891 |

On a simple 1D linear parabolic PDE, Crank-Nicolson FD is ~180x faster and slightly more accurate than the CPU PINN.

### 3. 1D Viscous Burgers Equation (`u_t + u u_x = nu u_xx` on `[-1, 1] x [0, 0.5]`)

Classic steepening benchmark with `nu = 0.01 / pi`, $u(x, 0) = -\sin(\pi x)$, and $u(\pm 1, t) = 0$.

- **PINN hard IC+BC ansatz**: $u(x, t) = -\sin(\pi x) + (t / T)(1 - x^2) N_\theta(x, t)$.
- **Reference solver**: dealiased (2/3 rule) Fourier pseudo-spectral integrating-factor RK4 (IF-RK4) in conservative form $N(u) = -\frac{1}{2}\partial_x(u^2)$.
- **Cole-Hopf conditioning note**: For $u(x, 0) = -\sin(\pi x)$, the exact Cole-Hopf transform uses $\phi(x, 0) = \exp(-\cos(\pi x)/(2\pi\nu))$. At `nu = 0.01 / pi`, $1/(2\pi\nu) = 50$, spanning $e^{\pm 50} \approx 10^{43}$ and losing float64 precision during FFT cancellation. Therefore `burgers_cole_hopf_solution` guards against $1/(2\pi\nu) > 15$ and is used to cross-verify the spectral solver in the well-conditioned regime (`nu = 0.05`, `t_final = 0.4`, `nx = 128`, `nt = 400`, measured rel L2 = `2.081e-11`).

| Solver | Discretization | Rel L2 vs Ref | Max Abs Err | IC Err | BC Err | PDE RMS | CPU Time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PINN (hard IC+BC) | `N_c=800` | 1.335e-02 | 2.123e-01 | 0.000e+00 | 1.225e-16 | 2.220e-01 | 39.223 |
| Spectral IF-RK4 (ref) | `nx=256, nt=400` | 0.000e+00 (ref) | 0.000e+00 | 0.000e+00 | 0.000e+00 | n/a | 0.2173 |

Although the global relative L2 error is 1.335%, the localized max error (`0.2123`) and PDE residual RMS (`0.2220`) reveal the difficulty uniform LHS collocation has near the steepening internal layer at `x = 0` without shock-adaptive sampling or causal time weighting. Meanwhile, the pseudo-spectral IF-RK4 solver runs ~180x faster on CPU.

## Takeaways

1. Hard-BC/IC trial functions eliminate multi-objective penalty balancing and guarantee zero boundary/initial error to machine precision.
2. For 1D forward PDE solves on CPU, classical FD and spectral solvers dominate PINNs by two orders of magnitude in wall time and typically match or beat accuracy.
3. For nonlinear steepening layers (viscous Burgers), global relative L2 can mask localized peak errors near `x = 0`; max error and PDE residual RMS should always be reported alongside relative L2.
