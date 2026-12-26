# Lagrangian Neural Networks & Chaotic Double Pendulum

Single-threaded CPU numerical/SciML simulation (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) in [lagrangian_nn.py](file:///home/antigravity/drmysore/physics-sciml-lab/src/physics_sciml_lab/lagrangian_nn.py), verified by [test_lagrangian_nn.py](file:///home/antigravity/drmysore/physics-sciml-lab/tests/test_lagrangian_nn.py). All measurements are CPU numerical/SciML simulations (NumPy `float64` for analytical Euler-Lagrange RK4 integration, PyTorch `float32` for autograd `LagrangianNN` and baseline MLP), not GPU kernel timings.

## Mathematical Formulation

### Analytical Euler-Lagrange Systems

Given generalized coordinates $q \in \mathbb{R}^d$, velocities $\dot{q} \in \mathbb{R}^d$, and autonomous Lagrangian $L(q, \dot{q}) = T(q, \dot{q}) - V(q)$, the Euler-Lagrange equation is

$$\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{q}}\right) - \frac{\partial L}{\partial q} = 0 \implies \ddot{q} = \left(\frac{\partial^2 L}{\partial \dot{q}^2}\right)^{-1}\left(\frac{\partial L}{\partial q} - \frac{\partial^2 L}{\partial \dot{q}\,\partial q}\dot{q}\right).$$

1. **Nonlinear single pendulum** (`dof = 1`): $L = \frac{1}{2} m l^2 \dot{\theta}^2 - m g l (1 - \cos\theta)$, yielding $\ddot{\theta} = -\frac{g}{l}\sin\theta$ and exact AGM elliptic-integral libration period $T(\theta_0) = 2\pi\sqrt{l/g} / \operatorname{AGM}(1, \cos(\theta_0/2))$.
2. **Chaotic double pendulum** (`dof = 2`): with $\Delta = \theta_1 - \theta_2$,

$$T = \frac{1}{2}(m_1 + m_2)l_1^2 \dot{\theta}_1^2 + \frac{1}{2} m_2 l_2^2 \dot{\theta}_2^2 + m_2 l_1 l_2 \dot{\theta}_1 \dot{\theta}_2 \cos\Delta,$$

$$V = (m_1 + m_2) g l_1 (1 - \cos\theta_1) + m_2 g l_2 (1 - \cos\theta_2).$$

The symmetric positive-definite mass matrix $M(q) = \partial^2 L / \partial \dot{q}^2$ has determinant $m_2 l_1^2 l_2^2 (m_1 + m_2 \sin^2\Delta) > 0$, and the exact forcing RHS $f = \partial L/\partial q - (\partial^2 L/\partial \dot{q}\,\partial q)\dot{q}$ simplifies (after cancellation of the $\dot{\theta}_1\dot{\theta}_2\sin\Delta$ cross-term) to

$$f_1 = -m_2 l_1 l_2 \dot{\theta}_2^2 \sin\Delta - (m_1 + m_2) g l_1 \sin\theta_1, \qquad f_2 = m_2 l_1 l_2 \dot{\theta}_1^2 \sin\Delta - m_2 g l_2 \sin\theta_2.$$

In `float64`, the analytical Cramer solve agrees with PyTorch autograd applied to `lagrangian_torch` to `2.33e-11` (diagonal damping) and `6.10e-11` (normal-equation Tikhonov damping) at $\lambda = 10^{-12}$.

### Chaos & Lyapunov Divergence

Using classical RK4 (`dt = 0.005`, `T = 50.0 s`, SI gravity `g = 9.81`):

- Twin-trajectory divergence initializes two copies separated by $\varepsilon = 10^{-8}$ in $\theta_1$ and tracks Euclidean phase-space distance $\|\mathbf{s}_2(t) - \mathbf{s}_1(t)\|$ over $15\text{ s}$.
- Benettin's method periodically renormalizes a tangent perturbation every `20` steps (`0.1 s`) over `250` intervals (`25.0 s`) to estimate the finite-time maximal Lyapunov exponent $\lambda_{\max}$.

### Lagrangian Neural Network vs Baseline MLP

Following Cranmer et al. (2020), `LagrangianNN` parameterizes a single scalar Lagrangian $L_\theta(q, \dot{q})$ with a 2-hidden-layer `Softplus` MLP (width 64, orthogonal init) over periodic angle features $[\sin q, \cos q, \dot{q}]$, ensuring exact $2\pi$-periodicity in $q$ without branch cuts at $\pm\pi$. Accelerations are computed through second-order PyTorch autograd with a Tikhonov normal-equation damping guard:

$$\left(H^\top H + \lambda I\right)\ddot{q} = H^\top r, \qquad H = \frac{\partial^2 L_\theta}{\partial \dot{q}^2}, \quad r = \frac{\partial L_\theta}{\partial q} - \frac{\partial^2 L_\theta}{\partial \dot{q}\,\partial q}\dot{q}, \quad \lambda = 10^{-6}.$$

Because $H^\top H + \lambda I$ is strictly symmetric positive definite for every real symmetric matrix $H$ and $\lambda > 0$, the solve remains smooth and well-posed even when $H$ is indefinite at initialization or singular ($H = 0$).

The learned energy follows from the Legendre transform

$$E_\theta(q, \dot{q}) = \dot{q}^\top \frac{\partial L_\theta}{\partial \dot{q}} - L_\theta(q, \dot{q}),$$

which satisfies $\frac{dE_\theta}{dt} \equiv 0$ identically along any autonomous Euler-Lagrange flow (verified directly via autograd in `test_lagrangian_nn.py`).

`BaselineAccelerationNN` shares the identical input encoding, `Softplus` backbone, depth, and width, predicting $\ddot{q}$ directly (`4,481` vs `4,481` params for `dof = 1`; `4,738` vs `4,673` params for `dof = 2`, a `1.4%` difference).

## Key Findings (CPU Simulation)

### Analytical Euler-Lagrange Conservation & Chaos (`g = 9.81`, `dt = 0.005`, `T = 50.0 s`)

| System | dt | T (s) | E0 (J) | Max |ΔE| | Max |ΔE/E0| | Twin div growth (15 s) | λ_max (s⁻¹) ± SE | RK4 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_pendulum` | 0.005 | 50.0 | 15.583 | 2.076e-08 | 1.332e-09 | 6.141e+01x | 0.153 ± 0.100 | 351.6 |
| `double_pendulum` | 0.005 | 50.0 | 46.750 | 3.998e-04 | 8.552e-06 | 2.954e+09x | 1.606 ± 0.309 | 452.6 |

- On the chaotic double pendulum, RK4 preserves energy to relative drift `8.552e-06` over 50 s (`10,000` steps) while twin trajectories initially $10^{-8}$ apart diverge by **`2.954e+09x`** within 15 s.
- The estimated finite-time maximal Lyapunov exponent is **`1.606 ± 0.309 s⁻¹`**, cleanly separating chaotic dynamics from the regular single pendulum (`0.153 ± 0.100 s⁻¹`, whose modest finite-time growth reflects linear phase shear that decays as $O(\log t / t)$).

### LNN vs Baseline MLP (`m = l = g = 1.0`, Natural Dimensionless Units)

Evaluated with batched RK4 rollout across 5 held-out trajectories (`dt = 0.02`, `T = 10.0` for single pendulum, `T = 8.0` for double pendulum):

| System | Noise σ | Model | Params | Val accel MSE | Rollout MSE | Max |ΔE_true| | Max |ΔE_θ| | Train (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `single_pendulum` | 0.0 | `baseline_mlp` | 4481 | 1.647e-06 | 5.956e-06 | 2.622e-03 | n/a | 1.49 |
| `single_pendulum` | 0.0 | `lnn` | 4481 | 2.616e-04 | 9.545e-04 | 4.945e-03 | 5.913e-06 | 4.00 |
| `double_pendulum` | 0.0 | `baseline_mlp` | 4738 | 7.374e-01 | 4.033e-01 | 5.784e-01 | n/a | 2.30 |
| `double_pendulum` | 0.0 | `lnn` | 4673 | 4.938e-01 | 2.961e-01 | 1.624e+00 | 4.884e-05 | 8.92 |
| `double_pendulum` | 0.1 | `baseline_mlp` | 4738 | 7.379e-01 | 4.512e+01 | 1.674e+02 | n/a | 3.62 |
| `double_pendulum` | 0.1 | `lnn` | 4673 | 4.955e-01 | 1.607e+01 | 3.521e+00 | 7.797e-05 | 9.13 |

- **Noiseless single pendulum**: directly regressing the simple 1D field $-\sin\theta$ is easy for `baseline_mlp`, while `lnn` still conserves its learned Legendre energy $E_\theta$ to `5.913e-06`.
- **Coupled double pendulum, clean (`σ = 0.0`)**: `lnn` outperforms `baseline_mlp` on both validation acceleration MSE (`4.938e-01` vs `7.374e-01`, **1.49x lower**) and rollout MSE (`2.961e-01` vs `4.033e-01`, **1.36x lower**), conserving $E_\theta$ to `4.884e-05`.
- **Coupled double pendulum, noisy (`σ = 0.1`)**: `baseline_mlp` diverges severely in energy (`Max |ΔE_true| = 1.674e+02`), whereas `lnn` reduces validation acceleration MSE by **1.49x**, rollout MSE by **2.81x** (`1.607e+01` vs `4.512e+01`), and true energy drift by **47.5x** (`3.521e+00` vs `1.674e+02`), while conserving $E_\theta$ to `7.797e-05`.

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_lagrangian_nn.py -q
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -m physics_sciml_lab.lagrangian_nn
```

## References

- Cranmer, M., Greydanus, S., Hoyer, S., Battaglia, P., Spergel, D., & Ho, S. (2020). *Lagrangian Neural Networks*. ICLR 2020 DeepDiffEq Workshop.
- Benettin, G., Galgani, L., Giorgilli, A., & Strelcyn, J.-M. (1980). *Lyapunov characteristic exponents for smooth dynamical systems and for Hamiltonian systems*. Meccanica, 15, 9–30.
- Goldstein, H., Poole, C., & Safko, J. (2002). *Classical Mechanics* (3rd ed.). Addison-Wesley.
