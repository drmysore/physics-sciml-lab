# Hamiltonian Neural Networks & Symplectic Integrators

Single-threaded CPU numerical/SciML simulation (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) in [hamiltonian_nn.py](file:///home/antigravity/drmysore/physics-sciml-lab/src/physics_sciml_lab/hamiltonian_nn.py), verified by [test_hamiltonian_nn.py](file:///home/antigravity/drmysore/physics-sciml-lab/tests/test_hamiltonian_nn.py). All measurements are CPU numerical/SciML simulations (NumPy `float64` for classical integrators, PyTorch `float32` for neural models), not GPU kernel timings.

## Mathematical Formulation

### Separable Hamiltonians

All three benchmark systems take the separable form

$$H(q, p) = T(p) + V(q), \qquad \dot{q} = \nabla_p T(p), \qquad \dot{p} = -\nabla_q V(q).$$

1. **Harmonic oscillator** (`dim = 1`): $H = \frac{p^2}{2m} + \frac{1}{2} k q^2$, with exact closed-form trajectory used for convergence-order verification.
2. **Nonlinear pendulum** (`dim = 1`): $H = \frac{p^2}{2 m l^2} + m g l (1 - \cos q)$, with exact libration period computed via the arithmetic-geometric mean elliptic integral $K(\sin^2(q_0/2))$.
3. **Planar Kepler 2-body orbit** (`dim = 2`): $H = \frac{1}{2}\|p\|^2 - \frac{\mu}{\|q\|}$ ($e = 0.6$, $a = 1$, $\mu = 1$), with three exact invariants:
   - Total energy $H(q, p) = -\frac{\mu}{2a}$
   - Out-of-plane angular momentum $L_z = x p_y - y p_x = \sqrt{\mu a (1 - e^2)}$
   - Laplace-Runge-Lenz (LRL) vector $A = p \times L - \mu \hat{r}$ with magnitude $\|A\| = \mu e$

### Classical Integrators

| Method | Order | Symplectic | Time-reversible |
|---|---:|---:|---:|
| `forward_euler` | 1 | no | no |
| `rk4` | 4 | no | no |
| `symplectic_euler` | 1 | yes | no |
| `velocity_verlet` | 2 | yes | yes |
| `yoshida4` (Forest-Ruth / Yoshida 1990) | 4 | yes | yes |

The 4th-order Forest-Ruth / Yoshida step composes three Velocity Verlet substeps with weights $w_1 = (2 - 2^{1/3})^{-1}$ and $w_0 = -2^{1/3} (2 - 2^{1/3})^{-1}$. All three symplectic methods preserve the canonical symplectic 2-form ($M^\top J M = J$ with $J = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}$), verified numerically via finite-difference Jacobians in the test suite.

### Hamiltonian Neural Network (HNN) vs Baseline MLP

Following Greydanus et al. (2019), `HamiltonianNN` parameterizes a scalar energy $H_\theta(q, p)$ and computes the canonical vector field via PyTorch autograd:

$$\left[\dot{q}, \dot{p}\right] = \left[\frac{\partial H_\theta}{\partial p},\ -\frac{\partial H_\theta}{\partial q}\right].$$

By equality of mixed partials, the learned flow is identically divergence-free (Liouville's theorem):

$$\nabla \cdot X_{H_\theta} = \frac{\partial^2 H_\theta}{\partial q \partial p} - \frac{\partial^2 H_\theta}{\partial p \partial q} \equiv 0.$$

Both `HamiltonianNN` (4,417 params) and `BaselineVectorFieldNN` (4,482 params) use a 2-hidden-layer `tanh` MLP (width 64, orthogonal init), trained with Adam + cosine annealing for 900 full-batch steps on 25 short trajectories (`t_span = 3.0`, 30 samples/traj, 750 points) and rolled out with identical RK4 integration over 5 held-out trajectories (`dt = 0.05`, `n_steps = 600`, `T = 30.0`).

## Key Findings (CPU Simulation)

### Symplectic vs Non-Symplectic Integrators

- **Harmonic oscillator** (`dt = 0.1`, `n_steps = 4000`, `T = 400` ≈ 63.7 periods):
  - `forward_euler` blows up exponentially (`Max |ΔH| = 9.649e+16`).
  - `rk4` drifts monotonically downward (`Max |ΔH| = 2.774e-05`, slope `-6.936e-08`).
  - `yoshida4` stays tightly bounded (`Max |ΔH| = 3.832e-06`, slope `-2.676e-11`, **2,590x smaller secular drift slope** than RK4).
- **Nonlinear pendulum** (`q0 = 2.0 rad`, `dt = 0.1`, `n_steps = 4000`, `T = 400` ≈ 47.9 periods):
  - `forward_euler` drifts by `1.983e+01`.
  - `yoshida4` holds `Max |ΔH| = 1.145e-05` with slope `1.170e-10` vs RK4's `4.167e-05` and slope `-1.024e-07` (**875x smaller slope**).
- **Kepler 2-body orbit** (`mu = 1, a = 1, e = 0.6`, `dt = 0.02`, `n_steps = 9425`, 30 orbits):
  - All three symplectic integrators conserve angular momentum $L_z$ to floating-point roundoff (`5.662e-15` to `1.121e-14`) vs RK4 (`1.854e-06`) and Forward Euler (`3.375e-01`).
  - `yoshida4` reduces secular energy slope by **5,300x** relative to RK4 (`1.041e-11` vs `-5.524e-08`) and achieves smaller LRL magnitude/eccentricity drift (`|Δ||A||| = 8.482e-06` vs `9.055e-06`).
  - Vector LRL drift `||ΔA||` is larger for `yoshida4` (`1.410e-03`) than `rk4` (`5.115e-05`) over 30 orbits because symplectic splitting preserves a rotationally invariant but slightly non-Keplerian shadow Hamiltonian $\tilde{H} = H + \mathcal{O}(\Delta t^4) H_4$, inducing bounded perihelion precession.

### HNN vs Baseline MLP Vector Field

- **Harmonic oscillator, clean (`σ = 0.0`)**: HNN lowers rollout MSE by **8.7x** (`3.399e-03` vs `2.960e-02`) and true energy drift by **3.7x** (`2.817e-03` vs `1.035e-02`), while conserving learned $H_\theta$ to `1.144e-06`.
- **Harmonic oscillator, noisy (`σ = 0.1`)**: HNN lowers rollout MSE by **14.2x** (`2.227e-03` vs `3.170e-02`) and true energy drift by **20.4x** (`8.134e-03` vs `1.660e-01`), conserving $H_\theta$ to `9.537e-07`.
- **Nonlinear pendulum, clean (`σ = 0.0`)**: HNN lowers rollout MSE (`3.615e-03` vs `5.495e-03`) and true energy drift by **5.2x** (`3.763e-03` vs `1.950e-02`), conserving $H_\theta$ to `9.537e-07`.
- **Nonlinear pendulum, noisy (`σ = 0.1`)**: HNN still reduces true energy drift by **7.0x** (`1.148e-02` vs `8.043e-02`) and conserves $H_\theta$ to `7.629e-07`. Trajectory MSE is higher (`2.379e-02` vs `6.015e-03`) because small curvature/frequency error learned from noisy gradients accumulates as phase shift over `T = 30.0`, even while the orbit remains confined to a near-exact energy shell.

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_hamiltonian_nn.py -q
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -m physics_sciml_lab.hamiltonian_nn
```

## References

- Yoshida, H. (1990). *Construction of higher order symplectic integrators*. Physics Letters A, 150(5–7), 262–268.
- Forest, E., & Ruth, R. D. (1990). *Fourth-order symplectic integration*. Physica D, 43(1), 105–117.
- Hairer, E., Lubich, C., & Wanner, G. (2006). *Geometric Numerical Integration*. Springer.
- Greydanus, S., Dzamba, M., & Yosinski, J. (2019). *Hamiltonian Neural Networks*. NeurIPS 2019.
