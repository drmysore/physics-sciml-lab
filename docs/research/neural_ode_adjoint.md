# Continuous-Time Adjoint Sensitivity Method for Neural ODEs

Single-threaded CPU SciML simulation (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) in [neural_ode_adjoint.py](file:///home/antigravity/drmysore/physics-sciml-lab/src/physics_sciml_lab/neural_ode_adjoint.py), verified by [test_neural_ode_adjoint.py](file:///home/antigravity/drmysore/physics-sciml-lab/tests/test_neural_ode_adjoint.py). All measurements are CPU SciML simulations (PyTorch `float64` for gradient-parity verification, `float32` for dynamics training and activation-graph memory scaling), not GPU kernel timings.

## Mathematical Formulation

### Continuous-Time O(1)-Memory Adjoint Method (Chen et al., 2018)

Given a continuous hidden-state dynamics model parameterized by $\theta$,

$$\frac{dz}{dt} = f_\theta(t, z(t)), \qquad z(t_0) = z_0,$$

evaluated on a strictly increasing observation grid $t_0 < t_1 < \dots < t_{K-1}$ with scalar loss $L(z(t_0), \dots, z(t_{K-1}))$, define the adjoint state $a(t) = \frac{dL}{dz(t)}$.

Rather than backpropagating through every intermediate forward RK4 stage ($O(N_{\text{steps}})$ autograd graph memory), `AdjointODEFunc`:

1. Integrates $z(t)$ forward under `torch.no_grad()` with fixed-step classical RK4 and saves **only** the terminal state $z(t_{K-1})$ (cloned so full trajectory storage is not retained), the time grid $t$, and the parameter tensors $\theta$.
2. Integrates the augmented ODE backward from $t_{K-1}$ to $t_0$ with negative step size $\Delta t = (t_{i-1} - t_i) / M$:

$$\frac{dz}{dt} = f_\theta(t, z), \qquad \frac{da}{dt} = -a^\top \frac{\partial f_\theta(t, z)}{\partial z}, \qquad \frac{d}{dt}\!\left(\frac{\partial L}{\partial \theta}\right) = -a^\top \frac{\partial f_\theta(t, z)}{\partial \theta}.$$

3. At each observation time $t_{i-1}$ (going backward from $K-1$ down to $1$), applies the exact multi-time-point jump condition:

$$a(t_{i-1}^-) = a(t_{i-1}^+) + \frac{\partial L}{\partial z(t_{i-1})}.$$

Each RK4 stage computes both VJPs in a single call to `torch.autograd.grad(..., grad_outputs=-a, allow_unused=True, retain_graph=False)`, immediately freeing its local computation graph so autograd graph memory remains $O(1)$ in $N_{\text{steps}}$.

### Benchmark Systems

1. **Damped cubic spiral oscillator** (Chen et al., 2018):
   $$\dot{x} = -0.1 x^3 + 2.0 y^3, \qquad \dot{y} = -2.0 x^3 - 0.1 y^3, \qquad z_0 = (2.0, 0.0).$$
   Trained on $t \in [0.0, 10.0]$ (`dt = 0.05`) and evaluated on held-out extrapolation $t \in (10.0, 20.0]$. Both `neural_ode_adjoint` and `discrete_mlp` share the same 2-hidden-layer scaled-cubic `SiLU` architecture (1,282 params), with `discrete_gru` matched at 1,351 params.
2. **Lotka-Volterra predator-prey dynamics**:
   $$\dot{x} = \alpha x - \beta x y, \qquad \dot{y} = \delta x y - \gamma y,$$
   with $\alpha = 1.5, \beta = 1.0, \gamma = 3.0, \delta = 1.0$, $z_0 = (1.0, 1.0)$, and exact conserved invariant:
   $$V(x, y) = \delta x - \gamma \ln x + \beta y - \alpha \ln y.$$
   Trained in log-state coordinates $(u, v) = (\ln x, \ln y)$ (guaranteeing strict positivity $x, y > 0$) on $t \in [0.0, 6.0]$ (`dt = 0.1`) and extrapolated to $t \in (6.0, 14.0]$.

All three models share identical mini-batch shooting windows (`batch_time`, `batch_size`, exact sample index sequence), Adam optimizer, gradient clipping (`max_norm = 5.0`), and cosine annealing schedule.

## Key Findings (CPU SciML Simulation)

### Adjoint Gradient Parity

Verified in `float64` on a time-dependent nonlinear ODE (`n_obs = 7`, `substeps = 8`, `T = 1.2`) against both direct backprop-through-RK4 (`autograd_rk4`) and central finite differences (`central_fd`, `eps = 1e-6`):

| Loss mode | Reference | Param max rel err | Param cos sim | z0 max rel err | z0 cos sim | z(0) recon err |
|---|---|---:|---:|---:|---:|---:|
| `final` | `autograd_rk4` | `3.564e-11` | `1.0000000000` | `1.112e-12` | `1.0000000000` | `4.452e-14` |
| `final` | `central_fd` | `2.807e-09` | `1.0000000000` | `2.804e-10` | `1.0000000000` | `4.452e-14` |
| `multi_point` | `autograd_rk4` | `6.235e-11` | `1.0000000000` | `1.521e-12` | `1.0000000000` | `4.452e-14` |
| `multi_point` | `central_fd` | `3.024e-09` | `1.0000000000` | `2.711e-10` | `1.0000000000` | `4.452e-14` |

Both final-time and multi-time-point observation losses match direct RK4 autograd to $O(10^{-11})$ relative error and central finite differences to $O(10^{-9})$ relative error, with backward state reconstruction $z(T) \to z(0)$ accurate to `4.452e-14`.

### Activation-Graph Memory Scaling (`O(1)` vs `O(N_steps)`)

Measured via BFS over `loss.grad_fn.next_functions` and `torch.autograd.graph.saved_tensors_hooks` (`batch = 16`, `hidden = 32`, `float32`):

| Method | N_steps | Autograd nodes | Saved tensors | Saved bytes | Fwd+Bwd (ms) |
|---|---:|---:|---:|---:|---:|
| `autograd_rk4` | 16 | 731 | 418 | 565,508 | 27.13 |
| `autograd_rk4` | 64 | 2,891 | 1,666 | 2,261,636 | 118.17 |
| `autograd_rk4` | 256 | 11,531 | 6,658 | 9,046,148 | 454.79 |
| `autograd_rk4` | 1,024 | 46,091 | 26,626 | 36,184,196 | 1,886.88 |
| `adjoint_rk4` | 16 | 11 | 9 | 5,136 | 96.36 |
| `adjoint_rk4` | 64 | 11 | 9 | 5,136 | 182.01 |
| `adjoint_rk4` | 256 | 11 | 9 | 5,136 | 719.04 |
| `adjoint_rk4` | 1,024 | 11 | 9 | 5,136 | 2,987.28 |

At `N_steps = 1024`, `adjoint_rk4` cuts autograd graph nodes by **4,190x** (`11` vs `46,091`) and saved-tensor memory by **7,045x** (`5,136 B` vs `36,184,196 B`), while staying strictly constant across the 64x increase in step count. As expected, single-threaded CPU wall time is ~1.6x slower at `N_steps = 1024` (`2,987.28 ms` vs `1,886.88 ms`) because the backward pass re-integrates `z(t)` alongside the adjoint state.

### Damped Cubic Spiral & Lotka-Volterra Extrapolation

- **Lotka-Volterra predator-prey** (`t in [0, 6]` train, `(6, 14]` held-out extrapolation, ground-truth RK4 invariant drift `3.367e-06`):
  - `neural_ode_adjoint` (1,218 params): `Train MSE = 9.019e-05`, **`Extrap MSE = 1.002e-04`**, **`Max |ΔV| = 1.835e-02`** (`Mean |ΔV| = 3.670e-03`), `Min state = 0.257`, `4.82 s`.
  - `discrete_mlp` (1,218 params): `Train MSE = 6.663e-03`, `Extrap MSE = 1.523e-01` (**1,520x higher**), `Max |ΔV| = 4.714e-01` (**25.7x larger**), `0.88 s`.
  - `discrete_gru` (1,226 params): `Train MSE = 1.197e+00`, `Extrap MSE = 2.807e+00`, `Max |ΔV| = 1.401e+00`, `1.07 s`.
- **Damped cubic spiral oscillator** (`t in [0, 10]` train, `(10, 20]` held-out extrapolation):
  - `neural_ode_adjoint` (1,282 params) achieves **18x lower shooting loss** (`4.137e-05` vs `7.562e-04`) and **2.9x lower full-rollout train MSE** (`1.475e-02` vs `4.327e-02`) than parameter-matched `discrete_mlp`.
  - On held-out `t in (10, 20]`, `discrete_mlp` shows lower raw MSE (`3.006e-02` vs `2.568e-01`) for this run; because the spiral contracts toward the origin outside the training shell, small residual velocity bias near `(0, 0)` induces phase drift over long rollouts in the unconstrained Neural ODE, whereas excess damping in the discrete stepper contracts closer to zero.
  - Across both systems, `discrete_gru` starts each mini-batch shooting window with zero hidden state (`h = 0`), limiting long-horizon rollout fidelity relative to Markovian vector-field models.

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_neural_ode_adjoint.py -q
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -m physics_sciml_lab.neural_ode_adjoint
```

## References

- Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. K. (2018). *Neural Ordinary Differential Equations*. NeurIPS 2018.
- Pontryagin, L. S., Boltyanskii, V. G., Gamkrelidze, R. V., & Mishchenko, E. F. (1962). *The Mathematical Theory of Optimal Processes*. Interscience.
- Lotka, A. J. (1925). *Elements of Physical Biology*. Williams & Wilkins.
- Volterra, V. (1926). *Fluctuations in the abundance of a species considered mathematically*. Nature, 118, 558–560.
