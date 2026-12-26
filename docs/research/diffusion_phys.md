# DDPM vs Conditional Flow Matching on 2D Phase Space

Single-threaded CPU numerical/SciML simulation (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`) in [diffusion_phys.py](file:///home/antigravity/drmysore/physics-sciml-lab/src/physics_sciml_lab/diffusion_phys.py), verified by [test_diffusion_phys.py](file:///home/antigravity/drmysore/physics-sciml-lab/tests/test_diffusion_phys.py). All measurements are CPU numerical/SciML simulations (PyTorch `float32` for neural models, NumPy `float64` for exact sliced-Wasserstein-1 and Hamiltonian diagnostics), **not** GPU kernel timings.

## Mathematical Formulation

### Target 2D Physical Phase-Space Distributions

1. **Double-well Boltzmann equilibrium** (`DoubleWellBoltzmann`):

   $$p(q, p) \propto \exp\!\bigl(-\beta H(q, p)\bigr), \qquad H(q, p) = \frac{p^2}{2m} + a \left(\frac{q^2 - q_0^2}{q_0^2}\right)^2.$$

   Default parameters `m = 1.0`, `a = 1.0`, `q0 = 1.0`, `beta = 2.0` place symmetric potential wells at $q = \pm 1$ separated by a barrier of height $\beta a = 2.0$. Exact i.i.d. reference samples are drawn via Gaussian momentum $p \sim \mathcal{N}(0, (\beta m)^{-1})$ and vectorized rejection sampling on $q$.

2. **Nonlinear-pendulum constant-energy ring shell** (`PendulumEnergyShell`):

   $$H(q, p) = \frac{p^2}{2 m l^2} + m g l (1 - \cos q) = E_0.$$

   Default parameters `m = l = g = 1.0`, `E0 = 1.4` lie strictly below the separatrix $E_{\text{sep}} = 2mgl = 2.0$, forming a closed anharmonic libration ring. Reference samples are generated uniformly in orbit time along a high-accuracy RK4 trajectory over one exact AGM elliptic-integral period (exact microcanonical invariant measure), followed by two Newton radial projections onto $H(q, p) = E_0$ (sub-`1e-6` energy residual).

### Generative Models (Parameter-Matched)

Both models share the exact same `TimeConditionedMLP` (3 hidden layers, width 64, `SiLU`, 32-dim sinusoidal time embedding with `max_freq = 10.0`, **10,690 trainable parameters**), trained identically with AdamW (`lr = 2e-3`, cosine decay, 1500 steps, batch size 256) on standardized 2D coordinates (`n_train = 4096`, `n_eval = 2048`).

1. **DDPM** (`NoiseSchedule`, `DDPMModel`):
   - Linear (`beta_start = 1e-4`, `beta_end = 0.02`, `T = 1000`) and cosine (Nichol & Dhariwal 2021, `s = 0.008`, `T = 1000`) schedules.
   - Epsilon prediction objective: $\mathbb{E}_{t, x_0, \epsilon}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$.
   - Strided reverse ancestral sampling uses the exact posterior mean parameterized via clipped $\hat{x}_0$ (Ho et al. 2020, Eq. 7), preventing $1/\sqrt{\alpha_{\text{step}}}$ blowup on the cosine schedule at small `NFE` where $\bar{\alpha}_T \approx 2.4 \times 10^{-9}$.
2. **Conditional Flow Matching / Rectified Flow** (`FlowMatchingModel`):
   - Linear interpolant $x_t = (1 - t) x_0 + t x_1$ with $x_0 \sim p_{\text{data}}$, $x_1 \sim \mathcal{N}(0, I)$, and constant target velocity $u_t = x_1 - x_0$.
   - Backward ODE integration from $t = 1$ to $t = 0$ with **Euler** (1 NFE/step) and **RK2 midpoint** (2 NFE/step; odd `NFE = 25` executes 12 RK2 steps plus 1 final Euler step for exact NFE accounting).

### Metrics

- **Exact 2D Sliced Wasserstein-1 (`SW1`)**: Deterministic quadrature over 128 uniformly spaced angles in $[0, \pi)$, using exact sorted 1D quantile L1 distance for equal-size clouds (and exact merged-knot CDF integration when `N != M`).
- **Energy-shell error**:
  - Pendulum ring shell: exact `mean(|H(x) - E0|)` (and 95th percentile `P95 |H - E0|` for guidance evaluation).
  - Double-well Boltzmann: exact 1D Wasserstein-1 distance `W1(H(x_gen), H(x_ref))` between generated and equilibrium energies, plus well balance error `|P(q > 0) - 0.5|`.

### Optional Physics Guidance (Energy-Shell Gradient Steering)

When `guidance_scale = lambda > 0`, both samplers estimate the clean state ($\hat{x}_0 = (x_t - \sqrt{1 - \bar{\alpha}_t}\epsilon_\theta)/\sqrt{\bar{\alpha}_t}$ for DDPM, $\hat{x}_0 = x_t - t v_\theta$ for Flow Matching) and descend the clipped energy-shell penalty gradient:

$$g(\hat{x}_0) = \nabla_x \left[\frac{1}{2}\bigl(H(x) - E_0\bigr)^2\right]\Big|_{x=\hat{x}_0} = \bigl(H(\hat{x}_0) - E_0\bigr) \nabla_x H(\hat{x}_0),$$

mapped into standardized coordinates via the exact chain rule ($\sigma \odot \nabla_x H$).

## Key Findings (CPU Simulation)

### Double-Well Boltzmann Equilibrium (`beta=2.0`, `V(q)=(q^2-1)^2`)

- **Dramatic few-step advantage:** At `NFE=4`, `fm_rk2` achieves `SW1 = 0.0303` (`Energy W1 = 0.0233`, `Well |ΔP| = 0.0112`) vs `ddpm_cosine` `SW1 = 0.4430` (`Energy W1 = 0.3643`, `Well |ΔP| = 0.2524`) — **14.6x lower SW1** and **15.6x lower energy W1**.
- **25x NFE efficiency:** `fm_rk2` at `NFE=4` (`SW1 = 0.0303`) already outperforms `ddpm_cosine` at `NFE=100` (`SW1 = 0.0520`, `Energy W1 = 0.2324`).
- **Linear vs cosine DDPM on quartic potentials:** `ddpm_linear` exhibits rising `Energy W1` (`0.2978` at `NFE=4` to `0.7785` at `NFE=100`) because rapid low-`t` variance decay pushes a small fraction of samples into the steep $q^4$ potential tail; `ddpm_cosine` suppresses this substantially (`0.2324` at `NFE=100`).

### Nonlinear-Pendulum Constant-Energy Ring Shell (`E0=1.4`, `m=l=g=1`)

- **Few-step accuracy (`NFE=4`):** `fm_euler` reaches `SW1 = 0.1009` (`Mean |H-E0| = 0.1874`) vs `ddpm_cosine` `0.2910` (`0.3943`, **2.9x lower SW1**) and `ddpm_linear` `0.5948` (`0.9767`, **5.9x lower SW1**). Note that at `NFE=4`, `fm_rk2` takes only two large midpoint steps (`dt = 0.5`) across the central ring bifurcation (`SW1 = 0.1968`), so `fm_euler`'s four smaller steps outperform it at that extreme budget.
- **10x NFE efficiency:** By `NFE=10`, both `fm_euler` (`SW1 = 0.0411`, `Mean |H-E0| = 0.0685`) and `fm_rk2` (`SW1 = 0.0429`, `Mean |H-E0| = 0.0972`) beat `ddpm_cosine` at `NFE=100` (`SW1 = 0.0573`, `Mean |H-E0| = 0.2427`).

### Physics-Guided Energy-Shell Steering (`E0=1.4`)

- **`ddpm_cosine` (`NFE=25`):** Steering cuts `Mean |H-E0|` by **30.3x**, from `0.2057` (`P95 = 0.5801`) at `lambda = 0.0` to `0.0068` (`P95 = 0.0223`) at `lambda = 2.0`, while simultaneously improving `SW1` (`0.0680 -> 0.0490` at `lambda = 0.5`, `0.0578` at `lambda = 2.0`).
- **`fm_rk2` (`NFE=10`):** Steering reduces `Mean |H-E0|` monotonically from `0.1011` (`P95 = 0.2501`) at `lambda = 0.0` to `0.0581` (`P95 = 0.1316`) at `lambda = 2.0`, with a mild tangential `SW1` trade-off (`0.0475 -> 0.0889`).

### Time-Embedding Frequency Note

An initial `max_freq = 100.0` sinusoidal time embedding introduced noisy high-frequency score variations near $t \to 0$ on CPU MLPs (e.g., `ddpm_cosine` double-well `SW1 = 0.0937`, `Energy W1 = 0.6457` at `NFE=100`). Lowering to `max_freq = 10.0` substantially reduced tail outliers for both DDPM (`SW1 = 0.0520`, `Energy W1 = 0.2324`) and Flow Matching (`SW1 = 0.0278`, `Energy W1 = 0.0358`).

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_diffusion_phys.py -q
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -m physics_sciml_lab.diffusion_phys
```

## References

- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*. NeurIPS 2020.
- Nichol, A., & Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models*. ICML 2021.
- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). *Flow Matching for Generative Modeling*. ICLR 2023.
- Liu, X., Gong, C., & Liu, Q. (2023). *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*. ICLR 2023.
