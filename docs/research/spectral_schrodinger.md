# Split-Operator FFT Time-Dependent Schrodinger Equation (TDSE)

Pure NumPy (`complex128`), single-threaded CPU (`OMP_NUM_THREADS=1`) reference
implementation in [`spectral_schrodinger.py`](../../src/physics_sciml_lab/spectral_schrodinger.py),
verified by [`test_spectral_schrodinger.py`](../../tests/test_spectral_schrodinger.py).

## 1. Numerical Method

### Symmetric Strang Splitting

For the time-dependent Schrodinger equation
$i\hbar \partial_t \psi = (\hat{T} + \hat{V}) \psi$ with $\hat{T} = \hat{p}^2 / (2m)$,
one time step of symmetric Strang splitting is:

$$\psi(t + \Delta t) = e^{-i V \Delta t / (2\hbar)} \, \mathcal{F}^{-1}\!\left[ e^{-i T(k) \Delta t / \hbar} \, \mathcal{F}\!\left( e^{-i V \Delta t / (2\hbar)} \psi(t) \right) \right],$$

where $T(k) = \hbar^2 k^2 / (2m)$ on the FFT wavevector grid $k = 2\pi \cdot \mathrm{fftfreq}(N, d=\Delta x)$.
Adjacent interior half-potential steps are fused between recorded snapshots without
altering the operator product. Because every factor has unit modulus and NumPy's FFT
satisfies Parseval's theorem to machine precision, the scheme is unconditionally
unitary (up to IEEE-754 rounding drift, $\sim 10^{-14}$ to $10^{-13}$ over $10^3$ steps)
and second-order accurate in $\Delta t$ (verified in
`test_strang_unitarity_and_second_order_convergence`).

### Non-Aliasing Constraint for Discontinuous Potentials

Even though Strang splitting is strictly unitary for any $\Delta t$, discontinuous
barriers excite Fourier components up to the spatial Nyquist limit
$k_{\max} = \pi / \Delta x$. Whenever the kinetic phase advances by an integer
multiple of $2\pi$ per step,

$$\frac{\hbar^2 k_{\max}^2}{2m} \frac{\Delta t}{\hbar} \ge 2\pi \quad\Longleftrightarrow\quad \Delta t \ge \frac{4 m (\Delta x)^2}{\pi \hbar},$$

the splitting commutator can resonantly emit unphysical high-$k$ waves across the
periodic box. All default benchmarks stay strictly below this limit:

- Tunneling (1D, `dx=0.125`, `dt=0.01`): $T(k_{\max})\Delta t / \hbar = \pi < 2\pi$.
- Double-slit (2D, `dx=dy=0.25`, `dt=0.01`): $T(k_{\max})\Delta t / \hbar = \pi/2 < 2\pi$.

## 2. Benchmark Experiments

### Harmonic Oscillator Coherent State & Ehrenfest Theorem

A Glauber coherent state initialized with ground-state width
$\sigma_0 = \sqrt{\hbar / (2 m \omega)}$ at $(x_0, p_0) = (2.5, 0.0)$ in
$V(x) = \frac{1}{2} m \omega^2 x^2$ oscillates without dispersion:
$\langle x \rangle(t) = x_0 \cos(\omega t)$,
$\langle p \rangle(t) = -m\omega x_0 \sin(\omega t)$,
and saturates the Heisenberg bound $\sigma_x \sigma_p = \hbar/2$.
The unit tests also verify Ehrenfest's theorem
($d\langle x \rangle / dt = \langle p \rangle / m$,
$d\langle p \rangle / dt = \langle -V'(x) \rangle$) on an anharmonic quartic
potential $V(x) = \frac{1}{2}x^2 + 0.15 x^4$ where $\langle -V'(x) \rangle \neq -V'(\langle x \rangle)$.

### Rectangular Barrier Quantum Tunneling (Exact, WKB, TDSE)

For a plane wave of energy $E$ incident on a rectangular barrier of height $V_0$
and width $a$:

$$T_{\mathrm{exact}}(E) = \begin{cases}
\left[1 + \dfrac{V_0^2}{4 E (V_0 - E)} \sinh^2(\kappa a)\right]^{-1}, & 0 < E < V_0, \;\; \kappa = \sqrt{2m(V_0 - E)}/\hbar, \\[10pt]
\left[1 + \dfrac{m V_0 a^2}{2\hbar^2}\right]^{-1}, & E = V_0, \\[10pt]
\left[1 + \dfrac{V_0^2}{4 E (E - V_0)} \sin^2(k_2 a)\right]^{-1}, & E > V_0, \;\; k_2 = \sqrt{2m(E - V_0)}/\hbar.
\end{cases}$$

Transmission resonances occur at $E_n = V_0 + \frac{n^2 \pi^2 \hbar^2}{2 m a^2}$ where
$T_{\mathrm{exact}}(E_n) = 1$. The Gamow/WKB factor is
$T_{\mathrm{WKB}}(E) = \exp(-2\kappa a)$, which captures the exponential decay rate
for $\kappa a \gg 1$ (differing from the exact asymptote by the rectangular-barrier
prefactor $16 E(V_0 - E) / V_0^2$).

To avoid landing samples directly on the step edges $x = \pm a/2$, the tunneling
benchmark uses a midpoint-shifted grid so the discrete barrier width equals
$a_{\mathrm{eff}} = 1.0000$ exactly. Alongside the monochromatic $T_{\mathrm{exact}}(E_0)$,
it reports the wavepacket momentum-averaged prediction
$T_{\mathrm{exact,avg}} = \sum_k |\tilde{\psi}_k|^2 T_{\mathrm{exact}}(E(k))$.

### 2D Double-Slit Wavepacket Interference

A 2D Gaussian wavepacket ($\sigma_x = 1.8$, $\sigma_y = 4.0$, $p_0 = 6.0$,
$\lambda_{\mathrm{dB}} = 2\pi \hbar / p_0 = 1.0472$) impinges on an opaque wall
($V_0 = 80$, thickness `0.5`) containing two slits of width $w = 1.0$ separated by
$d = 4.0$. Using `dx = dy = 0.25` aligns the slit centers symmetrically with the
grid so the open-slit centroid separation is exactly $d_{\mathrm{eff}} = 4.0000$.

Time-integrated fluence $F(y) = \int |\psi(x_{\mathrm{screen}}, y, t)|^2 dt$ is
accumulated at distance $L = 18.0$ until the trailing tail clears the screen
(stopping early biases toward fast $k_x > p_0$ components with shorter
$\lambda_{\mathrm{dB}}$ and narrower fringes). Central paraxial fringes
($m = -1, 0, +1$) are refined by parabolic peak interpolation and compared with
$\Delta y = \lambda_{\mathrm{dB}} L / d$.

## 3. Verified CPU Benchmark Results

Run commands:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_spectral_schrodinger.py -q
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -m physics_sciml_lab.spectral_schrodinger
```

All 10 tests passed (`10 passed in 26.12s`). Verbatim `run_benchmark()` output:

```text
### Split-Operator FFT TDSE (CPU Numerical Quantum-Mechanics Simulation)

All measurements run in single-threaded NumPy `complex128` on CPU (`OMP_NUM_THREADS=1`).

### 1D Harmonic Oscillator Coherent State & Ehrenfest Theorem
- Grid: `N=512`, `dx=0.0469`, `dt=0.01001`, `T=12.57` (`2` periods)
- Max norm drift `| ||psi||^2 - 1 |`: `1.867e-13`
- Max energy rel drift `|<H>(t) - <H>(0)| / |<H>(0)|`: `2.157e-05` (exact `<H>=3.625000`)
- Coherent trajectory max error: `<x>` `1.151e-04`, `<p>` `1.327e-04`
- Heisenberg product `sigma_x * sigma_p`: mean `0.500000000020` (exact `0.5`, max err `3.914e-11`)
- Ehrenfest RMSE: `d<x>/dt - <p>/m` = `8.855e-05`, `d<p>/dt - <-dV/dx>` = `1.326e-04`
- Runtime: `643.3` ms

### 1D Rectangular Barrier Quantum Tunneling (Exact vs WKB vs TDSE)
- Grid: `N=2048`, `dx=0.1250`, barrier `V0=10.00`, `a_eff=1.0000`, packet `sigma_x=6.0`
- Max `|T_sim - T_exact_avg|`: `1.422e-02`; max norm drift: `3.717e-13`
- `below-deep` (`E/V0=0.550`): `T_sim=0.00979`, `T_exact(E0)=0.00977`, `T_exact_avg=0.00993`, `T_WKB=0.00248`, `R+T=1.000000`
- `below-shallow` (`E/V0=0.850`): `T_sim=0.06287`, `T_exact(E0)=0.06371`, `T_exact_avg=0.06545`, `T_WKB=0.03130`, `R+T=1.000000`
- `barrier-top` (`E/V0=1.000`): `T_sim=0.16382`, `T_exact(E0)=0.16667`, `T_exact_avg=0.17160`, `T_WKB=n/a`, `R+T=1.000000`
- `resonance-n1` (`E/V0=1.493`): `T_sim=0.99211`, `T_exact(E0)=1.00000`, `T_exact_avg=0.99284`, `T_WKB=n/a`, `R+T=1.000000`
- `above` (`E/V0=1.850`): `T_sim=0.88848`, `T_exact(E0)=0.90100`, `T_exact_avg=0.90269`, `T_WKB=n/a`, `R+T=1.000000`
- Runtime: `2375.4` ms

### 2D Double-Slit Wavepacket Interference (Split-Operator FFT)
- Grid: `256x256`, domain `64.0x64.0`, `dx=0.2500`, `p0=6.00`, `lambda_dB=1.0472`
- Geometry: slit separation `d_eff=4.0000`, slit width `w=1.00`, screen distance `L=18.000`
- Central fringe spacing: measured `4.5444` vs exact `lambda_dB * L / d = 4.7124` (rel err `3.566%`)
- Central Michelson visibility: `0.9641`
- Max norm drift `| ||psi||^2 - 1 |`: `1.643e-14`
- Runtime: `5312.5` ms
```

## 4. Notes & Limitations

- The rectangular barrier residual in the `above` continuum case (`1.422e-02`) is
  dominated by the $O(\Delta x)$ spectral representation error of the discontinuous
  step edges at `dx=0.125`; refining to `N=4096` requires reducing $\Delta t$ below
  the Strang $2\pi$ aliasing limit (`dt <= 0.004`).
- In the 2D double-slit run, the remaining `3.566%` offset from $\lambda_{\mathrm{dB}} L / d$
  reflects finite slit width, non-zero barrier thickness, single-slit $\mathrm{sinc}^2$
  envelope pull on the $m = \pm 1$ maxima, and finite longitudinal momentum spread.
- All runs execute on a single CPU thread (`OMP_NUM_THREADS=1`); timings are CPU
  numerical simulation runtimes, not GPU kernel timings.
