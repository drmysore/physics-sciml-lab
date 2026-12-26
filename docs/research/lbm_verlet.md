# D2Q9 BGK Lattice Boltzmann & 2D Lennard-Jones Velocity Verlet

Pure NumPy, single-threaded CPU (`OMP_NUM_THREADS=1`) reference implementations in
[`lbm_verlet.py`](../../src/physics_sciml_lab/lbm_verlet.py), verified by
[`test_lbm_verlet.py`](../../tests/test_lbm_verlet.py).

## 1. D2Q9 BGK Lattice Boltzmann Method

### Discrete Velocity Set and Equilibrium

The D2Q9 lattice uses velocities $\mathbf{c}_i = (c_{ix}, c_{iy})$ ordered
`(rest, E, N, W, S, NE, NW, SW, SE)` with weights $w_0 = 4/9$,
$w_{1..4} = 1/9$, $w_{5..8} = 1/36$, and sound speed squared $c_s^2 = 1/3$.
Kinematic viscosity is $\nu = c_s^2 (\tau - 1/2)$ in lattice units
($\Delta x = \Delta t = 1$).

The second-order Maxwell-Boltzmann equilibrium is:

$$f_i^{\mathrm{eq}}(\rho, \mathbf{u}) = w_i \rho \left( 1 + 3(\mathbf{c}_i \cdot \mathbf{u}) + \frac{9}{2}(\mathbf{c}_i \cdot \mathbf{u})^2 - \frac{3}{2}\mathbf{u}\cdot\mathbf{u} \right).$$

It satisfies exact zeroth, first, and second velocity moments:
$\sum_i f_i^{\mathrm{eq}} = \rho$, $\sum_i \mathbf{c}_i f_i^{\mathrm{eq}} = \rho \mathbf{u}$,
and $\sum_i c_{i\alpha} c_{i\beta} f_i^{\mathrm{eq}} = \rho c_s^2 \delta_{\alpha\beta} + \rho u_\alpha u_\beta$.

### Forcing and Boundary Conditions

- **Guo et al. (2002) body forcing** adds the discrete source $S_i$ and shifts the
  macroscopic velocity by $+\frac{1}{2\rho}\mathbf{F}$, eliminating discrete
  forcing artifacts while preserving $\sum_i S_i = 0$.
- **Half-way bounce-back** handles stationary walls and obstacles by reflecting
  outgoing populations back into the fluid along opposite directions, placing
  the effective wall halfway between fluid and solid nodes ($H = n_y - 2$ for
  solid top/bottom rows).
- **Ladd moving-wall bounce-back** adds $+6 w_i \rho_0 (\mathbf{c}_i \cdot \mathbf{u}_w)$
  on moving lid links (mass-conserving while injecting tangential momentum).
- **Zou-He velocity inlet and constant-density outlet** drive the cylinder wake
  flow with a cosine-ramped parabolic inlet profile to avoid an impulsive
  startup shock at moderate Reynolds numbers.

## 2. 2D Lennard-Jones Molecular Dynamics (Velocity Verlet)

### Potential and Minimum-Image Convention

Reduced units ($m = \sigma = \epsilon = k_B = 1$) are used in a periodic box
$[0, L_x) \times [0, L_y)$ with minimum-image displacements:

$$\Delta \mathbf{r}_{ij} = \mathbf{r}_{ij} - \mathbf{L} \odot \operatorname{round}(\mathbf{r}_{ij} / \mathbf{L}).$$

The default interaction (`shift="force"`) uses the force-shifted Lennard-Jones
potential truncated at $r_c$:

$$V_{\mathrm{sf}}(r) = V_{\mathrm{LJ}}(r) - V_{\mathrm{LJ}}(r_c) + (r - r_c) F_{\mathrm{LJ}}(r_c), \qquad F_{\mathrm{sf}}(r) = F_{\mathrm{LJ}}(r) - F_{\mathrm{LJ}}(r_c).$$

Making both $V(r_c) = 0$ and $F(r_c) = 0$ removes cutoff impulses that would
otherwise degrade NVE energy conservation. Modes `"potential"` and `"none"` are
also exposed.

### Symplectic Integrator and Observables

- **Velocity Verlet** performs half-kick, full drift (wrapped modulo $\mathbf{L}$),
  force evaluation, and half-kick, giving time-reversible $O(\Delta t^2)$ energy
  error scaling (verified in `test_velocity_verlet_second_order_energy_scaling`
  with $dt$ vs $dt/2$ from an identical initial phase-space state).
- **2D Kinetic Temperature**: $T = \frac{2K}{N_f k_B}$ with $N_f = 2(N - 1)$
  when center-of-mass momentum is zeroed.
- **2D Radial Distribution Function**: using unique pairs $i < j$ binned into
  annuli of area $A_k = \pi(r_{k+1}^2 - r_k^2)$ with $r_{\max} \le \min(L_x, L_y)/2$:

$$g(r_k) = \frac{2 \cdot \mathrm{hist}_k}{N \rho A_k}.$$

- **Initial Lattice**: triangular packing searches exact even-$n_y$
  factorizations (e.g., $64 = 8 \times 8$) so actual box density matches the
  target density without vacancies.

## 3. Verified CPU Benchmark Results

Run command:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 pytest tests/test_lbm_verlet.py -q
PYTHONPATH=src OMP_NUM_THREADS=1 python -m physics_sciml_lab.lbm_verlet
```

All 15 tests passed (`15 passed in 58.27s`). Verbatim `run_benchmark()` output:

```text
### D2Q9 BGK LBM & 2D Lennard-Jones Velocity Verlet (CPU Physics Simulation)

All measurements run in single-threaded NumPy on CPU (`OMP_NUM_THREADS=1`).

### D2Q9 Equilibrium Moments
- Max density residual: `4.441e-16`
- Max x-momentum residual: `6.939e-17`
- Max y-momentum residual: `8.327e-17`
- Max stress-tensor residual: `1.665e-16`

### Poiseuille Channel Flow (D2Q9 BGK + Guo Forcing)
- Grid: `26x4` (channel height `H=24`), `tau=0.800`, `steps=6500`
- Relative L2 error vs exact parabola: `1.249e-03` (Linf: `9.192e-04`)
- Centerline velocity: `0.007181` vs exact `0.007200`
- Mass relative drift: `4.254e-13`
- Throughput: `0.06` MLUPS (`11106.0` ms)

### Lid-Driven Cavity & Cylinder Wake Vortices (D2Q9 BGK)
- Cavity (`49x49`, `Re=100`, `steps=3500`): primary vortex center `(0.606, 0.734)`, min interior vorticity `-2.4385e-02`, mass drift `3.152e-13`, `1.38` MLUPS (`6094.5` ms)
- Cylinder wake (`128x48`, `R=6.0`, `Re=30`, `steps=1400`): upper/lower wake omega extrema `(-2.2032e-02, 2.2032e-02)`, recirculation length `2.0` lu, `1.79` MLUPS (`4811.7` ms)

### 2D Lennard-Jones NVE Molecular Dynamics (Velocity Verlet, CPU)
- System: `N=64`, `rho=0.720`, box `(10.131, 8.774)`, `rcut=2.50` (force-shifted), `dt=0.002`, `prod_steps=1200`
- Total energy relative drift (end vs start): `7.287e-05` (max: `2.760e-04`)
- Total COM momentum norm: `1.725e-14`
- Mean kinetic temperature: `1.0036` (target `1.0000`)
- Radial distribution `g(r)` first peak: `r=1.094`, `g(r)=2.897`
- Throughput: `6.41e+04` particle-steps/s (`1197.3` ms)
```

## 4. Notes & Limitations

- All-pairs force computation in `lj_forces_and_potential` is $O(N^2)$ and
  intended for small-to-moderate particle counts ($N \lesssim 256$) on CPU.
- Single-relaxation-time BGK has a small $O(1/H^2)$ slip discrepancy with
  half-way bounce-back at generic $\tau \ne 0.5 + \sqrt{3}/4$ and becomes less
  stable as $\tau \to 0.5^+$.
- The Poiseuille benchmark grid (`26x4`) is Python-loop overhead dominated on
  CPU; throughput is higher on larger grids (e.g., `1.79` MLUPS on `128x48`).
