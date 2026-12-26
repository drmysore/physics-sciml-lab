"""CPU Split-Operator FFT Time-Dependent Schrodinger Equation (TDSE) solver.

Pure NumPy (`complex128`) implementation designed for single-threaded CPU
execution (`OMP_NUM_THREADS=1`). Provides symmetric Strang splitting in 1D and
2D, unitarity/energy/Ehrenfest diagnostics, and three textbook quantum-mechanics
benchmarks:

1. Harmonic oscillator coherent state oscillation and Heisenberg uncertainty.
2. Rectangular barrier quantum tunneling (TDSE vs exact analytical & WKB).
3. 2D double-slit wavepacket interference (fringe spacing & visibility).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

# ---------------------------------------------------------------------------
# 1D grid, state preparation, observables, and Split-Operator FFT solver
# ---------------------------------------------------------------------------


def make_grid_1d(
    n: int,
    length: float,
    x_center: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return uniform periodic 1D position grid, wavevectors, and spacing."""
    if n < 2:
        raise ValueError("n must be >= 2")
    if length <= 0.0:
        raise ValueError("length must be positive")
    dx = float(length) / float(n)
    x = x_center + (np.arange(n, dtype=np.float64) - 0.5 * n) * dx
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    return x, k, dx


def gaussian_wavepacket_1d(
    x: np.ndarray,
    x0: float,
    p0: float,
    sigma: float,
    hbar: float = 1.0,
) -> np.ndarray:
    """Create a normalized 1D minimum-uncertainty Gaussian wavepacket.

    The probability density has standard deviation ``sigma``, giving
    ``sigma_x = sigma`` and ``sigma_p = hbar / (2 * sigma)``.
    """
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    dx_x = x - x0
    amp = (2.0 * np.pi * sigma * sigma) ** (-0.25)
    psi = amp * np.exp(-0.25 * (dx_x / sigma) ** 2 + 1j * (p0 / hbar) * x)
    psi = psi.astype(np.complex128, copy=False)
    dx = float(x[1] - x[0])
    nrm = norm_1d(psi, dx)
    return psi / math.sqrt(nrm)


def norm_1d(psi: np.ndarray, dx: float) -> float:
    """Compute the L2 probability norm integral |psi(x)|^2 dx."""
    return float(np.sum(psi.real * psi.real + psi.imag * psi.imag) * dx)


def expectation_x(psi: np.ndarray, x: np.ndarray, dx: float) -> float:
    """Compute position expectation value <x>."""
    prob = (psi.real * psi.real + psi.imag * psi.imag) * dx
    return float(np.sum(x * prob) / np.sum(prob))


def expectation_p(
    psi: np.ndarray,
    k: np.ndarray,
    hbar: float = 1.0,
) -> float:
    """Compute momentum expectation value <p> spectrally via FFT."""
    psi_k = np.fft.fft(psi)
    prob_k = psi_k.real * psi_k.real + psi_k.imag * psi_k.imag
    return float(hbar * np.sum(k * prob_k) / np.sum(prob_k))


def uncertainty_xp(
    psi: np.ndarray,
    x: np.ndarray,
    k: np.ndarray,
    dx: float,
    hbar: float = 1.0,
) -> tuple[float, float, float]:
    """Return (sigma_x, sigma_p, sigma_x * sigma_p) for a 1D wavefunction."""
    prob_x = (psi.real * psi.real + psi.imag * psi.imag) * dx
    prob_x_sum = float(np.sum(prob_x))
    mean_x = float(np.sum(x * prob_x) / prob_x_sum)
    var_x = float(np.sum(((x - mean_x) ** 2) * prob_x) / prob_x_sum)

    psi_k = np.fft.fft(psi)
    prob_k = psi_k.real * psi_k.real + psi_k.imag * psi_k.imag
    prob_k_sum = float(np.sum(prob_k))
    p = hbar * k
    mean_p = float(np.sum(p * prob_k) / prob_k_sum)
    var_p = float(np.sum(((p - mean_p) ** 2) * prob_k) / prob_k_sum)

    sx = math.sqrt(max(var_x, 0.0))
    sp = math.sqrt(max(var_p, 0.0))
    return sx, sp, sx * sp


def energy_expectation_1d(
    psi: np.ndarray,
    v_x: np.ndarray,
    k: np.ndarray,
    dx: float,
    hbar: float = 1.0,
    mass: float = 1.0,
) -> tuple[float, float, float]:
    """Return (E_total, E_kinetic, E_potential) using spectral kinetic energy."""
    prob_x = (psi.real * psi.real + psi.imag * psi.imag) * dx
    e_pot = float(np.sum(v_x * prob_x) / np.sum(prob_x))

    psi_k = np.fft.fft(psi)
    prob_k = psi_k.real * psi_k.real + psi_k.imag * psi_k.imag
    t_k = (hbar * hbar * k * k) / (2.0 * mass)
    e_kin = float(np.sum(t_k * prob_k) / np.sum(prob_k))
    return e_kin + e_pot, e_kin, e_pot


def force_expectation_1d(
    psi: np.ndarray,
    dv_dx: np.ndarray,
    dx: float,
) -> float:
    """Compute Ehrenfest force expectation <-dV/dx>."""
    prob_x = (psi.real * psi.real + psi.imag * psi.imag) * dx
    return float(-np.sum(dv_dx * prob_x) / np.sum(prob_x))


@dataclass(frozen=True)
class TDSE1DResult:
    """Trajectory diagnostics from a 1D Split-Operator FFT TDSE run."""

    times: np.ndarray
    x: np.ndarray
    k: np.ndarray
    dx: float
    dt: float
    hbar: float
    mass: float
    psi_final: np.ndarray
    norms: np.ndarray
    x_mean: np.ndarray
    p_mean: np.ndarray
    sigma_x: np.ndarray
    sigma_p: np.ndarray
    energy_total: np.ndarray
    energy_kinetic: np.ndarray
    energy_potential: np.ndarray
    force_mean: np.ndarray | None
    max_norm_err: float
    max_energy_rel_err: float
    elapsed_s: float


def _strang_step_1d(
    psi: np.ndarray,
    exp_v_half: np.ndarray,
    exp_t_full: np.ndarray,
) -> np.ndarray:
    """Apply one symmetric Strang splitting step in-place-equivalent."""
    tmp = exp_v_half * psi
    tmp_k = np.fft.fft(tmp)
    tmp_k *= exp_t_full
    tmp = np.fft.ifft(tmp_k)
    return exp_v_half * tmp


def solve_tdse_1d(
    psi0: np.ndarray,
    x: np.ndarray,
    v_x: np.ndarray,
    dt: float,
    n_steps: int,
    *,
    hbar: float = 1.0,
    mass: float = 1.0,
    dv_dx: np.ndarray | None = None,
    record_every: int = 1,
) -> TDSE1DResult:
    """Propagate a 1D wavefunction using symmetric Strang Split-Operator FFT.

    The propagator is
    ``exp(-i V dt / (2 hbar)) IFFT(exp(-i T(k) dt / hbar) FFT(exp(-i V dt / (2 hbar)) psi))``,
    which is strictly unitary (up to FFT rounding) and second-order accurate in ``dt``.
    """
    if n_steps < 0:
        raise ValueError("n_steps must be >= 0")
    if record_every < 1:
        raise ValueError("record_every must be >= 1")
    if psi0.shape != x.shape or v_x.shape != x.shape:
        raise ValueError("psi0, x, and v_x must have identical shapes")

    t0 = time.perf_counter()
    n = x.size
    dx = float(x[1] - x[0])
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    t_k = (hbar * hbar * k * k) / (2.0 * mass)

    exp_v_half = np.exp(-0.5j * dt * v_x / hbar).astype(np.complex128, copy=False)
    exp_v_full = np.exp(-1.0j * dt * v_x / hbar).astype(np.complex128, copy=False)
    exp_t_full = np.exp(-1.0j * dt * t_k / hbar).astype(np.complex128, copy=False)

    psi = np.asarray(psi0, dtype=np.complex128).copy()

    record_steps = list(range(0, n_steps + 1, record_every))
    if record_steps[-1] != n_steps:
        record_steps.append(n_steps)
    n_rec = len(record_steps)

    times = np.empty(n_rec, dtype=np.float64)
    norms = np.empty(n_rec, dtype=np.float64)
    x_mean = np.empty(n_rec, dtype=np.float64)
    p_mean = np.empty(n_rec, dtype=np.float64)
    sx_arr = np.empty(n_rec, dtype=np.float64)
    sp_arr = np.empty(n_rec, dtype=np.float64)
    e_tot = np.empty(n_rec, dtype=np.float64)
    e_kin = np.empty(n_rec, dtype=np.float64)
    e_pot = np.empty(n_rec, dtype=np.float64)
    f_mean = np.empty(n_rec, dtype=np.float64) if dv_dx is not None else None

    def _record(idx: int, step_idx: int, state: np.ndarray) -> None:
        times[idx] = step_idx * dt
        norms[idx] = norm_1d(state, dx)
        x_mean[idx] = expectation_x(state, x, dx)
        p_mean[idx] = expectation_p(state, k, hbar=hbar)
        sx, sp, _ = uncertainty_xp(state, x, k, dx, hbar=hbar)
        sx_arr[idx] = sx
        sp_arr[idx] = sp
        et, ek, ep = energy_expectation_1d(state, v_x, k, dx, hbar=hbar, mass=mass)
        e_tot[idx] = et
        e_kin[idx] = ek
        e_pot[idx] = ep
        if f_mean is not None and dv_dx is not None:
            f_mean[idx] = force_expectation_1d(state, dv_dx, dx)

    _record(0, 0, psi)
    prev_step = 0
    for rec_i, step_i in enumerate(record_steps[1:], start=1):
        chunk = step_i - prev_step
        if chunk == 1:
            psi = _strang_step_1d(psi, exp_v_half, exp_t_full)
        else:
            # Fuse adjacent interior half-potential kicks while keeping exact Strang endpoints.
            psi = exp_v_half * psi
            for j in range(chunk):
                psi = np.fft.ifft(np.fft.fft(psi) * exp_t_full)
                if j < chunk - 1:
                    psi = exp_v_full * psi
                else:
                    psi = exp_v_half * psi
        _record(rec_i, step_i, psi)
        prev_step = step_i

    elapsed = time.perf_counter() - t0
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    e0 = e_tot[0]
    denom = max(abs(e0), 1e-15)
    max_energy_rel_err = float(np.max(np.abs(e_tot - e0)) / denom)

    return TDSE1DResult(
        times=times,
        x=x,
        k=k,
        dx=dx,
        dt=dt,
        hbar=hbar,
        mass=mass,
        psi_final=psi,
        norms=norms,
        x_mean=x_mean,
        p_mean=p_mean,
        sigma_x=sx_arr,
        sigma_p=sp_arr,
        energy_total=e_tot,
        energy_kinetic=e_kin,
        energy_potential=e_pot,
        force_mean=f_mean,
        max_norm_err=max_norm_err,
        max_energy_rel_err=max_energy_rel_err,
        elapsed_s=elapsed,
    )


def ehrenfest_residuals(result: TDSE1DResult) -> dict[str, float]:
    """Check d<x>/dt = <p>/m and d<p>/dt = <-dV/dx> on interior recorded samples."""
    if result.force_mean is None:
        raise ValueError("TDSE1DResult must include force_mean (pass dv_dx to solve_tdse_1d)")
    if result.times.size < 3:
        raise ValueError("Need at least 3 recorded samples for centered finite differences")

    dt_s = np.diff(result.times)
    if not np.allclose(dt_s, dt_s[0], rtol=1e-12, atol=1e-15):
        raise ValueError("Ehrenfest check requires uniformly spaced recorded times")
    h = float(dt_s[0])

    dx_dt = (result.x_mean[2:] - result.x_mean[:-2]) / (2.0 * h)
    p_over_m = result.p_mean[1:-1] / result.mass
    dp_dt = (result.p_mean[2:] - result.p_mean[:-2]) / (2.0 * h)
    f_int = result.force_mean[1:-1]

    vel_err = dx_dt - p_over_m
    force_err = dp_dt - f_int
    return {
        "dx_dt_rmse": float(np.sqrt(np.mean(vel_err * vel_err))),
        "dx_dt_max_err": float(np.max(np.abs(vel_err))),
        "dp_dt_rmse": float(np.sqrt(np.mean(force_err * force_err))),
        "dp_dt_max_err": float(np.max(np.abs(force_err))),
    }


# ---------------------------------------------------------------------------
# Experiment 1: Harmonic oscillator coherent state
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HarmonicCoherentResult:
    """Diagnostics for a harmonic oscillator coherent state benchmark."""

    tdse: TDSE1DResult
    omega: float
    x0: float
    p0: float
    x_exact: np.ndarray
    p_exact: np.ndarray
    x_max_err: float
    p_max_err: float
    heisenberg_product_mean: float
    heisenberg_max_err: float
    energy_exact: float
    ehrenfest: dict[str, float]


def run_harmonic_coherent_state(
    *,
    n: int = 512,
    length: float = 24.0,
    omega: float = 1.0,
    mass: float = 1.0,
    hbar: float = 1.0,
    x0: float = 2.5,
    p0: float = 0.0,
    dt: float = 0.01,
    n_periods: float = 2.0,
    record_every: int = 2,
) -> HarmonicCoherentResult:
    """Simulate a Glauber coherent state in a 1D harmonic trap."""
    x, _, _ = make_grid_1d(n, length)
    sigma0 = math.sqrt(hbar / (2.0 * mass * omega))
    psi0 = gaussian_wavepacket_1d(x, x0=x0, p0=p0, sigma=sigma0, hbar=hbar)
    v_x = 0.5 * mass * omega * omega * x * x
    dv_dx = mass * omega * omega * x

    period = 2.0 * np.pi / omega
    t_target = n_periods * period
    n_blocks = max(2, int(round(t_target / (dt * record_every))))
    n_steps = n_blocks * record_every
    dt_eff = t_target / n_steps
    tdse = solve_tdse_1d(
        psi0,
        x,
        v_x,
        dt_eff,
        n_steps,
        hbar=hbar,
        mass=mass,
        dv_dx=dv_dx,
        record_every=record_every,
    )

    t = tdse.times
    x_exact = x0 * np.cos(omega * t) + (p0 / (mass * omega)) * np.sin(omega * t)
    p_exact = -mass * omega * x0 * np.sin(omega * t) + p0 * np.cos(omega * t)
    energy_exact = 0.5 * p0 * p0 / mass + 0.5 * mass * omega * omega * x0 * x0 + 0.5 * hbar * omega
    prod = tdse.sigma_x * tdse.sigma_p
    target_heisenberg = 0.5 * hbar

    return HarmonicCoherentResult(
        tdse=tdse,
        omega=omega,
        x0=x0,
        p0=p0,
        x_exact=x_exact,
        p_exact=p_exact,
        x_max_err=float(np.max(np.abs(tdse.x_mean - x_exact))),
        p_max_err=float(np.max(np.abs(tdse.p_mean - p_exact))),
        heisenberg_product_mean=float(np.mean(prod)),
        heisenberg_max_err=float(np.max(np.abs(prod - target_heisenberg))),
        energy_exact=energy_exact,
        ehrenfest=ehrenfest_residuals(tdse),
    )


# ---------------------------------------------------------------------------
# Experiment 2: Rectangular barrier quantum tunneling
# ---------------------------------------------------------------------------


def rectangular_barrier_transmission_exact(
    energy: float,
    barrier_height: float,
    barrier_width: float,
    *,
    hbar: float = 1.0,
    mass: float = 1.0,
) -> float:
    """Exact plane-wave transmission coefficient T(E) for a rectangular barrier."""
    if energy <= 0.0:
        return 0.0
    if barrier_height <= 0.0 or barrier_width <= 0.0:
        return 1.0

    ratio = energy / barrier_height
    if abs(ratio - 1.0) < 1e-12:
        denom = 1.0 + (mass * barrier_height * barrier_width * barrier_width) / (2.0 * hbar * hbar)
        return float(1.0 / denom)

    if energy < barrier_height:
        kappa = math.sqrt(2.0 * mass * (barrier_height - energy)) / hbar
        ka = kappa * barrier_width
        if ka > 350.0:
            return 0.0
        sh = math.sinh(ka)
        denom = 1.0 + (barrier_height * barrier_height / (4.0 * energy * (barrier_height - energy))) * sh * sh
        return float(1.0 / denom)

    k2 = math.sqrt(2.0 * mass * (energy - barrier_height)) / hbar
    sn = math.sin(k2 * barrier_width)
    denom = 1.0 + (barrier_height * barrier_height / (4.0 * energy * (energy - barrier_height))) * sn * sn
    return float(1.0 / denom)


def rectangular_barrier_transmission_wkb(
    energy: float,
    barrier_height: float,
    barrier_width: float,
    *,
    hbar: float = 1.0,
    mass: float = 1.0,
) -> float | None:
    """Gamow/WKB tunneling transmission exp(-2 * integral kappa(x) dx) for E < V0."""
    if energy <= 0.0:
        return 0.0
    if energy >= barrier_height:
        return None
    kappa = math.sqrt(2.0 * mass * (barrier_height - energy)) / hbar
    exponent = -2.0 * kappa * barrier_width
    return float(math.exp(max(exponent, -745.0)))


def barrier_resonance_energies(
    barrier_height: float,
    barrier_width: float,
    n_modes: int = 3,
    *,
    hbar: float = 1.0,
    mass: float = 1.0,
) -> np.ndarray:
    """Return above-barrier transmission resonance energies where T_exact(E_n) = 1."""
    ns = np.arange(1, n_modes + 1, dtype=np.float64)
    return barrier_height + (ns * np.pi * hbar / barrier_width) ** 2 / (2.0 * mass)


def _packet_averaged_exact_transmission(
    k: np.ndarray,
    psi0: np.ndarray,
    barrier_height: float,
    barrier_width: float,
    hbar: float,
    mass: float,
) -> float:
    """Average exact plane-wave T(E(k)) over the initial wavepacket momentum density."""
    psi_k = np.fft.fft(psi0)
    weights = psi_k.real * psi_k.real + psi_k.imag * psi_k.imag
    weights /= np.sum(weights)
    energies = (hbar * hbar * k * k) / (2.0 * mass)
    t_vals = np.array(
        [
            rectangular_barrier_transmission_exact(
                float(e), barrier_height, barrier_width, hbar=hbar, mass=mass
            )
            for e in energies
        ],
        dtype=np.float64,
    )
    return float(np.sum(weights * t_vals))


@dataclass(frozen=True)
class TunnelingScanPoint:
    """Single-energy rectangular barrier tunneling measurement."""

    regime: str
    energy: float
    p0: float
    t_sim: float
    r_sim: float
    t_inside: float
    t_exact: float
    t_exact_packet_avg: float
    t_wkb: float | None
    abs_err_vs_avg: float
    max_norm_err: float


@dataclass(frozen=True)
class TunnelingResult:
    """Summary across below-barrier, resonant, and above-barrier tunneling cases."""

    n: int
    barrier_height: float
    barrier_width: float
    effective_width: float
    dx: float
    sigma_x: float
    points: list[TunnelingScanPoint]
    max_err_vs_packet_avg: float
    max_norm_err: float
    elapsed_s: float


def _build_discrete_barrier(
    x: np.ndarray,
    barrier_height: float,
    barrier_width: float,
    dx: float,
) -> tuple[np.ndarray, float]:
    """Construct a symmetric discrete rectangular barrier and return its exact measure."""
    mask = np.abs(x) < 0.5 * barrier_width
    v_x = np.where(mask, barrier_height, 0.0).astype(np.float64)
    return v_x, float(np.sum(mask) * dx)


def run_barrier_tunneling_benchmark(
    *,
    barrier_height: float = 10.0,
    barrier_width: float = 1.0,
    n: int = 2048,
    length: float = 256.0,
    sigma_x: float = 6.0,
    dt: float = 0.01,
    hbar: float = 1.0,
    mass: float = 1.0,
) -> TunnelingResult:
    """Measure TDSE tunneling T_sim(E) across sub-barrier, resonant, and continuum energies."""
    t0 = time.perf_counter()
    # Midpoint-shifted grid avoids landing samples directly on the step edges x = +/- a/2.
    dx = float(length) / float(n)
    x = (np.arange(n, dtype=np.float64) - 0.5 * n + 0.5) * dx
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    v_x, eff_width = _build_discrete_barrier(x, barrier_height, barrier_width, dx)
    left_mask = x < -0.5 * eff_width
    right_mask = x > 0.5 * eff_width
    inside_mask = ~(left_mask | right_mask)

    res1 = float(barrier_resonance_energies(barrier_height, eff_width, n_modes=1, hbar=hbar, mass=mass)[0])
    cases: list[tuple[str, float]] = [
        ("below-deep", 0.55 * barrier_height),
        ("below-shallow", 0.85 * barrier_height),
        ("barrier-top", barrier_height),
        ("resonance-n1", res1),
        ("above", 1.85 * barrier_height),
    ]

    points: list[TunnelingScanPoint] = []
    # Keep the initial packet well left of the barrier and stop before wrapping.
    x_start = -42.0
    travel_dist = 84.0
    max_norm_err = 0.0
    max_err_avg = 0.0

    for regime, energy in cases:
        p0 = math.sqrt(2.0 * mass * energy)
        v_g = p0 / mass
        t_final = travel_dist / v_g
        n_steps = int(round(t_final / dt))

        psi0 = gaussian_wavepacket_1d(x, x0=x_start, p0=p0, sigma=sigma_x, hbar=hbar)
        t_exact = rectangular_barrier_transmission_exact(
            energy, barrier_height, eff_width, hbar=hbar, mass=mass
        )
        t_avg = _packet_averaged_exact_transmission(
            k, psi0, barrier_height, eff_width, hbar=hbar, mass=mass
        )
        t_wkb = rectangular_barrier_transmission_wkb(
            energy, barrier_height, eff_width, hbar=hbar, mass=mass
        )

        res = solve_tdse_1d(
            psi0,
            x,
            v_x,
            dt,
            n_steps,
            hbar=hbar,
            mass=mass,
            record_every=max(n_steps, 1),
        )
        prob = (res.psi_final.real * res.psi_final.real + res.psi_final.imag * res.psi_final.imag) * dx
        t_sim = float(np.sum(prob[right_mask]))
        r_sim = float(np.sum(prob[left_mask]))
        t_in = float(np.sum(prob[inside_mask]))
        err_avg = abs(t_sim - t_avg)

        max_norm_err = max(max_norm_err, res.max_norm_err)
        max_err_avg = max(max_err_avg, err_avg)
        points.append(
            TunnelingScanPoint(
                regime=regime,
                energy=energy,
                p0=p0,
                t_sim=t_sim,
                r_sim=r_sim,
                t_inside=t_in,
                t_exact=t_exact,
                t_exact_packet_avg=t_avg,
                t_wkb=t_wkb,
                abs_err_vs_avg=err_avg,
                max_norm_err=res.max_norm_err,
            )
        )

    return TunnelingResult(
        n=n,
        barrier_height=barrier_height,
        barrier_width=barrier_width,
        effective_width=eff_width,
        dx=dx,
        sigma_x=sigma_x,
        points=points,
        max_err_vs_packet_avg=max_err_avg,
        max_norm_err=max_norm_err,
        elapsed_s=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Experiment 3: 2D double-slit wavepacket interference
# ---------------------------------------------------------------------------


def make_grid_2d(
    nx: int,
    ny: int,
    lx: float,
    ly: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return 1D axes (x, y), wavevectors (kx, ky), and spacings (dx, dy)."""
    x, kx, dx = make_grid_1d(nx, lx)
    y, ky, dy = make_grid_1d(ny, ly)
    return x, y, kx, ky, dx, dy


def gaussian_wavepacket_2d(
    xx: np.ndarray,
    yy: np.ndarray,
    x0: float,
    y0: float,
    px0: float,
    py0: float,
    sigma_x: float,
    sigma_y: float,
    dx: float,
    dy: float,
    hbar: float = 1.0,
) -> np.ndarray:
    """Create a normalized 2D Gaussian wavepacket on a uniform grid."""
    env = -0.25 * (((xx - x0) / sigma_x) ** 2 + ((yy - y0) / sigma_y) ** 2)
    phase = 1j * (px0 * xx + py0 * yy) / hbar
    psi = np.exp(env + phase).astype(np.complex128)
    nrm = norm_2d(psi, dx, dy)
    return psi / math.sqrt(nrm)


def norm_2d(psi: np.ndarray, dx: float, dy: float) -> float:
    """Compute the 2D probability norm integral |psi(x, y)|^2 dx dy."""
    return float(np.sum(psi.real * psi.real + psi.imag * psi.imag) * dx * dy)


@dataclass(frozen=True)
class DoubleSlit2DResult:
    """Diagnostics for a 2D Split-Operator FFT double-slit interference run."""

    nx: int
    ny: int
    lx: float
    ly: float
    dx: float
    dy: float
    p0: float
    lambda_db: float
    slit_x: float
    slit_separation: float
    slit_separation_effective: float
    slit_width: float
    screen_x: float
    screen_distance: float
    fringe_spacing_exact: float
    fringe_spacing_measured: float
    fringe_spacing_rel_err: float
    visibility: float
    y_axis: np.ndarray
    screen_intensity: np.ndarray
    max_norm_err: float
    elapsed_s: float


def _measure_fringe_spacing_and_visibility(
    y: np.ndarray,
    intensity: np.ndarray,
    expected_spacing: float,
    window_half_width: float,
) -> tuple[float, float]:
    """Extract central fringe spacing (parabolic peak interpolation) and visibility."""
    mask = np.abs(y) <= window_half_width
    yw = y[mask]
    iw = intensity[mask]
    dy = float(y[1] - y[0])

    # Require local maxima above 10% of central peak, separated by at least 0.55 * expected_spacing.
    peak_val = float(np.max(iw))
    raw_peaks = [
        i
        for i in range(1, iw.size - 1)
        if iw[i] >= iw[i - 1] and iw[i] > iw[i + 1] and iw[i] >= 0.10 * peak_val
    ]
    min_sep_pts = max(1, int(round(0.55 * expected_spacing / dy)))
    peaks: list[int] = []
    for idx in sorted(raw_peaks, key=lambda i: iw[i], reverse=True):
        if all(abs(idx - p) >= min_sep_pts for p in peaks):
            peaks.append(idx)
    peaks.sort()

    # Sub-grid parabolic refinement on peak positions.
    peak_ys: list[float] = []
    for i in peaks:
        y_l, y_c, y_r = iw[i - 1], iw[i], iw[i + 1]
        denom = y_l - 2.0 * y_c + y_r
        shift = 0.5 * (y_l - y_r) / denom if abs(denom) > 1e-30 else 0.0
        peak_ys.append(float(yw[i] + shift * dy))

    if len(peak_ys) < 2:
        return float("nan"), 0.0

    # Average adjacent peak spacings around the central symmetry axis.
    spacings = np.diff(np.asarray(peak_ys, dtype=np.float64))
    spacing_meas = float(np.mean(spacings))

    # Michelson visibility between central maximum and nearest adjacent trough.
    center_idx = int(min(peaks, key=lambda i: abs(yw[i])))
    i_max = float(iw[center_idx])
    right_peaks = [p for p in peaks if p > center_idx]
    left_peaks = [p for p in peaks if p < center_idx]
    trough_candidates: list[float] = []
    if right_peaks:
        trough_candidates.append(float(np.min(iw[center_idx : right_peaks[0] + 1])))
    if left_peaks:
        trough_candidates.append(float(np.min(iw[left_peaks[-1] : center_idx + 1])))
    i_min = float(np.mean(trough_candidates)) if trough_candidates else float(np.min(iw))
    visibility = float((i_max - i_min) / max(i_max + i_min, 1e-30))
    return spacing_meas, visibility


def run_double_slit_2d(
    *,
    nx: int = 256,
    ny: int = 256,
    lx: float = 64.0,
    ly: float = 64.0,
    p0: float = 6.0,
    x0: float = -14.0,
    sigma_x: float = 1.8,
    sigma_y: float = 4.0,
    slit_x: float = -8.0,
    barrier_thickness: float = 0.5,
    barrier_height: float = 80.0,
    slit_separation: float = 4.0,
    slit_width: float = 1.0,
    screen_distance: float = 18.0,
    dt: float = 0.01,
    hbar: float = 1.0,
    mass: float = 1.0,
) -> DoubleSlit2DResult:
    """Simulate a 2D wavepacket diffracting through a double-slit potential barrier."""
    t0 = time.perf_counter()
    x, y, kx, ky, dx, dy = make_grid_2d(nx, ny, lx, ly)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    kkx, kky = np.meshgrid(kx, ky, indexing="ij")

    # Build opaque barrier wall at x = slit_x with two symmetric open slits along y.
    in_wall = np.abs(xx - slit_x) <= 0.5 * barrier_thickness
    slit1_1d = np.abs(y - 0.5 * slit_separation) < 0.5 * slit_width
    slit2_1d = np.abs(y + 0.5 * slit_separation) < 0.5 * slit_width
    d_eff = float(np.mean(y[slit1_1d]) - np.mean(y[slit2_1d]))
    slit1 = np.abs(yy - 0.5 * slit_separation) < 0.5 * slit_width
    slit2 = np.abs(yy + 0.5 * slit_separation) < 0.5 * slit_width
    v_xy = np.where(in_wall & ~(slit1 | slit2), barrier_height, 0.0).astype(np.float64)

    psi = gaussian_wavepacket_2d(
        xx,
        yy,
        x0=x0,
        y0=0.0,
        px0=p0,
        py0=0.0,
        sigma_x=sigma_x,
        sigma_y=sigma_y,
        dx=dx,
        dy=dy,
        hbar=hbar,
    )

    t_k = (hbar * hbar * (kkx * kkx + kky * kky)) / (2.0 * mass)
    exp_v_half = np.exp(-0.5j * dt * v_xy / hbar).astype(np.complex128, copy=False)
    exp_v_full = np.exp(-1.0j * dt * v_xy / hbar).astype(np.complex128, copy=False)
    exp_t_full = np.exp(-1.0j * dt * t_k / hbar).astype(np.complex128, copy=False)

    screen_x_target = slit_x + screen_distance
    screen_ix = int(np.argmin(np.abs(x - screen_x_target)))
    screen_x = float(x[screen_ix])
    actual_dist = screen_x - slit_x

    v_g = p0 / mass
    # Integrate until the trailing tail passes the screen so fast and slow k_x balance symmetrically.
    t_total = (screen_x - x0 + 2.5 * sigma_x) / v_g
    n_steps = int(round(t_total / dt))
    fluence_start = int(round(0.3 * ((slit_x - x0) / v_g) / dt))
    screen_fluence = np.zeros(ny, dtype=np.float64)

    norm_init = norm_2d(psi, dx, dy)
    max_norm_err = abs(norm_init - 1.0)

    # Since the screen sits in the free region V(screen_x, y) == 0, |psi|^2 is invariant under exp_v_half.
    psi = exp_v_half * psi
    for step in range(n_steps):
        psi = np.fft.ifft2(np.fft.fft2(psi) * exp_t_full)
        if step < n_steps - 1:
            psi = exp_v_full * psi
        else:
            psi = exp_v_half * psi
        if step + 1 >= fluence_start:
            slice_psi = psi[screen_ix, :]
            screen_fluence += (slice_psi.real * slice_psi.real + slice_psi.imag * slice_psi.imag) * dt

    max_norm_err = max(max_norm_err, abs(norm_2d(psi, dx, dy) - 1.0))

    lambda_db = 2.0 * np.pi * hbar / p0
    fringe_exact = lambda_db * actual_dist / d_eff
    # Measure central paraxial fringes (m = -1, 0, +1) where sin(theta) ~= y / L.
    fringe_meas, visibility = _measure_fringe_spacing_and_visibility(
        y,
        screen_fluence,
        expected_spacing=fringe_exact,
        window_half_width=1.45 * fringe_exact,
    )
    rel_err = abs(fringe_meas - fringe_exact) / fringe_exact if math.isfinite(fringe_meas) else float("nan")

    return DoubleSlit2DResult(
        nx=nx,
        ny=ny,
        lx=lx,
        ly=ly,
        dx=dx,
        dy=dy,
        p0=p0,
        lambda_db=lambda_db,
        slit_x=slit_x,
        slit_separation=slit_separation,
        slit_separation_effective=d_eff,
        slit_width=slit_width,
        screen_x=screen_x,
        screen_distance=actual_dist,
        fringe_spacing_exact=fringe_exact,
        fringe_spacing_measured=fringe_meas,
        fringe_spacing_rel_err=rel_err,
        visibility=visibility,
        y_axis=y,
        screen_intensity=screen_fluence,
        max_norm_err=max_norm_err,
        elapsed_s=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Benchmark entry point
# ---------------------------------------------------------------------------


def run_benchmark() -> str:
    """Run CPU Split-Operator FFT TDSE quantum-mechanics benchmarks."""
    ho = run_harmonic_coherent_state()
    tun = run_barrier_tunneling_benchmark()
    ds = run_double_slit_2d()

    lines = [
        "### Split-Operator FFT TDSE (CPU Numerical Quantum-Mechanics Simulation)",
        "",
        "All measurements run in single-threaded NumPy `complex128` on CPU (`OMP_NUM_THREADS=1`).",
        "",
        "### 1D Harmonic Oscillator Coherent State & Ehrenfest Theorem",
        f"- Grid: `N={ho.tdse.x.size}`, `dx={ho.tdse.dx:.4f}`, `dt={ho.tdse.dt:.5f}`, `T={ho.tdse.times[-1]:.2f}` (`2` periods)",
        f"- Max norm drift `| ||psi||^2 - 1 |`: `{ho.tdse.max_norm_err:.3e}`",
        f"- Max energy rel drift `|<H>(t) - <H>(0)| / |<H>(0)|`: `{ho.tdse.max_energy_rel_err:.3e}` (exact `<H>={ho.energy_exact:.6f}`)",
        f"- Coherent trajectory max error: `<x>` `{ho.x_max_err:.3e}`, `<p>` `{ho.p_max_err:.3e}`",
        f"- Heisenberg product `sigma_x * sigma_p`: mean `{ho.heisenberg_product_mean:.12f}` (exact `0.5`, max err `{ho.heisenberg_max_err:.3e}`)",
        f"- Ehrenfest RMSE: `d<x>/dt - <p>/m` = `{ho.ehrenfest['dx_dt_rmse']:.3e}`, `d<p>/dt - <-dV/dx>` = `{ho.ehrenfest['dp_dt_rmse']:.3e}`",
        f"- Runtime: `{ho.tdse.elapsed_s * 1e3:.1f}` ms",
        "",
        "### 1D Rectangular Barrier Quantum Tunneling (Exact vs WKB vs TDSE)",
        f"- Grid: `N={tun.n}`, `dx={tun.dx:.4f}`, barrier `V0={tun.barrier_height:.2f}`, `a_eff={tun.effective_width:.4f}`, packet `sigma_x={tun.sigma_x:.1f}`",
        f"- Max `|T_sim - T_exact_avg|`: `{tun.max_err_vs_packet_avg:.3e}`; max norm drift: `{tun.max_norm_err:.3e}`",
    ]
    for pt in tun.points:
        wkb_str = f"{pt.t_wkb:.5f}" if pt.t_wkb is not None else "n/a"
        lines.append(
            f"- `{pt.regime}` (`E/V0={pt.energy / tun.barrier_height:.3f}`): "
            f"`T_sim={pt.t_sim:.5f}`, `T_exact(E0)={pt.t_exact:.5f}`, "
            f"`T_exact_avg={pt.t_exact_packet_avg:.5f}`, `T_WKB={wkb_str}`, "
            f"`R+T={pt.r_sim + pt.t_sim:.6f}`"
        )
    lines.extend(
        [
            f"- Runtime: `{tun.elapsed_s * 1e3:.1f}` ms",
            "",
            "### 2D Double-Slit Wavepacket Interference (Split-Operator FFT)",
            f"- Grid: `{ds.nx}x{ds.ny}`, domain `{ds.lx:.1f}x{ds.ly:.1f}`, `dx={ds.dx:.4f}`, `p0={ds.p0:.2f}`, `lambda_dB={ds.lambda_db:.4f}`",
            f"- Geometry: slit separation `d_eff={ds.slit_separation_effective:.4f}`, slit width `w={ds.slit_width:.2f}`, screen distance `L={ds.screen_distance:.3f}`",
            f"- Central fringe spacing: measured `{ds.fringe_spacing_measured:.4f}` vs exact `lambda_dB * L / d = {ds.fringe_spacing_exact:.4f}` (rel err `{ds.fringe_spacing_rel_err:.3%}`)",
            f"- Central Michelson visibility: `{ds.visibility:.4f}`",
            f"- Max norm drift `| ||psi||^2 - 1 |`: `{ds.max_norm_err:.3e}`",
            f"- Runtime: `{ds.elapsed_s * 1e3:.1f}` ms",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
