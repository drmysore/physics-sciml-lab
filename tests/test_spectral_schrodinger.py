"""Unit and physics-verification tests for Split-Operator FFT TDSE solver."""

from __future__ import annotations

import math

import numpy as np
import pytest

from physics_sciml_lab.spectral_schrodinger import (
    barrier_resonance_energies,
    ehrenfest_residuals,
    energy_expectation_1d,
    expectation_p,
    expectation_x,
    gaussian_wavepacket_1d,
    make_grid_1d,
    norm_1d,
    rectangular_barrier_transmission_exact,
    rectangular_barrier_transmission_wkb,
    run_barrier_tunneling_benchmark,
    run_benchmark,
    run_double_slit_2d,
    run_harmonic_coherent_state,
    solve_tdse_1d,
    uncertainty_xp,
)


def test_grid_and_gaussian_wavepacket_properties() -> None:
    x, k, dx = make_grid_1d(512, 24.0)
    assert np.isclose(dx, 24.0 / 512.0, atol=1e-15)
    assert np.isclose(k[0], 0.0, atol=1e-15)

    hbar = 1.3
    sigma = 0.85
    x0 = -1.2
    p0 = 2.7
    psi = gaussian_wavepacket_1d(x, x0=x0, p0=p0, sigma=sigma, hbar=hbar)

    assert psi.dtype == np.complex128
    assert abs(norm_1d(psi, dx) - 1.0) < 1e-14
    assert abs(expectation_x(psi, x, dx) - x0) < 1e-12
    assert abs(expectation_p(psi, k, hbar=hbar) - p0) < 1e-12

    sx, sp, prod = uncertainty_xp(psi, x, k, dx, hbar=hbar)
    assert abs(sx - sigma) < 1e-12
    assert abs(sp - 0.5 * hbar / sigma) < 1e-12
    assert abs(prod - 0.5 * hbar) < 1e-12


def test_strang_unitarity_and_second_order_convergence() -> None:
    x, k, dx = make_grid_1d(512, 24.0)
    omega = 1.0
    mass = 1.0
    hbar = 1.0
    x0 = 2.0
    sigma0 = math.sqrt(hbar / (2.0 * mass * omega))
    psi0 = gaussian_wavepacket_1d(x, x0=x0, p0=0.0, sigma=sigma0, hbar=hbar)
    v_x = 0.5 * mass * omega * omega * x * x

    t_final = 1.6
    # Compare dt vs dt/2 against the exact coherent state final wavefunction.
    n1 = 64
    n2 = 128
    dt1 = t_final / n1
    dt2 = t_final / n2

    r1 = solve_tdse_1d(psi0, x, v_x, dt1, n1, hbar=hbar, mass=mass, record_every=n1)
    r2 = solve_tdse_1d(psi0, x, v_x, dt2, n2, hbar=hbar, mass=mass, record_every=n2)

    assert r1.max_norm_err < 1e-13
    assert r2.max_norm_err < 1e-13

    xc = x0 * math.cos(omega * t_final)
    pc = -mass * omega * x0 * math.sin(omega * t_final)
    # Coherent state acquires a global phase -omega*t/2 - (x0*pc)/(2*hbar) plus classical action phase.
    def _overlap_err(psi: np.ndarray) -> float:
        ref = gaussian_wavepacket_1d(x, x0=xc, p0=pc, sigma=sigma0, hbar=hbar)
        phase = np.vdot(ref, psi) * dx
        aligned = ref * (phase / abs(phase))
        return math.sqrt(norm_1d(psi - aligned, dx))

    err1 = _overlap_err(r1.psi_final)
    err2 = _overlap_err(r2.psi_final)
    order = math.log(err1 / err2, 2.0)
    assert err2 < err1
    assert order > 1.85


def test_harmonic_coherent_state_and_heisenberg_product() -> None:
    res = run_harmonic_coherent_state()
    assert res.tdse.max_norm_err < 1e-12
    assert res.tdse.max_energy_rel_err < 1e-4
    assert abs(res.tdse.energy_total[0] - res.energy_exact) < 1e-10
    assert res.x_max_err < 1e-3
    assert res.p_max_err < 1e-3
    assert abs(res.heisenberg_product_mean - 0.5) < 1e-9
    assert res.heisenberg_max_err < 1e-8
    assert res.ehrenfest["dx_dt_rmse"] < 5e-4
    assert res.ehrenfest["dp_dt_rmse"] < 5e-4


def test_ehrenfest_theorem_anharmonic_potential() -> None:
    x, k, dx = make_grid_1d(512, 20.0)
    lam = 0.15
    v_x = 0.5 * x * x + lam * x**4
    dv_dx = x + 4.0 * lam * x**3
    psi0 = gaussian_wavepacket_1d(x, x0=1.2, p0=0.4, sigma=0.7, hbar=1.0)

    res = solve_tdse_1d(psi0, x, v_x, dt=0.005, n_steps=400, dv_dx=dv_dx, record_every=2)
    assert res.max_norm_err < 1e-13
    assert res.max_energy_rel_err < 5e-4

    eh = ehrenfest_residuals(res)
    assert eh["dx_dt_rmse"] < 2e-4
    assert eh["dp_dt_rmse"] < 2e-4

    # Confirm the anharmonic quantum state truly distinguishes <-V'(x)> from -V'(<x>).
    assert res.force_mean is not None
    naive_force = -(res.x_mean + 4.0 * lam * res.x_mean**3)
    assert float(np.max(np.abs(res.force_mean - naive_force))) > 0.1


def test_energy_expectation_ground_state_harmonic() -> None:
    x, k, dx = make_grid_1d(512, 20.0)
    omega = 2.0
    mass = 1.5
    hbar = 0.8
    sigma0 = math.sqrt(hbar / (2.0 * mass * omega))
    psi0 = gaussian_wavepacket_1d(x, x0=0.0, p0=0.0, sigma=sigma0, hbar=hbar)
    v_x = 0.5 * mass * omega * omega * x * x
    e_tot, e_kin, e_pot = energy_expectation_1d(psi0, v_x, k, dx, hbar=hbar, mass=mass)
    e0 = 0.5 * hbar * omega
    assert abs(e_tot - e0) < 1e-12
    assert abs(e_kin - 0.5 * e0) < 1e-12
    assert abs(e_pot - 0.5 * e0) < 1e-12


def test_rectangular_barrier_exact_and_wkb_formulas() -> None:
    v0 = 10.0
    a = 1.5

    # Continuity across E = V0.
    t_top = rectangular_barrier_transmission_exact(v0, v0, a)
    t_left = rectangular_barrier_transmission_exact(v0 * (1.0 - 1e-7), v0, a)
    t_right = rectangular_barrier_transmission_exact(v0 * (1.0 + 1e-7), v0, a)
    assert abs(t_left - t_top) < 1e-6
    assert abs(t_right - t_top) < 1e-6

    # Monotonic increase below the barrier.
    es = np.linspace(0.5, 9.5, 10)
    ts = [rectangular_barrier_transmission_exact(float(e), v0, a) for e in es]
    assert all(ts[i] < ts[i + 1] for i in range(len(ts) - 1))

    # Transmission resonances satisfy T_exact(E_n) == 1.
    for e_res in barrier_resonance_energies(v0, a, n_modes=4):
        assert abs(rectangular_barrier_transmission_exact(float(e_res), v0, a) - 1.0) < 1e-14

    # Deep below barrier, WKB is defined and matches the exact exponential decay rate.
    assert rectangular_barrier_transmission_wkb(v0, v0, a) is None
    assert rectangular_barrier_transmission_wkb(1.5 * v0, v0, a) is None
    e_deep = 2.0
    t_ex_deep = rectangular_barrier_transmission_exact(e_deep, v0, a)
    t_wkb_deep = rectangular_barrier_transmission_wkb(e_deep, v0, a)
    assert t_wkb_deep is not None
    kappa = math.sqrt(2.0 * (v0 - e_deep))
    prefactor = 16.0 * e_deep * (v0 - e_deep) / (v0 * v0)
    assert abs(t_ex_deep / (prefactor * t_wkb_deep) - 1.0) < 1e-3
    assert math.isclose(math.log(t_wkb_deep), -2.0 * kappa * a, rel_tol=1e-12)


def test_barrier_tunneling_tdse_matches_exact() -> None:
    res = run_barrier_tunneling_benchmark()
    assert abs(res.effective_width - res.barrier_width) < 1e-12
    assert res.max_norm_err < 1e-12
    assert res.max_err_vs_packet_avg < 2e-2

    by_regime = {p.regime: p for p in res.points}
    for pt in res.points:
        assert abs((pt.r_sim + pt.t_sim + pt.t_inside) - 1.0) < 1e-12
        assert pt.t_inside < 1e-4

    assert by_regime["below-deep"].abs_err_vs_avg < 1e-3
    assert by_regime["below-shallow"].abs_err_vs_avg < 5e-3
    assert by_regime["barrier-top"].abs_err_vs_avg < 1e-2
    assert by_regime["resonance-n1"].abs_err_vs_avg < 2e-3
    assert by_regime["below-deep"].t_sim > 0.0
    assert by_regime["below-deep"].t_sim < by_regime["below-shallow"].t_sim
    assert by_regime["below-shallow"].t_sim < by_regime["barrier-top"].t_sim
    assert by_regime["resonance-n1"].t_sim > 0.98


def test_double_slit_2d_interference_fringes() -> None:
    res = run_double_slit_2d()
    assert res.max_norm_err < 1e-13
    assert abs(res.slit_separation_effective - res.slit_separation) < 1e-12
    assert res.fringe_spacing_rel_err < 0.05
    assert res.visibility > 0.90
    # Intensity profile must stay symmetric about y = 0 (up to FFT grid index shift).
    pos_mask = (res.y_axis > 0.0) & (res.y_axis < 10.0)
    neg_y = -res.y_axis[pos_mask]
    i_pos = res.screen_intensity[pos_mask]
    i_neg = np.interp(neg_y, res.y_axis, res.screen_intensity)
    rel_asym = float(np.max(np.abs(i_pos - i_neg)) / np.max(res.screen_intensity))
    assert rel_asym < 1e-12


def test_run_benchmark_format_and_honest_labeling() -> None:
    report = run_benchmark()
    headings = [line for line in report.splitlines() if line.startswith("#")]
    assert len(headings) >= 4
    assert all(h.startswith("### ") for h in headings)
    lower = report.lower()
    assert "cpu" in lower
    assert "omp_num_threads=1" in lower
    assert "harmonic" in lower
    assert "tunneling" in lower
    assert "double-slit" in lower


def test_input_validation_errors() -> None:
    with pytest.raises(ValueError):
        make_grid_1d(1, 10.0)
    with pytest.raises(ValueError):
        make_grid_1d(32, -5.0)
    x, _, _ = make_grid_1d(64, 10.0)
    with pytest.raises(ValueError):
        gaussian_wavepacket_1d(x, 0.0, 0.0, 0.0)
    psi0 = gaussian_wavepacket_1d(x, 0.0, 0.0, 1.0)
    v_x = np.zeros_like(x)
    with pytest.raises(ValueError):
        solve_tdse_1d(psi0, x, v_x, 0.01, -1)
    with pytest.raises(ValueError):
        solve_tdse_1d(psi0, x, v_x, 0.01, 5, record_every=0)
    with pytest.raises(ValueError):
        solve_tdse_1d(psi0[:-1], x, v_x, 0.01, 5)
    no_force = solve_tdse_1d(psi0, x, v_x, 0.01, 4, record_every=1)
    with pytest.raises(ValueError):
        ehrenfest_residuals(no_force)
