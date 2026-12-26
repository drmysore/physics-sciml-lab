"""Tests for pseudo-spectral Burgers/Navier-Stokes solvers and 1D FNO."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from physics_sciml_lab.fno_navier import (
    BurgersSpectral1D,
    CNN1d,
    FNO1d,
    MLP1d,
    NavierStokes2D,
    SpectralConv1d,
    burgers_grid,
    cole_hopf_exact,
    configure_cpu_threads,
    eval_periodic_grf,
    evaluate_operator,
    generate_burgers_dataset,
    random_vorticity_ic,
    relative_l2_error,
    run_benchmark,
    sample_periodic_grf_coeffs,
    taylor_green_vorticity,
    train_operator,
)


@pytest.fixture(autouse=True)
def _single_thread_cpu() -> None:
    configure_cpu_threads(1)


# ---------------------------------------------------------------------------
# 1D viscous Burgers solver tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["etdrk4", "rk4"])
def test_burgers_matches_cole_hopf_exact(method: str) -> None:
    nu = 0.05
    t_final = 0.5
    solver = BurgersSpectral1D(n=64, nu=nu, method=method)
    u0 = cole_hopf_exact(solver.x, 0.0, nu)
    u_exact = cole_hopf_exact(solver.x, t_final, nu)

    res = solver.solve(u0, t_final=t_final, dt=0.005)
    err = float(relative_l2_error(res.final, u_exact, axis=0))
    assert err < 1e-8


def test_burgers_etdrk4_fourth_order_temporal_convergence() -> None:
    nu = 0.05
    t_final = 0.4
    x = burgers_grid(64)
    u0 = np.sin(x) + 0.35 * np.cos(2.0 * x)
    ref = BurgersSpectral1D(n=64, nu=nu, method="etdrk4").solve(u0, t_final, dt=0.0005).final

    dts = [0.04, 0.02, 0.01]
    errs = [
        float(
            relative_l2_error(
                BurgersSpectral1D(n=64, nu=nu, method="etdrk4").solve(u0, t_final, dt).final,
                ref,
                axis=0,
            )
        )
        for dt in dts
    ]
    order = math.log(errs[0] / errs[2]) / math.log(dts[0] / dts[2])
    assert 3.7 <= order <= 4.3


def test_burgers_mass_conservation_and_energy_decay() -> None:
    nu = 0.05
    solver = BurgersSpectral1D(n=64, nu=nu, method="etdrk4")
    u0 = 0.4 + np.sin(solver.x) + 0.5 * np.sin(2.0 * solver.x + 0.3)

    res = solver.solve(u0, t_final=1.0, dt=0.002, record_every=1)

    # Exact mass/mean conservation in conservative pseudo-spectral form.
    assert np.max(np.abs(res.mass - res.mass[0])) < 1e-13
    # Strict monotonic kinetic energy decay for unforced viscous evolution.
    assert np.all(np.diff(res.energy) < 0.0)
    # Energy balance: E(T) - E(0) == -nu * integral <u_x^2> dt.
    de_actual = float(res.energy[-1] - res.energy[0])
    de_theory = float(-np.trapezoid(res.dissipation, res.times))
    assert abs(de_actual - de_theory) / abs(de_theory) < 1e-6


def test_burgers_solve_batch_matches_single_solve() -> None:
    solver = BurgersSpectral1D(n=64, nu=0.05, method="etdrk4")
    coeffs = sample_periodic_grf_coeffs(4, n_modes=5, seed=11)
    u0 = eval_periodic_grf(*coeffs, n=64)

    batch_out = solver.solve_batch(u0, t_final=0.3, dt=0.01)
    single_out = np.stack([solver.solve(row, t_final=0.3, dt=0.01).final for row in u0], axis=0)
    assert np.allclose(batch_out, single_out, atol=1e-13, rtol=1e-13)


def test_burgers_validation_errors() -> None:
    with pytest.raises(ValueError):
        BurgersSpectral1D(n=4)
    with pytest.raises(ValueError):
        BurgersSpectral1D(n=16, nu=-0.1)
    solver = BurgersSpectral1D(n=16)
    with pytest.raises(ValueError):
        solver.solve(np.zeros(8), t_final=0.1, dt=0.01)


# ---------------------------------------------------------------------------
# 2D incompressible Navier-Stokes solver tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["etdrk4", "rk4"])
def test_navier_stokes_matches_taylor_green_exact(method: str) -> None:
    nu = 0.05
    t_final = 0.5
    ns = NavierStokes2D(n=32, nu=nu, method=method)
    w0 = taylor_green_vorticity(ns.x, ns.y, 0.0, nu)
    w_exact = taylor_green_vorticity(ns.x, ns.y, t_final, nu)

    res = ns.solve(w0, t_final=t_final, dt=0.01)
    err = float(relative_l2_error(res.final_omega, w_exact, axis=(0, 1)))
    assert err < 1e-8
    assert float(np.max(res.max_divergence)) < 1e-12


def test_navier_stokes_unforced_decay_invariants() -> None:
    nu = 0.02
    ns = NavierStokes2D(n=32, nu=nu, method="etdrk4")
    w0 = random_vorticity_ic(32, seed=42, max_mode=4, rms=2.0)

    res = ns.solve(w0, t_final=0.5, dt=0.005, record_every=1)

    # Net circulation (mean vorticity) is conserved to machine precision.
    assert np.max(np.abs(res.mean_vorticity - res.mean_vorticity[0])) < 1e-13
    # Velocity field remains divergence-free throughout integration.
    assert np.max(res.max_divergence) < 1e-12
    # Both kinetic energy and enstrophy monotonically decay in unforced 2D NS.
    assert np.all(np.diff(res.energy) < 0.0)
    assert np.all(np.diff(res.enstrophy) < 0.0)
    # Exact dissipation identity: dE/dt = -2 * nu * Z(t).
    de_actual = float(res.energy[-1] - res.energy[0])
    de_theory = float(-2.0 * nu * np.trapezoid(res.enstrophy, res.times))
    assert abs(de_actual - de_theory) / abs(de_theory) < 1e-4


def test_navier_stokes_forced_runs_cleanly() -> None:
    ns = NavierStokes2D(n=32, nu=0.05, method="etdrk4")
    w0 = np.zeros((32, 32), dtype=np.float64)
    res = ns.solve(
        w0,
        t_final=0.2,
        dt=0.01,
        forcing=lambda x, y: np.sin(2.0 * y),
    )
    assert np.isfinite(res.final_omega).all()
    assert res.energy[-1] > res.energy[0]


# ---------------------------------------------------------------------------
# FNO1d resolution invariance and zero-shot super-resolution tests
# ---------------------------------------------------------------------------


def test_spectral_conv1d_and_fno_are_resolution_invariant() -> None:
    torch.manual_seed(7)
    conv = SpectralConv1d(in_channels=4, out_channels=4, modes=8)
    conv.eval()

    a, b = sample_periodic_grf_coeffs(3, n_modes=5, seed=9)
    # Build identical smooth multi-channel signals at N=64, 128, 256.
    outs = {}
    for n in [64, 128, 256]:
        x_np = np.stack([eval_periodic_grf(a, b, n) for _ in range(4)], axis=1)
        with torch.no_grad():
            outs[n] = conv(torch.tensor(x_np, dtype=torch.float32)).numpy()

    assert np.allclose(outs[128][:, :, ::2], outs[64], atol=1e-5)
    assert np.allclose(outs[256][:, :, ::4], outs[64], atol=1e-5)

    # Full untrained FNO1d must also agree across resolutions on smooth input.
    torch.manual_seed(13)
    fno = FNO1d(modes=10, width=16, n_layers=2)
    fno.eval()
    u_outs = {}
    for n in [64, 128, 256]:
        u_np = eval_periodic_grf(a, b, n)
        with torch.no_grad():
            u_outs[n] = fno(torch.tensor(u_np, dtype=torch.float32)).numpy()

    assert np.allclose(u_outs[128][:, ::2], u_outs[64], atol=1e-4)
    assert np.allclose(u_outs[256][:, ::4], u_outs[64], atol=1e-4)


def test_fno_zero_shot_super_resolution_beats_baselines() -> None:
    nu = 0.05
    t_final = 0.5
    dt = 0.005

    train_coeffs = sample_periodic_grf_coeffs(160, n_modes=6, amplitude=1.0, seed=101)
    test_coeffs = sample_periodic_grf_coeffs(48, n_modes=6, amplitude=1.0, seed=202)

    u0_tr, ut_tr = generate_burgers_dataset(
        160, n=64, nu=nu, t_final=t_final, dt=dt, coeffs=train_coeffs
    )
    u0_te64, ut_te64 = generate_burgers_dataset(
        48, n=64, nu=nu, t_final=t_final, dt=dt, coeffs=test_coeffs
    )
    u0_te128, ut_te128 = generate_burgers_dataset(
        48, n=128, nu=nu, t_final=t_final, dt=dt, coeffs=test_coeffs
    )
    u0_te256, ut_te256 = generate_burgers_dataset(
        48, n=256, nu=nu, t_final=t_final, dt=dt, coeffs=test_coeffs
    )

    pers_64 = float(np.mean(relative_l2_error(u0_te64, ut_te64, axis=-1)))

    torch.manual_seed(0)
    fno_res = train_operator(
        FNO1d(modes=12, width=24, n_layers=3),
        u0_tr,
        ut_tr,
        epochs=80,
        batch_size=64,
        lr=6e-3,
        seed=0,
    )
    torch.manual_seed(1)
    mlp_res = train_operator(
        MLP1d(n_grid=64, hidden=128),
        u0_tr,
        ut_tr,
        epochs=80,
        batch_size=64,
        lr=6e-3,
        seed=1,
    )
    torch.manual_seed(2)
    cnn_res = train_operator(
        CNN1d(width=24, kernel_size=5, n_layers=3),
        u0_tr,
        ut_tr,
        epochs=80,
        batch_size=64,
        lr=6e-3,
        seed=2,
    )

    fno_64, _ = evaluate_operator(fno_res.model, u0_te64, ut_te64)
    fno_128, _ = evaluate_operator(fno_res.model, u0_te128, ut_te128)
    fno_256, _ = evaluate_operator(fno_res.model, u0_te256, ut_te256)
    mlp_64, _ = evaluate_operator(mlp_res.model, u0_te64, ut_te64)
    cnn_64, _ = evaluate_operator(cnn_res.model, u0_te64, ut_te64)
    cnn_256, _ = evaluate_operator(cnn_res.model, u0_te256, ut_te256)

    # FNO should learn the nonlinear Burgers operator accurately at N=64.
    assert fno_64 < 0.08
    assert fno_64 < 0.25 * pers_64
    assert fno_64 < mlp_64
    assert fno_64 < cnn_64

    # Genuine zero-shot super-resolution: error stays low at N=128 and N=256.
    assert fno_128 < 0.08
    assert fno_256 < 0.08
    assert abs(fno_256 - fno_64) < 0.02
    # Fixed-grid CNN degrades when evaluated at 4x resolution.
    assert fno_256 < cnn_256


def test_run_benchmark_format_and_headings() -> None:
    report = run_benchmark()
    assert isinstance(report, str)
    headings = [line for line in report.splitlines() if line.startswith("#")]
    assert len(headings) >= 3
    assert all(line.startswith("### ") for line in headings)
    assert "CPU SciML" in report
    assert "zero-shot" in report.lower()
    assert "Cole-Hopf" in report
    assert "Taylor-Green" in report
