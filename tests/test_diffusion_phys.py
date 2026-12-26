"""Tests for DDPM vs Conditional Flow Matching on 2D phase-space distributions."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from physics_sciml_lab.diffusion_phys import (
    NFE_BUDGETS,
    DataStandardizer,
    DoubleWellBoltzmann,
    NoiseSchedule,
    PendulumEnergyShell,
    TimeConditionedMLP,
    count_parameters,
    energy_shell_error,
    evaluate_distribution_suite,
    evaluate_physics_guidance,
    run_benchmark,
    sliced_wasserstein_1,
    train_ddpm,
    train_flow_matching,
    wasserstein_1d_exact,
    well_balance_error,
)


def _fd_grad(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(x, dtype=np.float64)
    for d in range(x.shape[-1]):
        xp = x.copy()
        xm = x.copy()
        xp[..., d] += eps
        xm[..., d] -= eps
        grad[..., d] = (fn(xp) - fn(xm)) / (2.0 * eps)
    return grad


def test_double_well_hamiltonian_grad_and_sampling() -> None:
    dw = DoubleWellBoltzmann(mass=1.2, barrier=0.9, well_pos=1.1, beta=2.0)
    rng = np.random.default_rng(123)
    pts = rng.normal(size=(32, 2))

    # NumPy vs PyTorch energy and gradient consistency + finite-difference check.
    e_np = dw.hamiltonian_np(pts)
    g_np = dw.energy_grad_np(pts)
    g_fd = _fd_grad(dw.hamiltonian_np, pts)
    assert np.allclose(g_np, g_fd, atol=1e-6, rtol=1e-6)

    pts_t = torch.tensor(pts, dtype=torch.float64, requires_grad=True)
    e_t = dw.hamiltonian_torch(pts_t)
    g_t = dw.energy_grad_torch(pts_t)
    g_auto = torch.autograd.grad(e_t.sum(), pts_t)[0]
    assert np.allclose(e_t.detach().numpy(), e_np, atol=1e-12)
    assert np.allclose(g_t.detach().numpy(), g_np, atol=1e-12)
    assert np.allclose(g_auto.detach().numpy(), g_np, atol=1e-12)

    # Exact Boltzmann equilibrium sampling statistics.
    samples = dw.sample(12000, seed=7)
    assert samples.shape == (12000, 2)
    assert np.all(np.isfinite(samples))
    expected_p_std = 1.0 / math.sqrt(dw.beta * dw.mass)
    assert abs(float(np.std(samples[:, 1])) - expected_p_std) < 0.03
    assert abs(float(np.mean(samples[:, 1]))) < 0.03
    assert well_balance_error(samples) < 0.02

    # Confirm clear bimodality: saddle at q=0 has lower density than wells at q=+-well_pos.
    q = samples[:, 0]
    well_mask = (np.abs(np.abs(q) - dw.well_pos) < 0.2)
    saddle_mask = np.abs(q) < 0.2
    assert float(np.sum(well_mask)) / 2.0 > 3.0 * float(np.sum(saddle_mask))


def test_pendulum_energy_shell_exact_invariant_and_validation() -> None:
    with pytest.raises(ValueError):
        PendulumEnergyShell(energy=0.0)
    with pytest.raises(ValueError):
        PendulumEnergyShell(energy=2.0)  # separatrix

    shell = PendulumEnergyShell(mass=1.0, length=1.2, gravity=0.9, energy=1.3)
    pts = shell.sample(4096, seed=11)
    assert pts.shape == (4096, 2)
    energies = shell.hamiltonian_np(pts.astype(np.float64))
    assert float(np.max(np.abs(energies - shell.energy))) < 1e-6
    assert abs(float(np.mean(pts[:, 0]))) < 0.08
    assert abs(float(np.mean(pts[:, 1]))) < 0.08

    # Gradient vs finite difference & autograd.
    g_np = shell.energy_grad_np(pts[:32].astype(np.float64))
    g_fd = _fd_grad(shell.hamiltonian_np, pts[:32].astype(np.float64))
    assert np.allclose(g_np, g_fd, atol=1e-6, rtol=1e-6)
    pts_t = torch.tensor(pts[:32], dtype=torch.float64, requires_grad=True)
    e_t = shell.hamiltonian_torch(pts_t)
    g_auto = torch.autograd.grad(e_t.sum(), pts_t)[0]
    assert np.allclose(shell.energy_grad_torch(pts_t).detach().numpy(), g_np, atol=1e-12)
    assert np.allclose(g_auto.detach().numpy(), g_np, atol=1e-12)

    # Thin shell variant stays centered on E0 with requested energy spread.
    thin = PendulumEnergyShell(energy=1.2, energy_noise_std=0.05)
    thin_pts = thin.sample(4000, seed=13)
    thin_e = thin.hamiltonian_np(thin_pts.astype(np.float64))
    assert abs(float(np.mean(thin_e)) - 1.2) < 0.01
    assert abs(float(np.std(thin_e)) - 0.05) < 0.01


def test_exact_sliced_wasserstein_1_metric_properties() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(500, 2))
    y = rng.normal(loc=[0.5, -0.3], scale=[1.2, 0.7], size=(500, 2))
    z = rng.normal(loc=[-0.8, 0.9], scale=[0.5, 1.4], size=(500, 2))

    # Identity, symmetry, scaling, triangle inequality.
    assert sliced_wasserstein_1(x, x) == 0.0
    assert math.isclose(sliced_wasserstein_1(x, y), sliced_wasserstein_1(y, x), rel_tol=1e-12)
    assert math.isclose(
        sliced_wasserstein_1(3.5 * x, 3.5 * y),
        3.5 * sliced_wasserstein_1(x, y),
        rel_tol=1e-12,
    )
    assert sliced_wasserstein_1(x, z) <= sliced_wasserstein_1(x, y) + sliced_wasserstein_1(y, z) + 1e-12

    # Closed-form 2D translation identity: E_theta[|theta . c|] = (2 / pi) * ||c||_2.
    shift = np.array([1.2, -0.9], dtype=np.float64)
    expected = (2.0 / math.pi) * float(np.linalg.norm(shift))
    observed = sliced_wasserstein_1(x, x + shift, n_projections=256, uniform_2d=True)
    assert abs(observed - expected) < 1e-3

    # Unequal-size exact CDF integral agrees closely with equal-size quantile formula.
    u_big = rng.normal(size=2000)
    v_small = rng.normal(loc=0.4, size=500)
    w_unequal = wasserstein_1d_exact(u_big, v_small)
    w_equal = wasserstein_1d_exact(u_big[:500], v_small)
    assert w_unequal > 0.3
    assert abs(w_unequal - w_equal) < 0.15


@pytest.mark.parametrize("schedule_name", ["linear", "cosine"])
def test_noise_schedule_properties(schedule_name: str) -> None:
    sched = NoiseSchedule(num_timesteps=1000, schedule=schedule_name)
    ab = sched.alpha_bars.numpy()
    assert np.all((ab > 0.0) & (ab <= 1.0))
    assert np.all(np.diff(ab) < 0.0)
    for nfe in NFE_BUDGETS:
        seq = sched.timestep_sequence(nfe)
        assert seq.shape == (nfe,)
        assert int(seq[0]) == 0
        assert int(seq[-1]) == 999
        assert np.all(np.diff(seq) > 0)

    with pytest.raises(ValueError):
        sched.timestep_sequence(0)
    with pytest.raises(ValueError):
        sched.timestep_sequence(1001)


def test_parameter_matching_and_exact_nfe_accounting() -> None:
    torch.set_num_threads(1)
    shell = PendulumEnergyShell(energy=1.4)
    data = shell.sample(512, seed=1)
    stdz = DataStandardizer.from_samples(data)

    ddpm, _, _ = train_ddpm(
        data, schedule_name="cosine", hidden_dim=32, n_hidden=2, steps=10, seed=0, standardizer=stdz
    )
    fm, _, _ = train_flow_matching(
        data, hidden_dim=32, n_hidden=2, steps=10, seed=0, standardizer=stdz
    )
    assert count_parameters(ddpm.net) == count_parameters(fm.net)
    assert count_parameters(fm.net) == count_parameters(
        TimeConditionedMLP(data_dim=2, hidden_dim=32, n_hidden=2)
    )

    for nfe in NFE_BUDGETS:
        pts_d, used_d = ddpm.sample(32, nfe=nfe, seed=3)
        pts_e, used_e = fm.sample(32, nfe=nfe, method="euler", seed=3)
        pts_r, used_r = fm.sample(32, nfe=nfe, method="rk2", seed=3)
        assert used_d == nfe
        assert used_e == nfe
        assert used_r == nfe
        for pts in (pts_d, pts_e, pts_r):
            assert pts.shape == (32, 2)
            assert np.all(np.isfinite(pts))


def test_flow_matching_few_step_advantage_and_guidance_on_pendulum() -> None:
    torch.set_num_threads(1)
    shell = PendulumEnergyShell(energy=1.4)
    suite, models, ref_data = evaluate_distribution_suite(
        shell,
        n_train=3072,
        n_eval=1024,
        train_steps=1200,
        batch_size=256,
        hidden_dim=64,
        n_hidden=3,
        nfe_budgets=(4, 10, 25),
        seed=43,
    )
    lookup = {(r.sampler, r.nfe): r for r in suite.rows}

    # Flow Matching dramatically outperforms DDPM at low NFE (4 and 10).
    assert lookup[("fm_euler", 4)].sw1 < 0.5 * lookup[("ddpm_cosine", 4)].sw1
    assert lookup[("fm_rk2", 10)].sw1 < 0.4 * lookup[("ddpm_cosine", 10)].sw1
    assert lookup[("fm_rk2", 10)].energy_error < 0.5 * lookup[("ddpm_cosine", 10)].energy_error
    assert lookup[("fm_rk2", 25)].sw1 < 0.12

    # Physics guidance reduces mean energy-shell error on both DDPM and FM.
    g_rows = evaluate_physics_guidance(
        shell,
        ddpm_model=models["ddpm_cosine"],  # type: ignore[arg-type]
        fm_model=models["fm"],  # type: ignore[arg-type]
        ref_data=ref_data,
        guidance_scales=(0.0, 1.0),
        nfe_ddpm=25,
        nfe_fm=10,
        seed=99,
    )
    g_map = {(r.sampler, r.guidance_scale): r for r in g_rows}
    assert g_map[("ddpm_cosine", 1.0)].energy_mae < 0.3 * g_map[("ddpm_cosine", 0.0)].energy_mae
    assert g_map[("fm_rk2", 1.0)].energy_mae < g_map[("fm_rk2", 0.0)].energy_mae
    assert g_map[("ddpm_cosine", 1.0)].sw1 < g_map[("ddpm_cosine", 0.0)].sw1


def test_double_well_flow_matching_beats_ddpm_at_few_steps() -> None:
    torch.set_num_threads(1)
    dw = DoubleWellBoltzmann(mass=1.0, barrier=1.0, well_pos=1.0, beta=2.0)
    train_data = dw.sample(3072, seed=10)
    ref_data = dw.sample(1024, seed=1010)
    stdz = DataStandardizer.from_samples(train_data)

    ddpm_cos, _, _ = train_ddpm(
        train_data, schedule_name="cosine", hidden_dim=64, n_hidden=3, steps=1200, seed=10, standardizer=stdz
    )
    fm, _, _ = train_flow_matching(
        train_data, hidden_dim=64, n_hidden=3, steps=1200, seed=10, standardizer=stdz
    )

    pts_d4, _ = ddpm_cos.sample(1024, nfe=4, seed=50)
    pts_f4, _ = fm.sample(1024, nfe=4, method="rk2", seed=50)

    sw_d4 = sliced_wasserstein_1(pts_d4, ref_data)
    sw_f4 = sliced_wasserstein_1(pts_f4, ref_data)
    assert sw_f4 < 0.5 * sw_d4
    assert well_balance_error(pts_f4) < 0.08
    assert energy_shell_error(pts_f4, dw, ref_samples=ref_data) < energy_shell_error(
        pts_d4, dw, ref_samples=ref_data
    )


def test_run_benchmark_format_and_honest_labeling() -> None:
    report = run_benchmark()
    assert len(report) > 200
    assert "CPU" in report
    assert "not GPU kernel timings" in report
    assert "SW1" in report
    assert "NFE" in report
    assert "Physics-Guided" in report

    for line in report.splitlines():
        if line.startswith("#"):
            assert line.startswith("### "), f"Unexpected heading level: {line!r}"
