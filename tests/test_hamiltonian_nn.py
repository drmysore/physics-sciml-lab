"""Tests for symplectic integrators, invariants, and Hamiltonian Neural Networks."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from physics_sciml_lab.hamiltonian_nn import (
    ALL_INTEGRATORS,
    SYMPLECTIC_INTEGRATORS,
    BaselineVectorFieldNN,
    HamiltonianNN,
    HarmonicOscillator,
    KeplerTwoBody,
    NonlinearPendulum,
    build_phase_space_dataset,
    integrate,
    run_benchmark,
    step_jacobian_fd,
    symplecticity_residual,
    train_and_evaluate_model,
)


def _estimate_order(method: str, dt1: float = 0.1, dt2: float = 0.05, t_end: float = 2.0) -> float:
    ho = HarmonicOscillator(mass=1.0, stiffness=1.0)
    q0 = np.array([1.2], dtype=np.float64)
    p0 = np.array([-0.4], dtype=np.float64)
    n1 = int(round(t_end / dt1))
    n2 = int(round(t_end / dt2))
    r1 = integrate(ho, q0, p0, dt1, n1, method)  # type: ignore[arg-type]
    r2 = integrate(ho, q0, p0, dt2, n2, method)  # type: ignore[arg-type]
    q_ex1, p_ex1 = ho.exact_trajectory(q0, p0, r1.times[-1:])
    q_ex2, p_ex2 = ho.exact_trajectory(q0, p0, r2.times[-1:])
    err1 = float(np.hypot(r1.q[-1, 0] - q_ex1[0, 0], r1.p[-1, 0] - p_ex1[0, 0]))
    err2 = float(np.hypot(r2.q[-1, 0] - q_ex2[0, 0], r2.p[-1, 0] - p_ex2[0, 0]))
    return math.log(err1 / err2, 2.0)


@pytest.mark.parametrize(
    ("method", "expected_order", "tol"),
    [
        ("forward_euler", 1.0, 0.2),
        ("symplectic_euler", 1.0, 0.2),
        ("velocity_verlet", 2.0, 0.15),
        ("rk4", 4.0, 0.15),
        ("yoshida4", 4.0, 0.15),
    ],
)
def test_integrator_convergence_order_harmonic_oscillator(
    method: str, expected_order: float, tol: float
) -> None:
    observed = _estimate_order(method)
    assert abs(observed - expected_order) < tol, (
        f"{method}: expected order ~{expected_order}, got {observed:.3f}"
    )


@pytest.mark.parametrize("method", ALL_INTEGRATORS)
def test_symplecticity_condition_on_nonlinear_pendulum(method: str) -> None:
    pend = NonlinearPendulum(mass=1.0, length=1.0, gravity=1.0)
    q0 = np.array([1.1], dtype=np.float64)
    p0 = np.array([0.7], dtype=np.float64)
    jac = step_jacobian_fd(pend, q0, p0, dt=0.5, method=method, eps=1e-6)
    res = symplecticity_residual(jac)
    if method in SYMPLECTIC_INTEGRATORS:
        assert res < 1e-9, f"{method} should satisfy M^T J M = J, got residual {res}"
    else:
        assert res > 1e-5, f"{method} is non-symplectic, got unexpectedly small residual {res}"


@pytest.mark.parametrize("method", ["velocity_verlet", "yoshida4"])
def test_symmetric_integrators_are_time_reversible(method: str) -> None:
    pend = NonlinearPendulum(mass=1.0, length=1.0, gravity=1.0)
    q0 = np.array([1.5], dtype=np.float64)
    p0 = np.array([0.3], dtype=np.float64)
    dt = 0.08
    n_steps = 100
    fwd = integrate(pend, q0, p0, dt, n_steps, method)  # type: ignore[arg-type]
    bwd = integrate(pend, fwd.q[-1], -fwd.p[-1], dt, n_steps, method)  # type: ignore[arg-type]
    assert np.allclose(bwd.q[-1], q0, atol=1e-12)
    assert np.allclose(-bwd.p[-1], p0, atol=1e-12)


def test_harmonic_oscillator_long_horizon_energy_conservation() -> None:
    ho = HarmonicOscillator(mass=1.0, stiffness=1.0)
    q0 = np.array([1.0], dtype=np.float64)
    p0 = np.array([0.0], dtype=np.float64)
    dt = 0.1
    n_steps = 2000

    fe = integrate(ho, q0, p0, dt, n_steps, "forward_euler")
    rk4 = integrate(ho, q0, p0, dt, n_steps, "rk4")
    se = integrate(ho, q0, p0, dt, n_steps, "symplectic_euler")
    vv = integrate(ho, q0, p0, dt, n_steps, "velocity_verlet")
    y4 = integrate(ho, q0, p0, dt, n_steps, "yoshida4")

    # Forward Euler blows up exponentially in energy.
    assert fe.max_abs_energy_drift > 1e3
    # Symplectic methods remain tightly bounded with negligible secular slope.
    assert se.max_abs_energy_drift < 0.1
    assert vv.max_abs_energy_drift < 5e-3
    assert y4.max_abs_energy_drift < 1e-5
    assert abs(vv.energy_drift_slope) < 1e-6
    assert abs(y4.energy_drift_slope) < 1e-9
    assert abs(y4.energy_drift_slope) < abs(rk4.energy_drift_slope)
    # Over long horizons, 4th-order Yoshida preserves energy far better than RK4.
    assert y4.max_abs_energy_drift < rk4.max_abs_energy_drift


def test_nonlinear_pendulum_libration_period_and_energy() -> None:
    pend = NonlinearPendulum(mass=1.0, length=1.0, gravity=1.0)
    q0_val = 2.0
    t_exact = pend.libration_period(q0_val)
    assert t_exact > pend.small_angle_period

    q0 = np.array([q0_val], dtype=np.float64)
    p0 = np.array([0.0], dtype=np.float64)
    n_steps = 400
    dt = t_exact / n_steps
    y4 = integrate(pend, q0, p0, dt, n_steps, "yoshida4")
    assert np.allclose(y4.q[-1], q0, atol=1e-6)
    assert np.allclose(y4.p[-1], p0, atol=1e-6)

    # Long horizon energy drift check.
    fe = integrate(pend, q0, p0, 0.1, 2000, "forward_euler")
    vv = integrate(pend, q0, p0, 0.1, 2000, "velocity_verlet")
    y4_long = integrate(pend, q0, p0, 0.1, 2000, "yoshida4")
    rk4_long = integrate(pend, q0, p0, 0.1, 2000, "rk4")

    assert vv.max_abs_energy_drift < 1e-2
    assert y4_long.max_abs_energy_drift < 1e-4
    assert vv.max_abs_energy_drift < fe.max_abs_energy_drift
    assert y4_long.max_abs_energy_drift < rk4_long.max_abs_energy_drift


def test_kepler_exact_trajectory_and_invariants() -> None:
    kepler = KeplerTwoBody(mu=1.0, eccentricity=0.6)
    a = 1.0
    e = 0.6
    period = kepler.orbital_period(a)
    times = np.linspace(0.0, period, 100)
    q_ex, p_ex = kepler.exact_trajectory(times, semi_major_axis=a, eccentricity=e)

    expected_h = -kepler.mu / (2.0 * a)
    expected_lz = math.sqrt(kepler.mu * a * (1.0 - e * e))
    expected_lrl_mag = kepler.mu * e

    for q, p in zip(q_ex, p_ex):
        assert math.isclose(kepler.hamiltonian(q, p), expected_h, abs_tol=1e-12)
        assert math.isclose(kepler.angular_momentum(q, p), expected_lz, abs_tol=1e-12)
        lrl = kepler.lrl_vector(q, p)
        assert math.isclose(float(np.linalg.norm(lrl)), expected_lrl_mag, abs_tol=1e-12)
        assert math.isclose(float(lrl[0]), expected_lrl_mag, abs_tol=1e-12)
        assert math.isclose(float(lrl[1]), 0.0, abs_tol=1e-12)


def test_kepler_long_horizon_symplectic_vs_nonsymplectic() -> None:
    kepler = KeplerTwoBody(mu=1.0, eccentricity=0.6)
    q0, p0 = kepler.initial_conditions(semi_major_axis=1.0, eccentricity=0.6)
    dt = 0.02
    n_steps = int(round(30.0 * kepler.orbital_period(1.0) / dt))

    fe = integrate(kepler, q0, p0, dt, n_steps, "forward_euler")
    rk4 = integrate(kepler, q0, p0, dt, n_steps, "rk4")
    se = integrate(kepler, q0, p0, dt, n_steps, "symplectic_euler")
    vv = integrate(kepler, q0, p0, dt, n_steps, "velocity_verlet")
    y4 = integrate(kepler, q0, p0, dt, n_steps, "yoshida4")

    # Symplectic splitting methods preserve quadratic invariant Lz to machine precision.
    for res in (se, vv, y4):
        assert res.max_abs_angmom_drift is not None
        assert res.max_abs_angmom_drift < 1e-11
        assert res.lrl_drift is not None
        assert res.max_lrl_drift is not None
        assert res.max_lrl_mag_drift is not None

    assert fe.max_abs_energy_drift > 1e-1
    assert fe.max_abs_angmom_drift is not None and fe.max_abs_angmom_drift > 1e-2
    assert rk4.max_abs_angmom_drift is not None
    assert rk4.max_lrl_mag_drift is not None
    assert y4.max_abs_angmom_drift < rk4.max_abs_angmom_drift
    assert y4.max_abs_energy_drift < rk4.max_abs_energy_drift
    assert abs(y4.energy_drift_slope) < abs(rk4.energy_drift_slope)
    assert y4.max_lrl_mag_drift < rk4.max_lrl_mag_drift


def test_hnn_liouville_divergence_free_and_autograd_field() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    hnn = HamiltonianNN(state_dim=4, hidden_dim=32, n_hidden=2)
    z = torch.randn(16, 4)
    div = hnn.symplectic_divergence(z)
    assert div.shape == (16,)
    assert torch.max(torch.abs(div)).item() < 1e-5

    # Verify canonical sign convention [dq/dt, dp/dt] = [+dH/dp, -dH/dq] via central FD.
    z0 = z[0].detach().numpy().astype(np.float64)
    vf_auto = hnn.vector_field_np(z0)
    eps = 1e-3
    grad_fd = np.empty(4, dtype=np.float64)
    for j in range(4):
        zp = z0.copy()
        zm = z0.copy()
        zp[j] += eps
        zm[j] -= eps
        hp = float(hnn.learned_energy_np(zp[None, :])[0])
        hm = float(hnn.learned_energy_np(zm[None, :])[0])
        grad_fd[j] = (hp - hm) / (2.0 * eps)
    vf_expected = np.concatenate([grad_fd[2:], -grad_fd[:2]])
    assert np.allclose(vf_auto, vf_expected, atol=5e-3)

    # Compare HNN output shapes with baseline MLP.
    mlp = BaselineVectorFieldNN(state_dim=4, hidden_dim=32, n_hidden=2)
    assert hnn.time_derivative(z).shape == (16, 4)
    assert mlp.time_derivative(z).shape == (16, 4)


@pytest.mark.parametrize(
    ("system", "noise_std", "check_mse"),
    [
        (HarmonicOscillator(1.0, 1.0), 0.0, True),
        (HarmonicOscillator(1.0, 1.0), 0.1, True),
        (NonlinearPendulum(1.0, 1.0, 1.0), 0.0, True),
        (NonlinearPendulum(1.0, 1.0, 1.0), 0.1, False),
    ],
)
def test_hnn_outperforms_baseline_mlp_on_rollout_and_energy(
    system: HarmonicOscillator | NonlinearPendulum,
    noise_std: float,
    check_mse: bool,
) -> None:
    ds = build_phase_space_dataset(
        system,
        n_train_trajs=25,
        n_test_trajs=5,
        t_span=3.0,
        samples_per_traj=30,
        deriv_noise_std=noise_std,
        seed=42,
    )
    _, mlp_ev = train_and_evaluate_model(
        "baseline_mlp",
        system,
        ds,
        hidden_dim=64,
        steps=900,
        lr=2e-3,
        rollout_steps=600,
        seed=7,
    )
    _, hnn_ev = train_and_evaluate_model(
        "hnn",
        system,
        ds,
        hidden_dim=64,
        steps=900,
        lr=2e-3,
        rollout_steps=600,
        seed=7,
    )

    assert hnn_ev.max_learned_energy_drift is not None
    assert hnn_ev.max_learned_energy_drift < 1e-3
    assert hnn_ev.max_true_energy_drift < mlp_ev.max_true_energy_drift
    if check_mse:
        assert hnn_ev.rollout_mse < mlp_ev.rollout_mse


def test_run_benchmark_format_and_honest_labeling() -> None:
    report = run_benchmark()
    assert isinstance(report, str) and len(report) > 200
    for line in report.splitlines():
        if line.startswith("#"):
            assert line.startswith("### "), f"Unexpected heading level: {line!r}"
    assert "CPU" in report
    assert "numerical/SciML simulation" in report
    for name in ALL_INTEGRATORS:
        assert name in report
    for name in ("harmonic_oscillator", "nonlinear_pendulum", "Kepler 2-body"):
        assert name in report
    assert "hnn" in report and "baseline_mlp" in report
    assert "H drift slope" in report
    assert "Max |Δ||A|||" in report
