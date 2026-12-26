"""Tests for Euler-Lagrange pendulums, chaos diagnostics, and Lagrangian Neural Networks."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from physics_sciml_lab.lagrangian_nn import (
    BaselineAccelerationNN,
    DoublePendulum,
    LagrangianNN,
    SinglePendulum,
    benettin_lyapunov_exponent,
    build_acceleration_dataset,
    euler_lagrange_acceleration,
    rk4_integrate,
    run_benchmark,
    train_and_evaluate_model,
    twin_trajectory_divergence,
)


@pytest.mark.parametrize("damping_mode", ["tikhonov_normal", "diagonal"])
def test_single_pendulum_analytical_vs_autograd_euler_lagrange(damping_mode: str) -> None:
    torch.set_num_threads(1)
    sp = SinglePendulum(mass=1.3, length=0.8, gravity=9.81)
    rng = np.random.default_rng(1)
    q_np = rng.uniform(-math.pi, math.pi, size=(32, 1))
    v_np = rng.uniform(-4.0, 4.0, size=(32, 1))
    a_exact = np.array([sp.acceleration(q_np[i], v_np[i]) for i in range(32)])

    q_t = torch.tensor(q_np, dtype=torch.float64, requires_grad=True)
    v_t = torch.tensor(v_np, dtype=torch.float64, requires_grad=True)
    a_auto, grad_v, hess = euler_lagrange_acceleration(
        sp.lagrangian_torch,
        q_t,
        v_t,
        damping=1e-12,
        damping_mode=damping_mode,  # type: ignore[arg-type]
        create_graph=False,
    )
    assert np.allclose(a_auto.detach().numpy(), a_exact, atol=1e-10, rtol=1e-10)
    # Check Legendre transform energy equals T + V.
    lag = sp.lagrangian_torch(q_t, v_t).detach().numpy()
    e_leg = (v_t * grad_v).sum(dim=-1).detach().numpy() - lag
    e_exact = np.array([sp.energy(q_np[i], v_np[i]) for i in range(32)])
    assert np.allclose(e_leg, e_exact, atol=1e-12, rtol=1e-12)
    assert np.allclose(hess[:, 0, 0].detach().numpy(), sp.mass * sp.length**2, atol=1e-12)


def test_single_pendulum_libration_period_and_energy_conservation() -> None:
    sp = SinglePendulum(mass=1.0, length=1.0, gravity=9.81)
    q0_val = 2.2
    t_exact = sp.libration_period(q0_val)
    assert t_exact > sp.small_angle_period

    q0 = np.array([q0_val], dtype=np.float64)
    v0 = np.array([0.0], dtype=np.float64)
    n_steps = 400
    res_p = rk4_integrate(sp, q0, v0, dt=t_exact / n_steps, n_steps=n_steps)
    assert np.allclose(res_p.q[-1], q0, atol=1e-7)
    assert np.allclose(res_p.qdot[-1], v0, atol=1e-7)

    res_long = rk4_integrate(sp, q0, v0, dt=0.005, n_steps=10000)
    assert res_long.max_rel_energy_drift < 1e-8


def test_double_pendulum_geometry_and_mass_matrix_spd() -> None:
    dp = DoublePendulum(m1=1.2, m2=0.7, l1=1.1, l2=0.9, gravity=9.81)
    rng = np.random.default_rng(2)
    for _ in range(50):
        q = rng.uniform(-math.pi, math.pi, size=2)
        p1, p2 = dp.cartesian_positions(q)
        assert math.isclose(float(np.linalg.norm(p1)), dp.l1, rel_tol=1e-12)
        assert math.isclose(float(np.linalg.norm(p2 - p1)), dp.l2, rel_tol=1e-12)

        m = dp.mass_matrix(q)
        assert np.allclose(m, m.T, atol=1e-14)
        eigs = np.linalg.eigvalsh(m)
        assert np.all(eigs > 0.0)


@pytest.mark.parametrize("damping_mode", ["tikhonov_normal", "diagonal"])
def test_double_pendulum_analytical_vs_autograd_euler_lagrange(damping_mode: str) -> None:
    torch.set_num_threads(1)
    dp = DoublePendulum(m1=1.2, m2=0.8, l1=1.1, l2=0.9, gravity=9.81)
    rng = np.random.default_rng(3)
    q_np = rng.uniform(-math.pi, math.pi, size=(32, 2))
    v_np = rng.uniform(-3.0, 3.0, size=(32, 2))
    a_exact = np.array([dp.acceleration(q_np[i], v_np[i]) for i in range(32)])

    q_t = torch.tensor(q_np, dtype=torch.float64, requires_grad=True)
    v_t = torch.tensor(v_np, dtype=torch.float64, requires_grad=True)
    a_auto, grad_v, hess = euler_lagrange_acceleration(
        dp.lagrangian_torch,
        q_t,
        v_t,
        damping=1e-12,
        damping_mode=damping_mode,  # type: ignore[arg-type]
        create_graph=False,
    )
    assert np.allclose(a_auto.detach().numpy(), a_exact, atol=1e-9, rtol=1e-9)

    for i in range(32):
        assert np.allclose(hess[i].detach().numpy(), dp.mass_matrix(q_np[i]), atol=1e-12)

    lag = dp.lagrangian_torch(q_t, v_t).detach().numpy()
    e_leg = (v_t * grad_v).sum(dim=-1).detach().numpy() - lag
    e_exact = np.array([dp.energy(q_np[i], v_np[i]) for i in range(32)])
    assert np.allclose(e_leg, e_exact, atol=1e-12, rtol=1e-12)


def test_double_pendulum_long_horizon_energy_and_lyapunov_chaos() -> None:
    sp = SinglePendulum(mass=1.0, length=1.0, gravity=9.81)
    dp = DoublePendulum(m1=1.0, m2=1.0, l1=1.0, l2=1.0, gravity=9.81)

    traj = rk4_integrate(
        dp,
        q0=np.array([2.2, 2.2]),
        qdot0=np.array([0.0, 0.0]),
        dt=0.005,
        n_steps=10000,  # T = 50 s
    )
    assert traj.max_rel_energy_drift < 1e-4

    # Sensitive dependence on initial conditions (twin trajectories eps=1e-8 apart).
    s_div = twin_trajectory_divergence(
        sp, np.array([2.2]), np.array([0.0]), dt=0.005, n_steps=3000, eps=1e-8
    )
    d_div = twin_trajectory_divergence(
        dp, np.array([2.2, 2.2]), np.array([0.0, 0.0]), dt=0.005, n_steps=3000, eps=1e-8
    )
    assert d_div.growth_factor > 1e6
    assert d_div.growth_factor > 1e4 * s_div.growth_factor

    # Positive finite-time maximal Lyapunov exponent for chaotic double pendulum.
    s_lyap = benettin_lyapunov_exponent(
        sp, np.array([2.2]), np.array([0.0]), dt=0.005, steps_per_renorm=20, n_renorms=250
    )
    d_lyap = benettin_lyapunov_exponent(
        dp, np.array([2.2, 2.2]), np.array([0.0, 0.0]), dt=0.005, steps_per_renorm=20, n_renorms=250
    )
    assert d_lyap.exponent > 0.5
    assert d_lyap.exponent > s_lyap.exponent + 0.5


def test_lnn_energy_conservation_law_periodicity_and_damping_guard() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    lnn = LagrangianNN(dof=2, hidden_dim=32, n_hidden=2, periodic_q=True, damping=1e-6)
    mlp = BaselineAccelerationNN(dof=2, hidden_dim=32, n_hidden=2, periodic_q=True)

    # Parameter matching within 2% for dof=2 (exact for dof=1).
    p_lnn = sum(p.numel() for p in lnn.parameters())
    p_mlp = sum(p.numel() for p in mlp.parameters())
    assert abs(p_lnn - p_mlp) / p_mlp < 0.03
    assert sum(p.numel() for p in LagrangianNN(dof=1, hidden_dim=32).parameters()) == sum(
        p.numel() for p in BaselineAccelerationNN(dof=1, hidden_dim=32).parameters()
    )

    q = torch.randn(16, 2)
    v = torch.randn(16, 2)

    # 2*pi periodicity in generalized angles.
    q_shift = q + 2.0 * math.pi
    assert torch.allclose(lnn.lagrangian(q, v), lnn.lagrangian(q_shift, v), atol=1e-5)
    assert torch.allclose(
        lnn.acceleration(q, v, create_graph=False),
        lnn.acceleration(q_shift, v, create_graph=False),
        atol=1e-4,
    )

    # Autonomous Euler-Lagrange flow conserves learned Legendre energy: dE_theta/dt ~ 0.
    lnn64 = LagrangianNN(dof=2, hidden_dim=32, n_hidden=2, periodic_q=True, damping=1e-10).double()
    de_dt = lnn64.energy_time_derivative(q.double(), v.double())
    assert torch.max(torch.abs(de_dt)).item() < 1e-4

    # Tikhonov damping guard prevents LinAlgError / NaNs even on a singular Hessian (H = 0).
    def zero_lagrangian(q_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        del v_in
        return 0.0 * q_in.sum(dim=-1)

    qdd, _, hess = euler_lagrange_acceleration(
        zero_lagrangian, q, v, damping=1e-5, damping_mode="tikhonov_normal", create_graph=False
    )
    assert torch.all(hess == 0.0)
    assert torch.all(torch.isfinite(qdd))
    assert torch.allclose(qdd, torch.zeros_like(qdd), atol=1e-7)


@pytest.mark.parametrize(
    ("noise_std", "check_true_drift"),
    [
        (0.0, False),
        (0.1, True),
    ],
)
def test_lnn_vs_baseline_mlp_double_pendulum(noise_std: float, check_true_drift: bool) -> None:
    dp = DoublePendulum(m1=1.0, m2=1.0, l1=1.0, l2=1.0, gravity=1.0)
    ds = build_acceleration_dataset(
        dp,
        n_train=1500,
        n_val=400,
        n_test_trajs=5,
        q_range=math.pi,
        qdot_range=2.0,
        test_q_range=1.8,
        test_qdot_range=0.5,
        noise_std=noise_std,
        seed=23,
    )
    _, mlp_ev = train_and_evaluate_model(
        "baseline_mlp",
        dp,
        ds,
        hidden_dim=64,
        n_hidden=2,
        epochs=180,
        batch_size=256,
        lr=5e-3,
        rollout_dt=0.02,
        rollout_steps=400,
        seed=7,
    )
    _, lnn_ev = train_and_evaluate_model(
        "lnn",
        dp,
        ds,
        hidden_dim=64,
        n_hidden=2,
        epochs=180,
        batch_size=256,
        lr=5e-3,
        damping=1e-6,
        rollout_dt=0.02,
        rollout_steps=400,
        seed=7,
    )

    assert math.isfinite(lnn_ev.rollout_state_mse)
    assert lnn_ev.max_learned_energy_drift is not None
    assert lnn_ev.max_learned_energy_drift < 1e-3
    assert lnn_ev.val_accel_mse < mlp_ev.val_accel_mse
    assert lnn_ev.rollout_state_mse < mlp_ev.rollout_state_mse
    if check_true_drift:
        assert lnn_ev.max_true_energy_drift < mlp_ev.max_true_energy_drift


def test_run_benchmark_format_and_honest_labeling() -> None:
    report = run_benchmark()
    assert isinstance(report, str) and len(report) > 200
    for line in report.splitlines():
        if line.startswith("#"):
            assert line.startswith("### "), f"Unexpected heading level: {line!r}"
    assert "CPU" in report
    assert "numerical/SciML simulation" in report
    for token in ("single_pendulum", "double_pendulum", "baseline_mlp", "lnn", "λ_max", "ΔE_θ"):
        assert token in report
