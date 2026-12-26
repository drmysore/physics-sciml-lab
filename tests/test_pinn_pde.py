"""Tests for 1D Poisson, Heat, and viscous Burgers PINN solvers."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from physics_sciml_lab.pinn_pde import (
    PINNMLP,
    autograd_derivative,
    burgers_cole_hopf_solution,
    compare_poisson_hard_vs_soft,
    heat_exact_solution,
    poisson_exact_solution,
    poisson_forcing,
    relative_l2_error,
    run_benchmark,
    solve_burgers_pinn,
    solve_burgers_spectral,
    solve_heat_crank_nicolson,
    solve_heat_pinn,
    solve_poisson_pinn,
    sweep_poisson_collocation,
)


def test_relative_l2_error_and_autograd_second_derivative() -> None:
    a = np.array([1.0, 2.0, 3.0])
    assert relative_l2_error(a, a) == pytest.approx(0.0)
    assert relative_l2_error(np.array([1.0, 0.0]), np.array([0.0, 0.0])) == pytest.approx(1.0)

    x = torch.linspace(0.0, 1.0, 32, dtype=torch.float64).unsqueeze(1).requires_grad_(True)
    y = torch.sin(2.0 * math.pi * x)
    dy = autograd_derivative(y, x)
    d2y = autograd_derivative(dy, x)
    expected = -(2.0 * math.pi) ** 2 * y
    assert torch.allclose(d2y, expected, atol=1e-12, rtol=1e-12)


def test_pinn_mlp_validation_and_normalization() -> None:
    with pytest.raises(ValueError):
        PINNMLP(bounds=[(1.0, 0.0)])

    model = PINNMLP(bounds=[(2.0, 4.0)], hidden_dims=(8,), dtype=torch.float64)
    coords = torch.tensor([[2.0], [3.0], [4.0]], dtype=torch.float64)
    out = model(coords)
    assert out.shape == (3, 1)
    assert torch.isfinite(out).all()


def test_poisson_forcing_matches_central_difference() -> None:
    x = np.linspace(0.05, 0.95, 50)
    h = 1e-5
    u_plus = poisson_exact_solution(x + h)
    u_mid = poisson_exact_solution(x)
    u_minus = poisson_exact_solution(x - h)
    neg_uxx_fd = -(u_plus - 2.0 * u_mid + u_minus) / (h * h)
    f_exact = poisson_forcing(x)
    assert np.allclose(neg_uxx_fd, f_exact, rtol=1e-4, atol=1e-4)


def test_poisson_hard_vs_soft_bc_comparison() -> None:
    res = compare_poisson_hard_vs_soft(
        n_collocation=48,
        bc_weight=50.0,
        hidden_dims=(24, 24),
        adam_steps=200,
        lbfgs_steps=150,
        seed=7,
    )
    hard = res["hard"]
    soft = res["soft"]

    assert hard.bc_err < 1e-13
    assert hard.rel_l2 < 5e-3
    assert soft.rel_l2 < 2e-2
    assert hard.bc_err < soft.bc_err


def test_poisson_inhomogeneous_hard_bc() -> None:
    res = solve_poisson_pinn(
        n_collocation=48,
        mode="hard",
        hidden_dims=(24, 24),
        adam_steps=200,
        lbfgs_steps=150,
        seed=11,
        g0=0.5,
        g1=-0.3,
    )
    assert res.bc_err < 1e-13
    assert res.rel_l2 < 5e-3


def test_poisson_collocation_sweep_and_validation() -> None:
    entries = sweep_poisson_collocation(
        n_values=(4, 16, 48),
        mode="hard",
        hidden_dims=(24, 24),
        adam_steps=150,
        lbfgs_steps=150,
        seed=3,
    )
    assert [e.n_collocation for e in entries] == [4, 16, 48]
    assert entries[-1].rel_l2 < entries[0].rel_l2
    assert entries[-1].rel_l2 < 5e-3

    with pytest.raises(ValueError):
        solve_poisson_pinn(mode="invalid")
    with pytest.raises(ValueError):
        solve_poisson_pinn(sampling="invalid")
    with pytest.raises(ValueError):
        solve_poisson_pinn(n_collocation=0)


def test_heat_crank_nicolson_accuracy_and_second_order_convergence() -> None:
    coarse = solve_heat_crank_nicolson(nx=26, nt=40, alpha=0.1, t_final=0.5)
    fine = solve_heat_crank_nicolson(nx=51, nt=80, alpha=0.1, t_final=0.5)

    assert fine.rel_l2 < coarse.rel_l2 / 3.5
    assert fine.rel_l2 < 1e-3

    # Exact Fourier energy must decay monotonically over time.
    norms = np.linalg.norm(fine.u_exact, axis=1)
    assert np.all(np.diff(norms) < 0.0)


def test_heat_pinn_matches_exact_and_crank_nicolson() -> None:
    pinn = solve_heat_pinn(
        n_collocation=250,
        enforce_bc="hard",
        alpha=0.1,
        t_final=0.5,
        hidden_dims=(24, 24, 24),
        adam_steps=250,
        lbfgs_steps=150,
        seed=17,
        eval_nx=51,
        eval_nt=41,
    )
    cn = solve_heat_crank_nicolson(nx=51, nt=40, alpha=0.1, t_final=0.5)

    assert pinn.ic_err < 1e-13
    assert pinn.bc_err < 1e-13
    assert pinn.rel_l2 < 1e-2
    assert relative_l2_error(pinn.u_pred, cn.u_num) < 1e-2

    x = np.linspace(0.0, 1.0, 21)
    u0 = heat_exact_solution(x, np.array(0.0))
    assert np.allclose(u0, np.sin(np.pi * x) + 0.5 * np.sin(2.0 * np.pi * x))


def test_burgers_spectral_matches_cole_hopf_exact() -> None:
    nu = 0.05
    t_final = 0.4
    ref = solve_burgers_spectral(nx=128, nt=400, nu=nu, t_final=t_final)
    exact_final = burgers_cole_hopf_solution(ref.x_grid, t=t_final, nu=nu, n_modes=128)
    assert relative_l2_error(ref.u_ref[-1], exact_final) < 1e-10

    with pytest.raises(ValueError, match="ill-conditioned"):
        burgers_cole_hopf_solution(np.array([0.0]), t=0.5, nu=0.01 / math.pi)


def test_burgers_pinn_matches_spectral_reference() -> None:
    res = solve_burgers_pinn(
        n_collocation=600,
        nu=0.01 / math.pi,
        t_final=0.4,
        enforce_bc="hard",
        hidden_dims=(32, 32, 32),
        adam_steps=350,
        lbfgs_steps=200,
        seed=42,
        eval_nx=65,
        eval_nt=26,
        ref_nx=128,
        ref_nt=200,
    )
    assert res.ic_err < 1e-13
    assert res.bc_err < 1e-13
    assert np.max(np.abs(res.u_pred)) <= 1.05
    assert res.rel_l2 < 5e-2


def test_run_benchmark_format_and_content() -> None:
    report = run_benchmark()
    lines = report.splitlines()
    headings = [line for line in lines if line.startswith("#")]
    assert len(headings) >= 4
    assert all(h.startswith("### ") for h in headings)
    assert "CPU SciML" in report
    assert "Hard-BC" in report
    assert "Soft-BC" in report
    assert "N_c" in report
    assert "Crank-Nicolson" in report
    assert "Burgers" in report
