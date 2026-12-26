"""Tests for continuous-time O(1)-memory Adjoint Sensitivity Method and Neural ODEs."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from physics_sciml_lab.neural_ode_adjoint import (
    AdjointODEFunc,
    CubicSpiralTrueFunc,
    DiscreteGRUModel,
    DiscreteResidualMLP,
    LotkaVolterraTrueFunc,
    MLPODEFunc,
    NeuralODE,
    odeint_adjoint,
    rk4_solve,
    run_benchmark,
    run_lotka_volterra_benchmark,
    run_memory_scaling_benchmark,
    run_spiral_benchmark,
    verify_gradient_parity,
)


def test_input_validation() -> None:
    func = CubicSpiralTrueFunc()
    z0 = torch.tensor([1.0, 0.0], dtype=torch.float32)

    with pytest.raises(ValueError, match="at least 2"):
        rk4_solve(func, z0, torch.tensor([0.0]))
    with pytest.raises(ValueError, match="strictly increasing"):
        rk4_solve(func, z0, torch.tensor([0.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="substeps"):
        odeint_adjoint(func, z0, torch.tensor([0.0, 1.0]), substeps=0)
    with pytest.raises(TypeError, match="nn.Module"):
        odeint_adjoint(lambda t, z: z, z0, torch.tensor([0.0, 1.0]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        LotkaVolterraTrueFunc(alpha=-1.0)


def test_adjoint_forward_matches_rk4_exact() -> None:
    torch.manual_seed(0)
    func = MLPODEFunc(state_dim=2, hidden_dim=16, n_hidden=2)
    z0 = torch.tensor([[1.2, -0.5], [0.3, 0.8]], dtype=torch.float64)
    func.double()
    t = torch.linspace(0.0, 1.5, 11, dtype=torch.float64)

    with torch.no_grad():
        traj_rk4 = rk4_solve(func, z0, t, substeps=4)
        traj_adj = odeint_adjoint(func, z0, t, substeps=4)
    assert torch.equal(traj_rk4, traj_adj)


@pytest.mark.parametrize("loss_mode", ["final", "multi_point"])
def test_adjoint_gradient_parity_vs_autograd_and_fd(loss_mode: str) -> None:
    torch.set_num_threads(1)
    results = verify_gradient_parity(
        loss_mode=loss_mode,  # type: ignore[arg-type]
        t_span=(0.0, 1.2),
        n_obs=7,
        substeps=8,
        fd_eps=1e-6,
        seed=123,
    )
    assert len(results) == 2
    by_ref = {r.reference: r for r in results}

    auto = by_ref["autograd_rk4"]
    assert auto.param_max_rel_err < 1e-4, f"{loss_mode}: {auto}"
    assert auto.param_cos_sim > 1.0 - 1e-9, f"{loss_mode}: {auto}"
    assert auto.z0_max_rel_err < 1e-4, f"{loss_mode}: {auto}"
    assert auto.z0_cos_sim > 1.0 - 1e-9, f"{loss_mode}: {auto}"
    assert auto.max_state_recon_err < 1e-6, f"{loss_mode}: {auto}"

    fd = by_ref["central_fd"]
    assert fd.param_max_rel_err < 1e-4, f"{loss_mode}: {fd}"
    assert fd.param_cos_sim > 1.0 - 1e-9, f"{loss_mode}: {fd}"
    assert fd.z0_max_rel_err < 1e-4, f"{loss_mode}: {fd}"
    assert fd.z0_cos_sim > 1.0 - 1e-9, f"{loss_mode}: {fd}"


def test_linear_ode_closed_form_adjoint_and_t0_jump() -> None:
    class LinearFunc(nn.Module):
        def __init__(self, mat: torch.Tensor) -> None:
            super().__init__()
            self.A = nn.Parameter(mat.clone())

        def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            del t
            return z @ self.A.t()

    A = torch.tensor([[-0.2, 1.1], [-0.8, 0.1]], dtype=torch.float64)
    T = 1.0
    t = torch.tensor([0.0, 0.5, T], dtype=torch.float64)
    z0 = torch.tensor([1.5, -0.7], dtype=torch.float64, requires_grad=True)
    w0 = torch.tensor([0.3, -0.9], dtype=torch.float64)
    wT = torch.tensor([1.2, 0.4], dtype=torch.float64)

    func = LinearFunc(A)
    traj = odeint_adjoint(func, z0, t, substeps=16)
    loss = torch.dot(w0, traj[0]) + torch.dot(wT, traj[-1])
    loss.backward()

    # Exact sensitivity: dL/dz0 = w0 + expm(A^T * T) @ wT.
    expected_gz0 = w0 + torch.matrix_exp(A.t() * T) @ wT
    assert z0.grad is not None
    assert torch.allclose(z0.grad, expected_gz0, atol=1e-8, rtol=1e-7)


def test_adjoint_handles_unused_parameters() -> None:
    class PartialFunc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.used = nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
            self.unused = nn.Parameter(torch.tensor(2.0, dtype=torch.float64))

        def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            del t
            return -self.used * z

    func = PartialFunc()
    z0 = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([0.0, 0.5], dtype=torch.float64)
    traj = AdjointODEFunc.apply(func, z0, t, 8, func.used, func.unused)
    loss = traj[-1].sum()  # type: ignore[index]
    loss.backward()

    assert func.used.grad is not None and torch.isfinite(func.used.grad)
    assert func.unused.grad is not None
    assert float(func.unused.grad.item()) == 0.0
    # d/dz0 sum(exp(-a*T) z0) = exp(-a*T) * 1.
    expected_gz0 = torch.full_like(z0, math.exp(-0.5 * 0.5))
    assert z0.grad is not None
    assert torch.allclose(z0.grad, expected_gz0, atol=1e-8, rtol=1e-7)


def test_o1_vs_on_activation_graph_memory_scaling() -> None:
    torch.set_num_threads(1)
    rows = run_memory_scaling_benchmark(step_counts=(16, 64, 256), batch_size=8, hidden_dim=16)
    rk4_rows = [r for r in rows if r.method == "autograd_rk4"]
    adj_rows = [r for r in rows if r.method == "adjoint_rk4"]

    # Adjoint autograd graph nodes and saved-tensor footprint are strictly O(1).
    assert len({r.autograd_nodes for r in adj_rows}) == 1
    assert len({r.saved_tensors for r in adj_rows}) == 1
    assert len({r.saved_bytes for r in adj_rows}) == 1

    # Direct RK4 autograd scales monotonically (linearly) with N_steps.
    assert rk4_rows[0].autograd_nodes < rk4_rows[1].autograd_nodes < rk4_rows[2].autograd_nodes
    assert rk4_rows[0].saved_tensors < rk4_rows[1].saved_tensors < rk4_rows[2].saved_tensors
    assert rk4_rows[0].saved_bytes < rk4_rows[1].saved_bytes < rk4_rows[2].saved_bytes

    ratio_nodes = rk4_rows[2].autograd_nodes / rk4_rows[0].autograd_nodes
    ratio_bytes = rk4_rows[2].saved_bytes / rk4_rows[0].saved_bytes
    assert ratio_nodes > 12.0  # 256/16 = 16x asymptotic linear growth
    assert ratio_bytes > 12.0


def test_lotka_volterra_invariant_conservation() -> None:
    lv = LotkaVolterraTrueFunc(alpha=1.5, beta=1.0, gamma=3.0, delta=1.0)
    z0 = torch.tensor([1.0, 1.0], dtype=torch.float64)
    t = torch.linspace(0.0, 15.0, 151, dtype=torch.float64)
    with torch.no_grad():
        traj = rk4_solve(lv, z0, t, substeps=16)

    assert float(traj.min().item()) > 0.0
    v_vals = lv.invariant(traj)
    max_drift = float(np.max(np.abs(v_vals - v_vals[0])))
    assert max_drift < 1e-6

    with pytest.raises(ValueError, match="strictly positive"):
        lv.invariant(np.array([[-0.1, 1.0]]))


def test_neural_ode_wrapper_and_baselines_shapes() -> None:
    z0 = torch.tensor([1.0, 0.5], dtype=torch.float32)
    t = torch.linspace(0.0, 0.5, 6, dtype=torch.float32)

    node = NeuralODE(MLPODEFunc(state_dim=2, hidden_dim=16, n_hidden=1))
    assert node(z0, t, method="adjoint").shape == (6, 2)
    assert node(z0, t, method="rk4").shape == (6, 2)
    with pytest.raises(ValueError, match="Unknown method"):
        node(z0, t, method="euler")  # type: ignore[arg-type]

    mlp = DiscreteResidualMLP(state_dim=2, hidden_dim=16, n_hidden=1)
    assert mlp(z0, 6).shape == (6, 2)

    gru = DiscreteGRUModel(state_dim=2, hidden_dim=16)
    assert gru(z0, 6).shape == (6, 2)
    assert gru(z0.unsqueeze(0).repeat(4, 1), 6).shape == (6, 4, 2)


def test_spiral_and_lotka_volterra_training_convergence() -> None:
    torch.set_num_threads(1)
    spiral_res = run_spiral_benchmark(train_steps=500, lr=2e-2, seed=7)
    s_by_name = {r.model_name: r for r in spiral_res}
    adj_sp = s_by_name["neural_ode_adjoint"]
    mlp_sp = s_by_name["discrete_mlp"]
    assert adj_sp.final_train_loss < mlp_sp.final_train_loss
    assert adj_sp.train_mse < 0.05
    assert adj_sp.train_mse < mlp_sp.train_mse
    assert math.isfinite(adj_sp.extrap_mse) and adj_sp.extrap_mse < 1.0

    lv_res = run_lotka_volterra_benchmark(train_steps=250, lr=3e-2, seed=1)
    l_by_name = {r.model_name: r for r in lv_res}
    adj_lv = l_by_name["neural_ode_adjoint"]
    mlp_lv = l_by_name["discrete_mlp"]
    assert adj_lv.train_mse < 1e-2
    assert adj_lv.extrap_mse < 1e-2
    assert adj_lv.extrap_mse < mlp_lv.extrap_mse
    assert adj_lv.min_state_value > 0.0
    assert adj_lv.max_invariant_drift is not None and adj_lv.max_invariant_drift < 0.2
    assert (
        mlp_lv.max_invariant_drift is not None
        and adj_lv.max_invariant_drift < mlp_lv.max_invariant_drift
    )
    assert adj_lv.gt_max_invariant_drift is not None and adj_lv.gt_max_invariant_drift < 1e-4


def test_run_benchmark_formatting() -> None:
    report = run_benchmark()
    assert "CPU SciML" in report
    assert "### Adjoint Gradient Parity" in report
    assert "### Activation-Graph Memory Scaling" in report
    assert "### Damped Cubic Spiral Oscillator" in report
    assert "### Lotka-Volterra Predator-Prey Dynamics" in report
    for line in report.splitlines():
        if line.startswith("#"):
            assert line.startswith("### "), f"Expected only '### ' headings, got: {line!r}"
