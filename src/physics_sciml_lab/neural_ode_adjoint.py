"""Continuous-time O(1)-memory Adjoint Sensitivity Method for Neural ODEs (CPU SciML).

This module implements:
1. Custom `torch.autograd.Function` (`AdjointODEFunc`) following Chen et al.
   (NeurIPS 2018), performing fixed-step RK4 backward integration of the
   augmented state `[z, a, dL/dtheta]` with per-stage `retain_graph=False` so
   autograd activation-graph memory is O(1) in the number of integration steps.
   Supports both final-time and multi-time-point observation losses.
2. Direct differentiable fixed-step RK4 solver (`rk4_solve`, O(N_steps) memory)
   for exact gradient-parity and activation-graph scaling comparisons.
3. Gradient-parity verification (`verify_gradient_parity`) comparing
   `AdjointODEFunc` against direct backprop-through-RK4 and central finite
   differences (max relative error and cosine similarity).
4. Training and held-out extrapolation benchmarks on:
   (a) Damped cubic spiral oscillator, and
   (b) Lotka-Volterra predator-prey dynamics (including conserved invariant
       `V(x, y) = delta*x - gamma*ln(x) + beta*y - alpha*ln(y)` drift),
   comparing Neural ODE (adjoint) against parameter-matched discrete RNN (GRU)
   and discrete residual MLP baselines.
5. `run_benchmark() -> str` producing a concise single-threaded CPU Markdown
   report using `### ` headings only.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
import torch
from torch import nn

LossMode = Literal["final", "multi_point"]


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GradientParityResult:
    """Gradient parity metrics between two differentiation methods."""

    loss_mode: str
    reference: str
    candidate: str
    param_max_rel_err: float
    param_max_abs_err: float
    param_cos_sim: float
    z0_max_rel_err: float
    z0_max_abs_err: float
    z0_cos_sim: float
    max_state_recon_err: float


@dataclass(frozen=True)
class MemoryScalingRow:
    """Autograd graph size and timing at a given integration step count."""

    method: str
    n_steps: int
    autograd_nodes: int
    saved_tensors: int
    saved_bytes: int
    fwd_bwd_ms: float


@dataclass(frozen=True)
class DynamicsEvalResult:
    """Training and held-out extrapolation metrics for a dynamics model."""

    system: str
    model_name: str
    param_count: int
    final_train_loss: float
    train_mse: float
    extrap_mse: float
    train_time_s: float
    max_invariant_drift: float | None
    mean_invariant_drift: float | None
    gt_max_invariant_drift: float | None
    min_state_value: float


# ---------------------------------------------------------------------------
# Fixed-step RK4 integrators and O(1)-memory Adjoint Sensitivity Method
# ---------------------------------------------------------------------------


def _rk4_step(
    func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    t: torch.Tensor,
    z: torch.Tensor,
    dt: torch.Tensor,
) -> torch.Tensor:
    """Single classical 4th-order Runge-Kutta step."""
    half_dt = 0.5 * dt
    k1 = func(t, z)
    k2 = func(t + half_dt, z + half_dt * k1)
    k3 = func(t + half_dt, z + half_dt * k2)
    k4 = func(t + dt, z + dt * k3)
    return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _validate_time_grid(t: torch.Tensor, substeps: int) -> None:
    if t.ndim != 1 or t.numel() < 2:
        raise ValueError("t must be a 1D tensor with at least 2 time points")
    if substeps < 1:
        raise ValueError("substeps must be >= 1")
    diffs = t[1:] - t[:-1]
    if not bool(torch.all(diffs > 0)):
        raise ValueError("t must be strictly increasing")


def rk4_solve(
    func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    z0: torch.Tensor,
    t: torch.Tensor,
    substeps: int = 1,
) -> torch.Tensor:
    """Fixed-step RK4 ODE solver storing full autograd graph (O(N_steps) memory).

    Returns a tensor of shape `(len(t), *z0.shape)`.
    """
    _validate_time_grid(t, substeps)
    t_eval = t.to(dtype=z0.dtype, device=z0.device)
    z = z0
    outputs = [z]
    for i in range(t_eval.numel() - 1):
        t_cur = t_eval[i]
        dt = (t_eval[i + 1] - t_cur) / float(substeps)
        for s in range(substeps):
            z = _rk4_step(func, t_cur + s * dt, z, dt)
        outputs.append(z)
    return torch.stack(outputs, dim=0)


def _augmented_rhs(
    func: nn.Module,
    t_scalar: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    params: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Evaluate `[dz/dt, da/dt, dg/dt]` via a single-stage VJP.

    Uses `retain_graph=False` so each RK4 stage immediately frees its local
    computation graph, keeping peak autograd memory O(1) in integration steps.
    """
    with torch.enable_grad():
        z_req = z.detach().requires_grad_(True)
        t_req = t_scalar.detach()
        f_val = func(t_req, z_req)
        vjp_inputs = (z_req,) + params
        grads = torch.autograd.grad(
            outputs=f_val,
            inputs=vjp_inputs,
            grad_outputs=-a.detach(),
            allow_unused=True,
            retain_graph=False,
        )
    dz = f_val.detach()
    da = grads[0].detach() if grads[0] is not None else torch.zeros_like(z)
    dtheta = [
        g.detach() if g is not None else torch.zeros_like(p)
        for g, p in zip(grads[1:], params)
    ]
    return dz, da, dtheta


def _rk4_augmented_backward_interval(
    func: nn.Module,
    z: torch.Tensor,
    a: torch.Tensor,
    g_params: list[torch.Tensor],
    t_hi: torch.Tensor,
    t_lo: torch.Tensor,
    substeps: int,
    params: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Integrate augmented state `[z, a, dL/dtheta]` backward over `[t_hi, t_lo]`."""
    dt = (t_lo - t_hi) / float(substeps)  # Negative step size.
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0

    for s in range(substeps):
        t_cur = t_hi + s * dt

        k1_z, k1_a, k1_p = _augmented_rhs(func, t_cur, z, a, params)

        z2 = z + half_dt * k1_z
        a2 = a + half_dt * k1_a
        k2_z, k2_a, k2_p = _augmented_rhs(func, t_cur + half_dt, z2, a2, params)

        z3 = z + half_dt * k2_z
        a3 = a + half_dt * k2_a
        k3_z, k3_a, k3_p = _augmented_rhs(func, t_cur + half_dt, z3, a3, params)

        z4 = z + dt * k3_z
        a4 = a + dt * k3_a
        k4_z, k4_a, k4_p = _augmented_rhs(func, t_cur + dt, z4, a4, params)

        z = z + sixth_dt * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
        a = a + sixth_dt * (k1_a + 2.0 * k2_a + 2.0 * k3_a + k4_a)
        for j in range(len(g_params)):
            g_params[j] = g_params[j] + sixth_dt * (
                k1_p[j] + 2.0 * k2_p[j] + 2.0 * k3_p[j] + k4_p[j]
            )

    return z, a, g_params


class AdjointODEFunc(torch.autograd.Function):
    """Continuous-time O(1)-memory Adjoint Sensitivity Method (Chen et al., 2018).

    Forward integrates `dz/dt = func(t, z)` under `torch.no_grad()` with
    fixed-step RK4 and saves only the terminal state `z(t_{K-1})`, the time
    grid `t`, and the parameter tensors (no intermediate states or graphs).

    Backward integrates the augmented state `[z, a, dL/dtheta]` backward from
    `t_{K-1}` to `t_0` with fixed-step RK4, adding direct loss-gradient jumps
    `dL/dz(t_i)` at every observation time point `t_i`.

    Note: gradients are computed for `z0` and `func.parameters()`; `t` is
    treated as fixed evaluation times (returns `None`).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        func: nn.Module,
        z0: torch.Tensor,
        t: torch.Tensor,
        substeps: int,
        *flat_params: torch.Tensor,
    ) -> torch.Tensor:
        _validate_time_grid(t, substeps)
        t_eval = t.detach().to(dtype=z0.dtype, device=z0.device)

        with torch.no_grad():
            z_traj = rk4_solve(func, z0.detach(), t_eval, substeps=substeps)

        # Clone terminal state so backward ctx does not retain full z_traj storage.
        z_end = z_traj[-1].detach().clone()
        ctx.func = func  # type: ignore[attr-defined]
        ctx.substeps = int(substeps)  # type: ignore[attr-defined]
        ctx.n_params = len(flat_params)  # type: ignore[attr-defined]
        ctx.save_for_backward(z_end, t_eval, *flat_params)
        return z_traj

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        func: nn.Module = ctx.func  # type: ignore[attr-defined]
        substeps: int = ctx.substeps  # type: ignore[attr-defined]
        n_params: int = ctx.n_params  # type: ignore[attr-defined]
        saved = ctx.saved_tensors
        z_end = saved[0]
        t_eval = saved[1]
        params = saved[2:]

        if n_params != len(params):
            raise RuntimeError("Saved parameter count mismatch in AdjointODEFunc")

        z = z_end.detach().clone()
        a = grad_output[-1].detach().clone()
        g_params = [torch.zeros_like(p) for p in params]

        for i in range(t_eval.numel() - 1, 0, -1):
            z, a, g_params = _rk4_augmented_backward_interval(
                func=func,
                z=z,
                a=a,
                g_params=g_params,
                t_hi=t_eval[i],
                t_lo=t_eval[i - 1],
                substeps=substeps,
                params=params,
            )
            # Jump condition for multi-time-point observation losses.
            a = a + grad_output[i - 1].detach()

        return (None, a, None, None, *g_params)


def odeint_adjoint(
    func: nn.Module,
    z0: torch.Tensor,
    t: torch.Tensor,
    substeps: int = 1,
) -> torch.Tensor:
    """Solve `dz/dt = func(t, z)` using `AdjointODEFunc` (O(1) graph memory)."""
    if not isinstance(func, nn.Module):
        raise TypeError("func must be a torch.nn.Module")
    params = tuple(func.parameters())
    return AdjointODEFunc.apply(func, z0, t, int(substeps), *params)  # type: ignore[return-value]


class NeuralODE(nn.Module):
    """Neural ODE wrapper supporting adjoint (O(1)) and direct RK4 (O(N)) modes."""

    def __init__(self, func: nn.Module) -> None:
        super().__init__()
        self.func = func

    def forward(
        self,
        z0: torch.Tensor,
        t: torch.Tensor,
        method: Literal["adjoint", "rk4"] = "adjoint",
        substeps: int = 1,
    ) -> torch.Tensor:
        if method == "adjoint":
            return odeint_adjoint(self.func, z0, t, substeps=substeps)
        if method == "rk4":
            return rk4_solve(self.func, z0, t, substeps=substeps)
        raise ValueError(f"Unknown method: {method!r}")


# ---------------------------------------------------------------------------
# Dynamical systems & neural architectures
# ---------------------------------------------------------------------------


class CubicSpiralTrueFunc(nn.Module):
    """Damped cubic spiral oscillator (Chen et al., 2018):

    dx/dt = -0.1 * x^3 + 2.0 * y^3
    dy/dt = -2.0 * x^3 - 0.1 * y^3
    """

    def __init__(self, damping: float = 0.1, coupling: float = 2.0) -> None:
        super().__init__()
        self.damping = float(damping)
        self.coupling = float(coupling)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        del t
        z3 = z * z * z
        x3 = z3[..., 0:1]
        y3 = z3[..., 1:2]
        dx = -self.damping * x3 + self.coupling * y3
        dy = -self.coupling * x3 - self.damping * y3
        return torch.cat([dx, dy], dim=-1)


class LotkaVolterraTrueFunc(nn.Module):
    """Lotka-Volterra predator-prey dynamics:

    dx/dt = alpha * x - beta * x * y
    dy/dt = delta * x * y - gamma * y

    Conserves V(x, y) = delta * x - gamma * ln(x) + beta * y - alpha * ln(y).
    """

    def __init__(
        self,
        alpha: float = 1.5,
        beta: float = 1.0,
        gamma: float = 3.0,
        delta: float = 1.0,
    ) -> None:
        super().__init__()
        if min(alpha, beta, gamma, delta) <= 0.0:
            raise ValueError("Lotka-Volterra parameters must be positive")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.delta = float(delta)

    @property
    def equilibrium(self) -> tuple[float, float]:
        return (self.gamma / self.delta, self.alpha / self.beta)

    def invariant(self, z: torch.Tensor | np.ndarray) -> np.ndarray:
        """Compute conserved Lotka-Volterra Hamiltonian-like invariant V(x, y)."""
        arr = z.detach().cpu().numpy() if isinstance(z, torch.Tensor) else np.asarray(z)
        x = np.asarray(arr[..., 0], dtype=np.float64)
        y = np.asarray(arr[..., 1], dtype=np.float64)
        if np.any(x <= 0.0) or np.any(y <= 0.0):
            raise ValueError("Lotka-Volterra invariant requires strictly positive states")
        return (
            self.delta * x
            - self.gamma * np.log(x)
            + self.beta * y
            - self.alpha * np.log(y)
        )

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        del t
        x = z[..., 0:1]
        y = z[..., 1:2]
        xy = x * y
        dx = self.alpha * x - self.beta * xy
        dy = self.delta * xy - self.gamma * y
        return torch.cat([dx, dy], dim=-1)


class ParameterizedSpiralTestFunc(nn.Module):
    """Smooth time-dependent learnable ODE used for strict gradient-parity checks.

    Combines a learnable linear matrix, learnable cubic term, and explicit
    time forcing `omega * sin(t)` to test both state and parameter adjoints.
    """

    def __init__(self, state_dim: int = 2, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(
            torch.randn(state_dim, state_dim, generator=gen, dtype=torch.float64) * 0.4
        )
        self.cubic = nn.Parameter(
            torch.randn(state_dim, state_dim, generator=gen, dtype=torch.float64) * 0.1
        )
        self.forcing = nn.Parameter(
            torch.randn(state_dim, generator=gen, dtype=torch.float64) * 0.25
        )
        self.bias = nn.Parameter(
            torch.randn(state_dim, generator=gen, dtype=torch.float64) * 0.1
        )

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        lin = z @ self.weight.t()
        nl = torch.tanh(z) @ self.cubic.t()
        return lin + nl + self.forcing * torch.sin(t) + self.bias


class MLPODEFunc(nn.Module):
    """Autonomous MLP vector field `f_theta(z)` for Neural ODEs."""

    def __init__(
        self,
        state_dim: int = 2,
        hidden_dim: int = 32,
        n_hidden: int = 2,
        cubic_features: bool = False,
        activation: Literal["tanh", "silu"] = "tanh",
        scale_init: float = 0.2,
    ) -> None:
        super().__init__()
        self.cubic_features = bool(cubic_features)
        act_cls: type[nn.Module] = nn.SiLU if activation == "silu" else nn.Tanh
        in_dim = state_dim * 2 if self.cubic_features else state_dim
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), act_cls()]
        for _ in range(max(0, n_hidden - 1)):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), act_cls()])
        layers.append(nn.Linear(hidden_dim, state_dim))
        self.net = nn.Sequential(*layers)

        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        final_layer = self.net[-1]
        assert isinstance(final_layer, nn.Linear)
        final_layer.weight.data.mul_(scale_init)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        del t
        if self.cubic_features:
            # Scale cubic features by 0.25 to avoid activation saturation near |z|=2.
            inp = torch.cat([z, (z * z * z) * 0.25], dim=-1)
        else:
            inp = z
        return self.net(inp)


class DiscreteResidualMLP(nn.Module):
    """Discrete-time residual MLP stepper: `z_{k+1} = z_k + g_phi(z_k)`."""

    def __init__(
        self,
        state_dim: int = 2,
        hidden_dim: int = 32,
        n_hidden: int = 2,
        cubic_features: bool = False,
        activation: Literal["tanh", "silu"] = "tanh",
        scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.step_net = MLPODEFunc(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            n_hidden=n_hidden,
            cubic_features=cubic_features,
            activation=activation,
            scale_init=scale_init,
        )

    def forward(self, z0: torch.Tensor, n_steps: int) -> torch.Tensor:
        z = z0
        out = [z]
        dummy_t = torch.zeros((), dtype=z0.dtype, device=z0.device)
        for _ in range(n_steps - 1):
            z = z + self.step_net(dummy_t, z)
            out.append(z)
        return torch.stack(out, dim=0)


class DiscreteGRUModel(nn.Module):
    """Discrete autoregressive GRU baseline operating on state increments."""

    def __init__(self, state_dim: int = 2, hidden_dim: int = 24) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.cell = nn.GRUCell(state_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, state_dim)
        nn.init.zeros_(self.head.bias)
        self.head.weight.data.mul_(0.1)

    def forward(self, z0: torch.Tensor, n_steps: int) -> torch.Tensor:
        batched = z0.ndim == 2
        z = z0 if batched else z0.unsqueeze(0)
        h = torch.zeros(z.shape[0], self.hidden_dim, dtype=z.dtype, device=z.device)
        out = [z]
        for _ in range(n_steps - 1):
            h = self.cell(z, h)
            z = z + self.head(h)
            out.append(z)
        traj = torch.stack(out, dim=0)
        return traj if batched else traj.squeeze(1)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Gradient parity and autograd memory diagnostics
# ---------------------------------------------------------------------------


def _vector_metrics(ref: torch.Tensor, cand: torch.Tensor) -> tuple[float, float, float]:
    """Return `(max_rel_err, max_abs_err, cosine_similarity)`."""
    r = ref.detach().reshape(-1).to(torch.float64)
    c = cand.detach().reshape(-1).to(torch.float64)
    diff = torch.abs(c - r)
    max_abs = float(diff.max().item())
    denom = torch.clamp(torch.abs(r), min=1e-12)
    max_rel = float((diff / denom).max().item())
    r_norm = float(torch.linalg.vector_norm(r).item())
    c_norm = float(torch.linalg.vector_norm(c).item())
    if r_norm == 0.0 and c_norm == 0.0:
        cos_sim = 1.0
    elif r_norm == 0.0 or c_norm == 0.0:
        cos_sim = 0.0
    else:
        cos_sim = float(torch.dot(r, c).item() / (r_norm * c_norm))
    return max_rel, max_abs, cos_sim


def _compute_loss(
    traj: torch.Tensor,
    target: torch.Tensor,
    loss_mode: LossMode,
) -> torch.Tensor:
    if loss_mode == "final":
        return 0.5 * torch.sum((traj[-1] - target[-1]) ** 2)
    if loss_mode == "multi_point":
        return 0.5 * torch.sum((traj - target) ** 2) / float(traj.shape[0])
    raise ValueError(f"Unknown loss_mode: {loss_mode!r}")


def _flatten_grads(
    z0_grad: torch.Tensor,
    params: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    p_grads = [
        p.grad.detach().clone().reshape(-1)
        if p.grad is not None
        else torch.zeros_like(p).reshape(-1)
        for p in params
    ]
    return z0_grad.detach().clone().reshape(-1), torch.cat(p_grads, dim=0)


def verify_gradient_parity(
    loss_mode: LossMode = "multi_point",
    t_span: tuple[float, float] = (0.0, 1.2),
    n_obs: int = 7,
    substeps: int = 8,
    fd_eps: float = 1e-6,
    seed: int = 123,
) -> list[GradientParityResult]:
    """Compare `AdjointODEFunc` gradients vs direct RK4 autograd and central FD.

    Runs in `float64` so discretization mismatch vs exact central finite
    differences is cleanly isolated.
    """
    torch.manual_seed(seed)
    t = torch.linspace(t_span[0], t_span[1], n_obs, dtype=torch.float64)
    z0_base = torch.tensor([[1.1, -0.7], [-0.4, 0.9]], dtype=torch.float64)
    target = torch.randn(n_obs, *z0_base.shape, dtype=torch.float64) * 0.5

    # 1. Reference direct backprop-through-RK4.
    f_auto = ParameterizedSpiralTestFunc(state_dim=2, seed=seed)
    z0_auto = z0_base.clone().requires_grad_(True)
    traj_auto = rk4_solve(f_auto, z0_auto, t, substeps=substeps)
    loss_auto = _compute_loss(traj_auto, target, loss_mode)
    loss_auto.backward()
    g_z0_auto, g_p_auto = _flatten_grads(z0_auto.grad, list(f_auto.parameters()))

    # 2. Continuous-time O(1)-memory AdjointODEFunc.
    f_adj = ParameterizedSpiralTestFunc(state_dim=2, seed=seed)
    f_adj.load_state_dict(f_auto.state_dict())
    z0_adj = z0_base.clone().requires_grad_(True)
    traj_adj = odeint_adjoint(f_adj, z0_adj, t, substeps=substeps)
    loss_adj = _compute_loss(traj_adj, target, loss_mode)
    loss_adj.backward()
    g_z0_adj, g_p_adj = _flatten_grads(z0_adj.grad, list(f_adj.parameters()))

    # Measure backward state reconstruction error from z(T) -> z(0).
    with torch.no_grad():
        dt_rev = torch.linspace(t_span[1], t_span[0], (n_obs - 1) * substeps + 1, dtype=torch.float64)
        z_rec = traj_adj[-1].detach().clone()
        for k in range(dt_rev.numel() - 1):
            z_rec = _rk4_step(f_adj, dt_rev[k], z_rec, dt_rev[k + 1] - dt_rev[k])
        recon_err = float(torch.max(torch.abs(z_rec - z0_base)).item())

    # 3. Central finite differences over the exact same RK4 forward solver.
    f_fd = ParameterizedSpiralTestFunc(state_dim=2, seed=seed)
    f_fd.load_state_dict(f_auto.state_dict())
    fd_p_list: list[torch.Tensor] = []
    with torch.no_grad():
        g_z0_fd = torch.zeros_like(z0_base)
        for idx in np.ndindex(z0_base.shape):
            zp = z0_base.clone()
            zm = z0_base.clone()
            zp[idx] += fd_eps
            zm[idx] -= fd_eps
            lp = _compute_loss(rk4_solve(f_fd, zp, t, substeps=substeps), target, loss_mode)
            lm = _compute_loss(rk4_solve(f_fd, zm, t, substeps=substeps), target, loss_mode)
            g_z0_fd[idx] = (lp - lm) / (2.0 * fd_eps)

        for p in f_fd.parameters():
            gp = torch.zeros_like(p)
            for idx in np.ndindex(p.shape):
                orig = float(p.data[idx].item())
                p.data[idx] = orig + fd_eps
                lp = _compute_loss(rk4_solve(f_fd, z0_base, t, substeps=substeps), target, loss_mode)
                p.data[idx] = orig - fd_eps
                lm = _compute_loss(rk4_solve(f_fd, z0_base, t, substeps=substeps), target, loss_mode)
                p.data[idx] = orig
                gp[idx] = (lp - lm) / (2.0 * fd_eps)
            fd_p_list.append(gp.reshape(-1))
    g_z0_fd_flat = g_z0_fd.reshape(-1)
    g_p_fd_flat = torch.cat(fd_p_list, dim=0)

    p_rel_aa, p_abs_aa, p_cos_aa = _vector_metrics(g_p_auto, g_p_adj)
    z_rel_aa, z_abs_aa, z_cos_aa = _vector_metrics(g_z0_auto, g_z0_adj)

    p_rel_af, p_abs_af, p_cos_af = _vector_metrics(g_p_fd_flat, g_p_adj)
    z_rel_af, z_abs_af, z_cos_af = _vector_metrics(g_z0_fd_flat, g_z0_adj)

    return [
        GradientParityResult(
            loss_mode=loss_mode,
            reference="autograd_rk4",
            candidate="adjoint_rk4",
            param_max_rel_err=p_rel_aa,
            param_max_abs_err=p_abs_aa,
            param_cos_sim=p_cos_aa,
            z0_max_rel_err=z_rel_aa,
            z0_max_abs_err=z_abs_aa,
            z0_cos_sim=z_cos_aa,
            max_state_recon_err=recon_err,
        ),
        GradientParityResult(
            loss_mode=loss_mode,
            reference="central_fd",
            candidate="adjoint_rk4",
            param_max_rel_err=p_rel_af,
            param_max_abs_err=p_abs_af,
            param_cos_sim=p_cos_af,
            z0_max_rel_err=z_rel_af,
            z0_max_abs_err=z_abs_af,
            z0_cos_sim=z_cos_af,
            max_state_recon_err=recon_err,
        ),
    ]


def count_autograd_nodes(grad_fn: object) -> int:
    """Count unique autograd graph nodes reachable from `loss.grad_fn`."""
    if grad_fn is None:
        return 0
    seen: set[int] = set()
    queue: deque[object] = deque([grad_fn])
    while queue:
        node = queue.popleft()
        nid = id(node)
        if nid in seen:
            continue
        seen.add(nid)
        for nxt, _ in getattr(node, "next_functions", ()):
            if nxt is not None and id(nxt) not in seen:
                queue.append(nxt)
    return len(seen)


def run_memory_scaling_benchmark(
    step_counts: tuple[int, ...] = (16, 64, 256, 1024),
    batch_size: int = 16,
    hidden_dim: int = 32,
) -> list[MemoryScalingRow]:
    """Measure autograd graph nodes and saved-tensor bytes vs `N_steps`."""
    rows: list[MemoryScalingRow] = []
    z0_base = torch.randn(batch_size, 2, dtype=torch.float32)
    t_span = torch.tensor([0.0, 1.0], dtype=torch.float32)

    for method in ("rk4", "adjoint"):
        for n_steps in step_counts:
            torch.manual_seed(0)
            func = MLPODEFunc(state_dim=2, hidden_dim=hidden_dim, n_hidden=2)
            z0 = z0_base.clone().requires_grad_(True)
            saved_meta: dict[int, int] = {}

            def _pack(tensor: torch.Tensor) -> torch.Tensor:
                saved_meta[id(tensor)] = tensor.numel() * tensor.element_size()
                return tensor

            def _unpack(tensor: torch.Tensor) -> torch.Tensor:
                return tensor

            t0 = time.perf_counter()
            with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
                if method == "rk4":
                    traj = rk4_solve(func, z0, t_span, substeps=n_steps)
                else:
                    traj = odeint_adjoint(func, z0, t_span, substeps=n_steps)
                loss = traj[-1].pow(2).mean()
                n_nodes = count_autograd_nodes(loss.grad_fn)
                n_saved = len(saved_meta)
                saved_bytes = sum(saved_meta.values())
                loss.backward()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            rows.append(
                MemoryScalingRow(
                    method="autograd_rk4" if method == "rk4" else "adjoint_rk4",
                    n_steps=int(n_steps),
                    autograd_nodes=n_nodes,
                    saved_tensors=n_saved,
                    saved_bytes=saved_bytes,
                    fwd_bwd_ms=elapsed_ms,
                )
            )
    return rows


# ---------------------------------------------------------------------------
# Training & extrapolation benchmarks (Spiral & Lotka-Volterra)
# ---------------------------------------------------------------------------


def _train_spiral_model(
    model_kind: Literal["neural_ode_adjoint", "discrete_mlp", "discrete_gru"],
    z_train: torch.Tensor,
    z_full: torch.Tensor,
    t_seg: torch.Tensor,
    t_full: torch.Tensor,
    idx_seq: list[torch.Tensor],
    batch_time: int,
    train_steps: int,
    lr: float,
    seed: int,
) -> DynamicsEvalResult:
    torch.manual_seed(seed)
    n_train = z_train.shape[0]
    n_full = t_full.numel()
    z0 = z_full[0]

    if model_kind == "neural_ode_adjoint":
        model: nn.Module = NeuralODE(
            MLPODEFunc(
                state_dim=2,
                hidden_dim=32,
                n_hidden=2,
                cubic_features=True,
                activation="silu",
                scale_init=0.1,
            )
        )
    elif model_kind == "discrete_mlp":
        model = DiscreteResidualMLP(
            state_dim=2,
            hidden_dim=32,
            n_hidden=2,
            cubic_features=True,
            activation="silu",
            scale_init=0.02,
        )
    else:
        model = DiscreteGRUModel(state_dim=2, hidden_dim=19)

    param_count = count_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_steps)

    t0 = time.perf_counter()
    final_loss = 0.0
    for step in range(train_steps):
        optimizer.zero_grad()
        idx = idx_seq[step]
        bz0 = z_train[idx]
        bz = torch.stack([z_train[idx + i] for i in range(batch_time)], dim=0)
        if isinstance(model, NeuralODE):
            pred = model(bz0, t_seg, method="adjoint", substeps=1)
        else:
            pred = model(bz0, batch_time)
        loss = torch.mean((pred - bz) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()
        final_loss = float(loss.item())
    train_time_s = time.perf_counter() - t0

    with torch.no_grad():
        if isinstance(model, NeuralODE):
            pred_full = model(z0, t_full, method="rk4", substeps=2)
        else:
            pred_full = model(z0, n_full)
        train_mse = float(torch.mean((pred_full[:n_train] - z_full[:n_train]) ** 2).item())
        extrap_mse = float(torch.mean((pred_full[n_train:] - z_full[n_train:]) ** 2).item())
        min_val = float(pred_full.min().item())

    return DynamicsEvalResult(
        system="cubic_spiral",
        model_name=model_kind,
        param_count=param_count,
        final_train_loss=final_loss,
        train_mse=train_mse,
        extrap_mse=extrap_mse,
        train_time_s=train_time_s,
        max_invariant_drift=None,
        mean_invariant_drift=None,
        gt_max_invariant_drift=None,
        min_state_value=min_val,
    )


def run_spiral_benchmark(
    t_train_end: float = 10.0,
    t_total_end: float = 20.0,
    dt: float = 0.05,
    batch_time: int = 6,
    batch_size: int = 24,
    train_steps: int = 500,
    lr: float = 2e-2,
    seed: int = 7,
) -> list[DynamicsEvalResult]:
    """Train and extrapolate on the damped cubic spiral oscillator."""
    n_full = int(round(t_total_end / dt)) + 1
    n_train = int(round(t_train_end / dt)) + 1
    t_full = torch.linspace(0.0, t_total_end, n_full, dtype=torch.float32)
    t_seg = t_full[:batch_time]
    z0 = torch.tensor([2.0, 0.0], dtype=torch.float32)

    true_func = CubicSpiralTrueFunc()
    with torch.no_grad():
        z_full = rk4_solve(true_func, z0, t_full, substeps=4)
    z_train = z_full[:n_train]

    # Shared mini-batch indices across all models for an apples-to-apples comparison.
    n_starts = n_train - batch_time
    torch.manual_seed(seed)
    idx_seq = [torch.randint(0, n_starts, (batch_size,)) for _ in range(train_steps)]

    results: list[DynamicsEvalResult] = []
    for kind in ("neural_ode_adjoint", "discrete_mlp", "discrete_gru"):
        results.append(
            _train_spiral_model(
                model_kind=kind,  # type: ignore[arg-type]
                z_train=z_train,
                z_full=z_full,
                t_seg=t_seg,
                t_full=t_full,
                idx_seq=idx_seq,
                batch_time=batch_time,
                train_steps=train_steps,
                lr=lr,
                seed=seed,
            )
        )
    return results


def _train_lotka_volterra_model(
    model_kind: Literal["neural_ode_adjoint", "discrete_mlp", "discrete_gru"],
    lv_true: LotkaVolterraTrueFunc,
    z_full: torch.Tensor,
    log_z_train: torch.Tensor,
    t_seg: torch.Tensor,
    t_full: torch.Tensor,
    idx_seq: list[torch.Tensor],
    batch_time: int,
    train_steps: int,
    lr: float,
    seed: int,
) -> DynamicsEvalResult:
    torch.manual_seed(seed)
    n_train = log_z_train.shape[0]
    n_full = t_full.numel()
    # Log-state coordinates guarantee strictly positive predator/prey densities
    # (x = exp(u), y = exp(v)) and well-conditioned periodic orbits.
    log_z0 = log_z_train[0]

    if model_kind == "neural_ode_adjoint":
        model: nn.Module = NeuralODE(
            MLPODEFunc(state_dim=2, hidden_dim=32, n_hidden=2, scale_init=0.2)
        )
    elif model_kind == "discrete_mlp":
        model = DiscreteResidualMLP(
            state_dim=2, hidden_dim=32, n_hidden=2, scale_init=0.05
        )
    else:
        model = DiscreteGRUModel(state_dim=2, hidden_dim=18)

    param_count = count_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_steps)

    t0 = time.perf_counter()
    final_loss = 0.0
    for step in range(train_steps):
        optimizer.zero_grad()
        idx = idx_seq[step]
        bz0 = log_z_train[idx]
        bz = torch.stack([log_z_train[idx + i] for i in range(batch_time)], dim=0)
        if isinstance(model, NeuralODE):
            pred_log = model(bz0, t_seg, method="adjoint", substeps=1)
        else:
            pred_log = model(bz0, batch_time)
        loss = torch.mean((pred_log - bz) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()
        final_loss = float(loss.item())
    train_time_s = time.perf_counter() - t0

    with torch.no_grad():
        if isinstance(model, NeuralODE):
            pred_log_full = model(log_z0, t_full, method="rk4", substeps=2)
        else:
            pred_log_full = model(log_z0, n_full)
        pred_full = torch.exp(torch.clamp(pred_log_full, min=-10.0, max=10.0))

        train_mse = float(torch.mean((pred_full[:n_train] - z_full[:n_train]) ** 2).item())
        extrap_mse = float(torch.mean((pred_full[n_train:] - z_full[n_train:]) ** 2).item())
        min_val = float(pred_full.min().item())

        v_gt = lv_true.invariant(z_full)
        v_gt_drift = float(np.max(np.abs(v_gt - v_gt[0])))
        v_pred = lv_true.invariant(pred_full)
        v_drift = np.abs(v_pred - v_pred[0])
        max_drift = float(np.max(v_drift))
        mean_drift = float(np.mean(v_drift))

    return DynamicsEvalResult(
        system="lotka_volterra",
        model_name=model_kind,
        param_count=param_count,
        final_train_loss=final_loss,
        train_mse=train_mse,
        extrap_mse=extrap_mse,
        train_time_s=train_time_s,
        max_invariant_drift=max_drift,
        mean_invariant_drift=mean_drift,
        gt_max_invariant_drift=v_gt_drift,
        min_state_value=min_val,
    )


def run_lotka_volterra_benchmark(
    t_train_end: float = 6.0,
    t_total_end: float = 14.0,
    dt: float = 0.1,
    batch_time: int = 5,
    batch_size: int = 24,
    train_steps: int = 350,
    lr: float = 3e-2,
    seed: int = 1,
) -> list[DynamicsEvalResult]:
    """Train and extrapolate on Lotka-Volterra predator-prey dynamics."""
    lv_true = LotkaVolterraTrueFunc(alpha=1.5, beta=1.0, gamma=3.0, delta=1.0)
    n_full = int(round(t_total_end / dt)) + 1
    n_train = int(round(t_train_end / dt)) + 1
    t_full = torch.linspace(0.0, t_total_end, n_full, dtype=torch.float32)
    t_seg = t_full[:batch_time]
    z0 = torch.tensor([1.0, 1.0], dtype=torch.float32)

    with torch.no_grad():
        z_full = rk4_solve(lv_true, z0, t_full, substeps=8)
    log_z_train = torch.log(z_full[:n_train])

    n_starts = n_train - batch_time
    torch.manual_seed(seed)
    idx_seq = [torch.randint(0, n_starts, (batch_size,)) for _ in range(train_steps)]

    results: list[DynamicsEvalResult] = []
    for kind in ("neural_ode_adjoint", "discrete_mlp", "discrete_gru"):
        results.append(
            _train_lotka_volterra_model(
                model_kind=kind,  # type: ignore[arg-type]
                lv_true=lv_true,
                z_full=z_full,
                log_z_train=log_z_train,
                t_seg=t_seg,
                t_full=t_full,
                idx_seq=idx_seq,
                batch_time=batch_time,
                train_steps=train_steps,
                lr=lr,
                seed=seed,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Benchmark report
# ---------------------------------------------------------------------------


def _fmt_sci(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val:.3e}"


def run_benchmark() -> str:
    """Run single-threaded CPU SciML Neural ODE Adjoint benchmark report."""
    torch.set_num_threads(1)

    lines: list[str] = [
        "### Neural ODE Continuous-Time Adjoint Sensitivity Method (CPU SciML Simulation)",
        "",
        "Single-threaded CPU simulation (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, "
        "PyTorch `float64` for gradient-parity checks, `float32` for dynamics training "
        "and memory scaling). All numbers are CPU SciML simulations, not GPU kernel timings.",
        "",
    ]

    # 1. Exact gradient parity verification.
    lines.append("### Adjoint Gradient Parity (Final-Time and Multi-Time-Point Losses)")
    lines.append("")
    lines.append(
        "Comparing custom `AdjointODEFunc` (fixed-step RK4 augmented backward ODE) "
        "against direct backprop-through-RK4 (`autograd_rk4`) and central finite "
        "differences (`central_fd`, `eps=1e-6`) on a time-dependent nonlinear ODE "
        "(`n_obs=7`, `substeps=8`, `T=1.2`, `float64`)."
    )
    lines.append("")
    lines.append(
        "| Loss mode | Reference | Param max rel err | Param cos sim | "
        "z0 max rel err | z0 cos sim | z(0) recon err |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for mode in ("final", "multi_point"):
        for res in verify_gradient_parity(loss_mode=mode):  # type: ignore[arg-type]
            lines.append(
                f"| `{res.loss_mode}` | `{res.reference}` | "
                f"{_fmt_sci(res.param_max_rel_err)} | {res.param_cos_sim:.10f} | "
                f"{_fmt_sci(res.z0_max_rel_err)} | {res.z0_cos_sim:.10f} | "
                f"{_fmt_sci(res.max_state_recon_err)} |"
            )
    lines.append("")

    # 2. Activation-graph memory scaling O(1) vs O(N_steps).
    lines.append("### Activation-Graph Memory Scaling (O(1) Adjoint vs O(N_steps) Autograd)")
    lines.append("")
    lines.append(
        "Measured with BFS over `loss.grad_fn.next_functions` and "
        "`torch.autograd.graph.saved_tensors_hooks` (`batch=16`, `hidden=32`, `float32`)."
    )
    lines.append("")
    lines.append(
        "| Method | N_steps | Autograd nodes | Saved tensors | Saved bytes | Fwd+Bwd (ms) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    mem_rows = run_memory_scaling_benchmark(step_counts=(16, 64, 256, 1024))
    for r in mem_rows:
        lines.append(
            f"| `{r.method}` | {r.n_steps} | {r.autograd_nodes} | "
            f"{r.saved_tensors} | {r.saved_bytes} | {r.fwd_bwd_ms:.2f} |"
        )
    rk4_1024 = next(r for r in mem_rows if r.method == "autograd_rk4" and r.n_steps == 1024)
    adj_1024 = next(r for r in mem_rows if r.method == "adjoint_rk4" and r.n_steps == 1024)
    lines.append("")
    lines.append(
        f"At `N_steps=1024`, `adjoint_rk4` cuts autograd nodes by "
        f"{rk4_1024.autograd_nodes / max(adj_1024.autograd_nodes, 1):.0f}x "
        f"({adj_1024.autograd_nodes} vs {rk4_1024.autograd_nodes}) and saved-tensor "
        f"memory by {rk4_1024.saved_bytes / max(adj_1024.saved_bytes, 1):.0f}x "
        f"({adj_1024.saved_bytes} B vs {rk4_1024.saved_bytes} B)."
    )
    lines.append("")

    # 3. Damped cubic spiral oscillator extrapolation.
    lines.append("### Damped Cubic Spiral Oscillator (Adjoint Neural ODE vs Discrete Baselines)")
    lines.append("")
    lines.append(
        "Trained with shared mini-batch shooting windows (`batch_time=6`, `batch_size=24`, "
        "`steps=500`, `dt=0.05`) on `t in [0.0, 10.0]` and evaluated on held-out "
        "extrapolation `t in (10.0, 20.0]`. Both `neural_ode_adjoint` and `discrete_mlp` "
        "share the same scaled-cubic `SiLU` architecture (CPU SciML simulation)."
    )
    lines.append("")
    lines.append(
        "| Model | Params | Train MSE | Extrap MSE | Final loss | Train (s) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for ev in run_spiral_benchmark():
        lines.append(
            f"| `{ev.model_name}` | {ev.param_count} | {_fmt_sci(ev.train_mse)} | "
            f"{_fmt_sci(ev.extrap_mse)} | {_fmt_sci(ev.final_train_loss)} | "
            f"{ev.train_time_s:.2f} |"
        )
    lines.append("")

    # 4. Lotka-Volterra predator-prey dynamics & invariant conservation.
    lines.append("### Lotka-Volterra Predator-Prey Dynamics & Invariant Drift")
    lines.append("")
    lines.append(
        "Parameters `alpha=1.5, beta=1.0, gamma=3.0, delta=1.0`, `z0=(1.0, 1.0)`, "
        "trained in log-state coordinates with shared mini-batch shooting windows "
        "(`batch_time=5`, `batch_size=24`, `steps=350`, `dt=0.1`) on `t in [0.0, 6.0]` "
        "and extrapolated to `t in (6.0, 14.0]`. Invariant: "
        "`V(x,y) = delta*x - gamma*ln(x) + beta*y - alpha*ln(y)`."
    )
    lines.append("")
    lines.append(
        "| Model | Params | Train MSE | Extrap MSE | Max |ΔV| | Mean |ΔV| | "
        "GT Max |ΔV| | Min state | Train (s) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ev in run_lotka_volterra_benchmark():
        lines.append(
            f"| `{ev.model_name}` | {ev.param_count} | {_fmt_sci(ev.train_mse)} | "
            f"{_fmt_sci(ev.extrap_mse)} | {_fmt_sci(ev.max_invariant_drift)} | "
            f"{_fmt_sci(ev.mean_invariant_drift)} | {_fmt_sci(ev.gt_max_invariant_drift)} | "
            f"{ev.min_state_value:.3f} | {ev.train_time_s:.2f} |"
        )
    lines.append("")
    lines.append(
        "Note: `discrete_gru` starts each shooting window with zero hidden state (`h=0`), "
        "limiting long-horizon rollout fidelity relative to Markovian vector-field models."
    )

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
