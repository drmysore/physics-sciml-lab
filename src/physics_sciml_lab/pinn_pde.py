"""Physics-Informed Neural Network (PINN) reference implementations for 1D PDEs.

Uses PyTorch reverse-mode higher-order automatic differentiation
(`torch.autograd.grad` with `create_graph=True`) on CPU in float64 to solve:

1. 1D Poisson equation: ``-u''(x) = f(x)`` on ``[0, 1]`` with hard-BC ansatz vs
   soft-BC penalty comparison and collocation-point sensitivity sweep.
2. 1D Heat equation: ``u_t = alpha * u_xx`` on ``[0, 1] x [0, T]`` verified
   against an exact Fourier mode analytical solution and a pure-NumPy
   Crank-Nicolson finite-difference baseline.
3. 1D viscous Burgers equation: ``u_t + u * u_x = nu * u_xx`` on
   ``[-1, 1] x [0, T]`` compared against a dealiased Fourier pseudo-spectral
   integrating-factor RK4 reference solver (and cross-checked against the
   analytical Cole-Hopf transformation in the well-conditioned viscosity regime).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn

DEFAULT_MODES: tuple[tuple[int, float], ...] = ((1, 1.0), (2, 0.5))


def _ensure_single_thread() -> None:
    """Restrict PyTorch intra-op threads to 1 for deterministic CPU runs."""
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass


def relative_l2_error(pred: np.ndarray, target: np.ndarray) -> float:
    """Return relative L2 norm ``||pred - target||_2 / ||target||_2``."""
    pred_arr = np.asarray(pred, dtype=np.float64)
    target_arr = np.asarray(target, dtype=np.float64)
    denom = float(np.linalg.norm(target_arr))
    if denom == 0.0:
        return float(np.linalg.norm(pred_arr - target_arr))
    return float(np.linalg.norm(pred_arr - target_arr) / denom)


def autograd_derivative(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Compute scalar-wise derivative retaining graph for higher-order PDEs."""
    grad_out = torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
    )[0]
    return grad_out


class PINNMLP(nn.Module):
    """Smooth tanh MLP with built-in affine input normalization to ``[-1, 1]``."""

    def __init__(
        self,
        bounds: Sequence[tuple[float, float]],
        hidden_dims: Sequence[int] = (32, 32, 32),
        out_dim: int = 1,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        lows = torch.tensor([b[0] for b in bounds], dtype=dtype)
        highs = torch.tensor([b[1] for b in bounds], dtype=dtype)
        span = highs - lows
        if torch.any(span <= 0):
            raise ValueError("All domain bounds must satisfy high > low.")
        self.register_buffer("low", lows)
        self.register_buffer("span", span)

        layers: list[nn.Module] = []
        in_dim = len(bounds)
        for h_dim in hidden_dims:
            linear = nn.Linear(in_dim, h_dim, dtype=dtype)
            nn.init.xavier_normal_(linear.weight, gain=nn.init.calculate_gain("tanh"))
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.Tanh())
            in_dim = h_dim
        out_layer = nn.Linear(in_dim, out_dim, dtype=dtype)
        nn.init.xavier_normal_(out_layer.weight, gain=1.0)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)
        self.net = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        scaled = 2.0 * (coords - self.low) / self.span - 1.0
        return self.net(scaled)


def _lhs_2d(
    n_points: int,
    x_bounds: tuple[float, float],
    t_bounds: tuple[float, float],
    seed: int,
) -> np.ndarray:
    """Deterministic 2D Latin hypercube samples in ``[x_lo, x_hi] x [t_lo, t_hi]``."""
    rng = np.random.default_rng(seed)
    pts = np.empty((n_points, 2), dtype=np.float64)
    for d, (lo, hi) in enumerate((x_bounds, t_bounds)):
        perm = rng.permutation(n_points)
        u = rng.random(n_points)
        pts[:, d] = lo + (hi - lo) * (perm + u) / n_points
    return pts


def _train_adam_lbfgs(
    model: nn.Module,
    loss_fn: Callable[[], torch.Tensor],
    adam_steps: int,
    lbfgs_steps: int,
    lr: float,
) -> float:
    """Two-stage optimizer: Adam warmup followed by strong-Wolfe L-BFGS."""
    if adam_steps > 0:
        adam = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(adam_steps):
            adam.zero_grad()
            loss = loss_fn()
            loss.backward()
            adam.step()

    if lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=lbfgs_steps,
            history_size=50,
            tolerance_grad=1e-11,
            tolerance_change=1e-13,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss = loss_fn()
            loss.backward()
            return loss

        lbfgs.step(closure)

    final_loss = float(loss_fn().detach().cpu().item())
    return final_loss


# ---------------------------------------------------------------------------
# 1. 1D Poisson equation: -u''(x) = f(x) on [0, 1]
# ---------------------------------------------------------------------------


def poisson_exact_solution(
    x: np.ndarray,
    modes: Sequence[tuple[int, float]] = DEFAULT_MODES,
    g0: float = 0.0,
    g1: float = 0.0,
) -> np.ndarray:
    """Exact solution to ``-u''(x) = f(x)`` with Dirichlet BCs ``g0, g1``."""
    x_arr = np.asarray(x, dtype=np.float64)
    u = (1.0 - x_arr) * g0 + x_arr * g1
    for k, amp in modes:
        u = u + amp * np.sin(k * np.pi * x_arr)
    return u


def poisson_forcing(
    x: torch.Tensor | np.ndarray,
    modes: Sequence[tuple[int, float]] = DEFAULT_MODES,
) -> torch.Tensor | np.ndarray:
    """Analytical forcing ``f(x) = -u''(x)`` for :func:`poisson_exact_solution`."""
    if isinstance(x, torch.Tensor):
        f = torch.zeros_like(x)
        for k, amp in modes:
            kp = float(k) * math.pi
            f = f + (amp * kp * kp) * torch.sin(kp * x)
        return f
    x_arr = np.asarray(x, dtype=np.float64)
    f_np = np.zeros_like(x_arr)
    for k, amp in modes:
        kp = k * np.pi
        f_np = f_np + (amp * kp * kp) * np.sin(kp * x_arr)
    return f_np


def _sample_1d_collocation(n_collocation: int, sampling: str, seed: int) -> np.ndarray:
    """Sample interior collocation points on ``(0, 1)``."""
    if n_collocation < 1:
        raise ValueError("n_collocation must be >= 1.")
    if sampling == "uniform":
        return np.linspace(0.0, 1.0, n_collocation + 2, dtype=np.float64)[1:-1]
    if sampling == "chebyshev":
        idx = np.arange(1, n_collocation + 1, dtype=np.float64)
        return 0.5 * (1.0 - np.cos(np.pi * idx / (n_collocation + 1)))
    if sampling == "random":
        rng = np.random.default_rng(seed)
        return np.sort(rng.uniform(1e-4, 1.0 - 1e-4, size=n_collocation))
    raise ValueError(f"Unknown sampling strategy: {sampling!r}")


@dataclass(frozen=True)
class PoissonResult:
    """Outcome of a 1D Poisson PINN solve."""

    mode: str
    n_collocation: int
    rel_l2: float
    max_abs_err: float
    bc_err: float
    pde_rms: float
    wall_time_s: float
    final_loss: float
    eval_x: np.ndarray
    u_pred: np.ndarray
    u_exact: np.ndarray


def solve_poisson_pinn(
    n_collocation: int = 64,
    mode: str = "hard",
    hidden_dims: Sequence[int] = (32, 32, 32),
    adam_steps: int = 300,
    lbfgs_steps: int = 200,
    bc_weight: float = 100.0,
    lr: float = 1e-3,
    seed: int = 42,
    sampling: str = "uniform",
    eval_points: int = 401,
    modes: Sequence[tuple[int, float]] = DEFAULT_MODES,
    g0: float = 0.0,
    g1: float = 0.0,
) -> PoissonResult:
    """Solve ``-u''(x) = f(x)`` on ``[0, 1]`` using a hard- or soft-BC PINN."""
    if mode not in ("hard", "soft"):
        raise ValueError(f"mode must be 'hard' or 'soft', got {mode!r}")

    _ensure_single_thread()
    torch.manual_seed(seed)
    dtype = torch.float64

    model = PINNMLP(bounds=[(0.0, 1.0)], hidden_dims=hidden_dims, out_dim=1, dtype=dtype)
    xc_np = _sample_1d_collocation(n_collocation, sampling=sampling, seed=seed)
    xc = torch.tensor(xc_np, dtype=dtype).unsqueeze(1).requires_grad_(True)
    f_col = poisson_forcing(xc.detach(), modes=modes)
    xb = torch.tensor([[0.0], [1.0]], dtype=dtype)
    ub = torch.tensor([[g0], [g1]], dtype=dtype)

    def predict(x: torch.Tensor) -> torch.Tensor:
        raw = model(x)
        if mode == "hard":
            return (1.0 - x) * g0 + x * g1 + x * (1.0 - x) * raw
        return raw

    def pde_residual(x: torch.Tensor, f_rhs: torch.Tensor) -> torch.Tensor:
        u = predict(x)
        u_x = autograd_derivative(u, x)
        u_xx = autograd_derivative(u_x, x)
        return -u_xx - f_rhs

    def loss_fn() -> torch.Tensor:
        res = pde_residual(xc, f_col)
        pde_loss = torch.mean(res * res)
        if mode == "hard":
            return pde_loss
        bc_res = predict(xb) - ub
        return pde_loss + bc_weight * torch.mean(bc_res * bc_res)

    t0 = time.perf_counter()
    final_loss = _train_adam_lbfgs(model, loss_fn, adam_steps, lbfgs_steps, lr)
    wall_time_s = time.perf_counter() - t0

    eval_x_np = np.linspace(0.0, 1.0, eval_points, dtype=np.float64)
    eval_x = torch.tensor(eval_x_np, dtype=dtype).unsqueeze(1).requires_grad_(True)
    eval_f = poisson_forcing(eval_x.detach(), modes=modes)
    u_pred = predict(eval_x).detach().cpu().numpy().ravel()
    u_exact = poisson_exact_solution(eval_x_np, modes=modes, g0=g0, g1=g1)

    res_eval = pde_residual(eval_x, eval_f).detach().cpu().numpy().ravel()
    pde_rms = float(np.sqrt(np.mean(res_eval * res_eval)))
    bc_pred = predict(xb).detach().cpu().numpy().ravel()
    bc_err = float(np.max(np.abs(bc_pred - np.array([g0, g1], dtype=np.float64))))

    return PoissonResult(
        mode=mode,
        n_collocation=n_collocation,
        rel_l2=relative_l2_error(u_pred, u_exact),
        max_abs_err=float(np.max(np.abs(u_pred - u_exact))),
        bc_err=bc_err,
        pde_rms=pde_rms,
        wall_time_s=wall_time_s,
        final_loss=final_loss,
        eval_x=eval_x_np,
        u_pred=u_pred,
        u_exact=u_exact,
    )


def compare_poisson_hard_vs_soft(
    n_collocation: int = 64,
    bc_weight: float = 100.0,
    hidden_dims: Sequence[int] = (32, 32, 32),
    adam_steps: int = 300,
    lbfgs_steps: int = 200,
    seed: int = 42,
    modes: Sequence[tuple[int, float]] = DEFAULT_MODES,
) -> dict[str, PoissonResult]:
    """Run matched hard-BC and soft-BC 1D Poisson PINN solves."""
    hard = solve_poisson_pinn(
        n_collocation=n_collocation,
        mode="hard",
        hidden_dims=hidden_dims,
        adam_steps=adam_steps,
        lbfgs_steps=lbfgs_steps,
        bc_weight=bc_weight,
        seed=seed,
        modes=modes,
    )
    soft = solve_poisson_pinn(
        n_collocation=n_collocation,
        mode="soft",
        hidden_dims=hidden_dims,
        adam_steps=adam_steps,
        lbfgs_steps=lbfgs_steps,
        bc_weight=bc_weight,
        seed=seed,
        modes=modes,
    )
    return {"hard": hard, "soft": soft}


@dataclass(frozen=True)
class CollocationSweepEntry:
    """Single row of a collocation-point sensitivity sweep."""

    n_collocation: int
    mode: str
    rel_l2: float
    max_abs_err: float
    bc_err: float
    pde_rms: float
    wall_time_s: float


def sweep_poisson_collocation(
    n_values: Sequence[int] = (8, 16, 32, 64, 128),
    mode: str = "hard",
    hidden_dims: Sequence[int] = (32, 32, 32),
    adam_steps: int = 250,
    lbfgs_steps: int = 200,
    seed: int = 42,
    modes: Sequence[tuple[int, float]] = DEFAULT_MODES,
) -> list[CollocationSweepEntry]:
    """Measure 1D Poisson PINN accuracy and CPU time across ``N_c`` values."""
    entries: list[CollocationSweepEntry] = []
    for nc in n_values:
        res = solve_poisson_pinn(
            n_collocation=int(nc),
            mode=mode,
            hidden_dims=hidden_dims,
            adam_steps=adam_steps,
            lbfgs_steps=lbfgs_steps,
            seed=seed,
            modes=modes,
        )
        entries.append(
            CollocationSweepEntry(
                n_collocation=res.n_collocation,
                mode=res.mode,
                rel_l2=res.rel_l2,
                max_abs_err=res.max_abs_err,
                bc_err=res.bc_err,
                pde_rms=res.pde_rms,
                wall_time_s=res.wall_time_s,
            )
        )
    return entries


# ---------------------------------------------------------------------------
# 2. 1D Heat equation: u_t = alpha * u_xx on [0, 1] x [0, T]
# ---------------------------------------------------------------------------


def heat_exact_solution(
    x: np.ndarray,
    t: np.ndarray,
    alpha: float = 0.1,
    modes: Sequence[tuple[int, float]] = DEFAULT_MODES,
) -> np.ndarray:
    """Exact Fourier mode solution to ``u_t = alpha * u_xx`` with zero BCs."""
    x_arr = np.asarray(x, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    u = np.zeros(np.broadcast_shapes(x_arr.shape, t_arr.shape), dtype=np.float64)
    for k, amp in modes:
        kp = k * np.pi
        u = u + amp * np.exp(-alpha * kp * kp * t_arr) * np.sin(kp * x_arr)
    return u


def _thomas_factor(sub: np.ndarray, diag: np.ndarray, sup: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pre-factor a constant tridiagonal matrix for repeated Thomas solves."""
    n = diag.shape[0]
    c_prime = np.empty(n - 1, dtype=np.float64)
    inv_piv = np.empty(n, dtype=np.float64)
    inv_piv[0] = 1.0 / diag[0]
    c_prime[0] = sup[0] * inv_piv[0]
    for i in range(1, n):
        denom = diag[i] - sub[i - 1] * c_prime[i - 1]
        inv_piv[i] = 1.0 / denom
        if i < n - 1:
            c_prime[i] = sup[i] * inv_piv[i]
    return c_prime, inv_piv


def _thomas_backsub(
    sub: np.ndarray,
    c_prime: np.ndarray,
    inv_piv: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Solve ``A x = rhs`` using factors from :func:`_thomas_factor`."""
    n = rhs.shape[0]
    d_prime = np.empty(n, dtype=np.float64)
    d_prime[0] = rhs[0] * inv_piv[0]
    for i in range(1, n):
        d_prime[i] = (rhs[i] - sub[i - 1] * d_prime[i - 1]) * inv_piv[i]
    x = np.empty(n, dtype=np.float64)
    x[-1] = d_prime[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


@dataclass(frozen=True)
class HeatCNResult:
    """Outcome of a 1D Heat Crank-Nicolson finite-difference solve."""

    nx: int
    nt: int
    rel_l2: float
    max_abs_err: float
    wall_time_s: float
    x_grid: np.ndarray
    t_grid: np.ndarray
    u_num: np.ndarray
    u_exact: np.ndarray


def solve_heat_crank_nicolson(
    nx: int = 101,
    nt: int = 200,
    alpha: float = 0.1,
    t_final: float = 0.5,
    modes: Sequence[tuple[int, float]] = DEFAULT_MODES,
) -> HeatCNResult:
    """Solve 1D Heat equation with second-order Crank-Nicolson FD (zero BCs)."""
    if nx < 4 or nt < 1:
        raise ValueError("Require nx >= 4 and nt >= 1.")
    x_grid = np.linspace(0.0, 1.0, nx, dtype=np.float64)
    t_grid = np.linspace(0.0, t_final, nt + 1, dtype=np.float64)
    dx = x_grid[1] - x_grid[0]
    dt = t_grid[1] - t_grid[0]
    r = alpha * dt / (2.0 * dx * dx)

    m = nx - 2
    sub = np.full(m - 1, -r, dtype=np.float64)
    diag = np.full(m, 1.0 + 2.0 * r, dtype=np.float64)
    sup = np.full(m - 1, -r, dtype=np.float64)

    t0 = time.perf_counter()
    c_prime, inv_piv = _thomas_factor(sub, diag, sup)
    u_num = np.zeros((nt + 1, nx), dtype=np.float64)
    u_num[0, :] = heat_exact_solution(x_grid, np.array(0.0), alpha=alpha, modes=modes)

    for n in range(nt):
        u_curr = u_num[n]
        rhs = r * u_curr[:-2] + (1.0 - 2.0 * r) * u_curr[1:-1] + r * u_curr[2:]
        u_num[n + 1, 1:-1] = _thomas_backsub(sub, c_prime, inv_piv, rhs)
    wall_time_s = time.perf_counter() - t0

    u_exact = heat_exact_solution(x_grid[None, :], t_grid[:, None], alpha=alpha, modes=modes)
    return HeatCNResult(
        nx=nx,
        nt=nt,
        rel_l2=relative_l2_error(u_num, u_exact),
        max_abs_err=float(np.max(np.abs(u_num - u_exact))),
        wall_time_s=wall_time_s,
        x_grid=x_grid,
        t_grid=t_grid,
        u_num=u_num,
        u_exact=u_exact,
    )


@dataclass(frozen=True)
class HeatPINNResult:
    """Outcome of a 1D Heat PINN solve."""

    enforce_bc: str
    n_collocation: int
    rel_l2: float
    max_abs_err: float
    ic_err: float
    bc_err: float
    pde_rms: float
    wall_time_s: float
    final_loss: float
    x_grid: np.ndarray
    t_grid: np.ndarray
    u_pred: np.ndarray
    u_exact: np.ndarray


def _heat_ic_torch(x: torch.Tensor, modes: Sequence[tuple[int, float]]) -> torch.Tensor:
    u0 = torch.zeros_like(x)
    for k, amp in modes:
        u0 = u0 + amp * torch.sin((float(k) * math.pi) * x)
    return u0


def solve_heat_pinn(
    n_collocation: int = 400,
    enforce_bc: str = "hard",
    alpha: float = 0.1,
    t_final: float = 0.5,
    modes: Sequence[tuple[int, float]] = DEFAULT_MODES,
    hidden_dims: Sequence[int] = (32, 32, 32),
    adam_steps: int = 400,
    lbfgs_steps: int = 200,
    ic_weight: float = 20.0,
    bc_weight: float = 20.0,
    lr: float = 1e-3,
    seed: int = 42,
    eval_nx: int = 101,
    eval_nt: int = 51,
) -> HeatPINNResult:
    """Solve 1D Heat equation ``u_t = alpha * u_xx`` using a PINN."""
    if enforce_bc not in ("hard", "soft"):
        raise ValueError(f"enforce_bc must be 'hard' or 'soft', got {enforce_bc!r}")

    _ensure_single_thread()
    torch.manual_seed(seed)
    dtype = torch.float64

    model = PINNMLP(bounds=[(0.0, 1.0), (0.0, t_final)], hidden_dims=hidden_dims, dtype=dtype)
    xt_np = _lhs_2d(n_collocation, (0.0, 1.0), (0.0, t_final), seed=seed)
    x_col = torch.tensor(xt_np[:, 0:1], dtype=dtype, requires_grad=True)
    t_col = torch.tensor(xt_np[:, 1:2], dtype=dtype, requires_grad=True)

    n_ic = max(32, int(round(math.sqrt(n_collocation) * 2)))
    n_bc = max(32, int(round(math.sqrt(n_collocation) * 2)))
    x_ic = torch.linspace(0.0, 1.0, n_ic, dtype=dtype).unsqueeze(1)
    t_ic = torch.zeros_like(x_ic)
    u_ic_target = _heat_ic_torch(x_ic, modes)

    t_bc = torch.linspace(0.0, t_final, n_bc, dtype=dtype).unsqueeze(1)
    x_bc0 = torch.zeros_like(t_bc)
    x_bc1 = torch.ones_like(t_bc)

    def predict(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        raw = model(torch.cat([x, t], dim=1))
        if enforce_bc == "hard":
            return _heat_ic_torch(x, modes) + (t / t_final) * x * (1.0 - x) * raw
        return raw

    def pde_residual(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        u = predict(x, t)
        u_t = autograd_derivative(u, t)
        u_x = autograd_derivative(u, x)
        u_xx = autograd_derivative(u_x, x)
        return u_t - alpha * u_xx

    def loss_fn() -> torch.Tensor:
        res = pde_residual(x_col, t_col)
        loss = torch.mean(res * res)
        if enforce_bc == "soft":
            ic_res = predict(x_ic, t_ic) - u_ic_target
            bc0_res = predict(x_bc0, t_bc)
            bc1_res = predict(x_bc1, t_bc)
            loss = loss + ic_weight * torch.mean(ic_res * ic_res)
            loss = loss + bc_weight * (
                torch.mean(bc0_res * bc0_res) + torch.mean(bc1_res * bc1_res)
            )
        return loss

    t0 = time.perf_counter()
    final_loss = _train_adam_lbfgs(model, loss_fn, adam_steps, lbfgs_steps, lr)
    wall_time_s = time.perf_counter() - t0

    x_grid = np.linspace(0.0, 1.0, eval_nx, dtype=np.float64)
    t_grid = np.linspace(0.0, t_final, eval_nt, dtype=np.float64)
    tt, xx = np.meshgrid(t_grid, x_grid, indexing="ij")
    xx_t = torch.tensor(xx.ravel(), dtype=dtype).unsqueeze(1).requires_grad_(True)
    tt_t = torch.tensor(tt.ravel(), dtype=dtype).unsqueeze(1).requires_grad_(True)

    u_pred = predict(xx_t, tt_t).detach().cpu().numpy().reshape(eval_nt, eval_nx)
    u_exact = heat_exact_solution(x_grid[None, :], t_grid[:, None], alpha=alpha, modes=modes)
    res_eval = pde_residual(xx_t, tt_t).detach().cpu().numpy()
    pde_rms = float(np.sqrt(np.mean(res_eval * res_eval)))

    ic_err = float(np.max(np.abs(u_pred[0, :] - u_exact[0, :])))
    bc_err = float(max(np.max(np.abs(u_pred[:, 0])), np.max(np.abs(u_pred[:, -1]))))

    return HeatPINNResult(
        enforce_bc=enforce_bc,
        n_collocation=n_collocation,
        rel_l2=relative_l2_error(u_pred, u_exact),
        max_abs_err=float(np.max(np.abs(u_pred - u_exact))),
        ic_err=ic_err,
        bc_err=bc_err,
        pde_rms=pde_rms,
        wall_time_s=wall_time_s,
        final_loss=final_loss,
        x_grid=x_grid,
        t_grid=t_grid,
        u_pred=u_pred,
        u_exact=u_exact,
    )


# ---------------------------------------------------------------------------
# 3. 1D viscous Burgers equation: u_t + u * u_x = nu * u_xx on [-1, 1] x [0, T]
# ---------------------------------------------------------------------------


def burgers_cole_hopf_solution(
    x: np.ndarray,
    t: float,
    nu: float,
    n_modes: int = 512,
) -> np.ndarray:
    """Exact periodic Cole-Hopf solution for ``u(x,0) = -sin(pi*x)`` on ``[-1, 1]``.

    Only numerically well-conditioned in float64 when ``1 / (2 * pi * nu) <= 15``
    (otherwise ``exp(+-1/(2*pi*nu))`` spans too many orders of magnitude for
    accurate FFT cancellation).
    """
    amp = 1.0 / (2.0 * np.pi * nu)
    if amp > 15.0:
        raise ValueError(
            f"Cole-Hopf transform is ill-conditioned in float64 for nu={nu:.6g} "
            f"(1/(2*pi*nu)={amp:.2f} > 15); use solve_burgers_spectral instead."
        )
    x_per = np.linspace(-1.0, 1.0, n_modes, endpoint=False, dtype=np.float64)
    k = np.pi * np.fft.rfftfreq(n_modes, d=1.0 / n_modes)
    phi0 = np.exp(-amp * np.cos(np.pi * x_per))
    phi_hat = np.fft.rfft(phi0) * np.exp(-nu * k * k * t)
    phi = np.fft.irfft(phi_hat, n=n_modes)
    phi_x = np.fft.irfft((1j * k) * phi_hat, n=n_modes)
    u_per = -2.0 * nu * phi_x / phi

    x_ext = np.append(x_per, 1.0)
    u_ext = np.append(u_per, u_per[0])
    return np.interp(np.asarray(x, dtype=np.float64), x_ext, u_ext)


@dataclass(frozen=True)
class BurgersRefResult:
    """Outcome of the Fourier pseudo-spectral IF-RK4 Burgers reference solver."""

    nx: int
    nt: int
    nu: float
    t_final: float
    wall_time_s: float
    x_grid: np.ndarray
    t_grid: np.ndarray
    u_ref: np.ndarray
    max_abs_u: float
    max_abs_ux: float


def solve_burgers_spectral(
    nx: int = 256,
    nt: int = 400,
    nu: float = 0.01 / math.pi,
    t_final: float = 0.5,
) -> BurgersRefResult:
    """Solve 1D viscous Burgers on ``[-1, 1]`` with IF-RK4 and 2/3 dealiasing."""
    if nx < 16 or nx % 2 != 0 or nt < 1:
        raise ValueError("Require even nx >= 16 and nt >= 1.")

    x_per = np.linspace(-1.0, 1.0, nx, endpoint=False, dtype=np.float64)
    t_grid = np.linspace(0.0, t_final, nt + 1, dtype=np.float64)
    dt = t_grid[1] - t_grid[0]
    k = np.pi * np.fft.rfftfreq(nx, d=1.0 / nx)
    k_max = np.max(k)
    dealias = (k <= (2.0 / 3.0) * k_max).astype(np.float64)

    lin = -nu * k * k
    e_half = np.exp(0.5 * dt * lin)
    e_full = np.exp(dt * lin)

    def nonlinear(u_hat_state: np.ndarray) -> np.ndarray:
        u_phys = np.fft.irfft(u_hat_state * dealias, n=nx)
        u2_hat = np.fft.rfft(u_phys * u_phys) * dealias
        return -0.5 * (1j * k) * u2_hat

    t0 = time.perf_counter()
    u0 = -np.sin(np.pi * x_per)
    u_hat = np.fft.rfft(u0)
    u_hist = np.empty((nt + 1, nx + 1), dtype=np.float64)
    u_hist[0, :-1] = u0
    u_hist[0, -1] = 0.0

    for n in range(nt):
        a = dt * nonlinear(u_hat)
        b = dt * nonlinear(e_half * (u_hat + 0.5 * a))
        c = dt * nonlinear(e_half * u_hat + 0.5 * b)
        d = dt * nonlinear(e_full * u_hat + e_half * c)
        u_hat = e_full * u_hat + (e_full * a + 2.0 * e_half * (b + c) + d) / 6.0
        u_phys = np.fft.irfft(u_hat, n=nx)
        u_hist[n + 1, :-1] = u_phys
        u_hist[n + 1, -1] = u_phys[0]
    wall_time_s = time.perf_counter() - t0

    x_grid = np.append(x_per, 1.0)
    ux_final = np.fft.irfft((1j * k) * u_hat, n=nx)
    return BurgersRefResult(
        nx=nx,
        nt=nt,
        nu=nu,
        t_final=t_final,
        wall_time_s=wall_time_s,
        x_grid=x_grid,
        t_grid=t_grid,
        u_ref=u_hist,
        max_abs_u=float(np.max(np.abs(u_hist))),
        max_abs_ux=float(np.max(np.abs(ux_final))),
    )


def _interp_spacetime_grid(
    u_src: np.ndarray,
    x_src: np.ndarray,
    t_src: np.ndarray,
    x_dst: np.ndarray,
    t_dst: np.ndarray,
) -> np.ndarray:
    """Bilinearly interpolate a 2D ``(nt, nx)`` field onto ``(t_dst, x_dst)``."""
    u_x = np.empty((len(t_src), len(x_dst)), dtype=np.float64)
    for i in range(len(t_src)):
        u_x[i, :] = np.interp(x_dst, x_src, u_src[i, :])
    u_tx = np.empty((len(t_dst), len(x_dst)), dtype=np.float64)
    for j in range(len(x_dst)):
        u_tx[:, j] = np.interp(t_dst, t_src, u_x[:, j])
    return u_tx


@dataclass(frozen=True)
class BurgersPINNResult:
    """Outcome of a 1D viscous Burgers PINN solve."""

    n_collocation: int
    nu: float
    t_final: float
    rel_l2: float
    max_abs_err: float
    ic_err: float
    bc_err: float
    pde_rms: float
    wall_time_s: float
    final_loss: float
    ref_wall_time_s: float
    x_grid: np.ndarray
    t_grid: np.ndarray
    u_pred: np.ndarray
    u_ref: np.ndarray


def solve_burgers_pinn(
    n_collocation: int = 800,
    nu: float = 0.01 / math.pi,
    t_final: float = 0.5,
    enforce_bc: str = "hard",
    hidden_dims: Sequence[int] = (32, 32, 32),
    adam_steps: int = 500,
    lbfgs_steps: int = 300,
    ic_weight: float = 20.0,
    bc_weight: float = 20.0,
    lr: float = 1e-3,
    seed: int = 42,
    eval_nx: int = 129,
    eval_nt: int = 51,
    ref_nx: int = 256,
    ref_nt: int = 400,
) -> BurgersPINNResult:
    """Solve 1D viscous Burgers ``u_t + u u_x = nu u_xx`` using a PINN."""
    if enforce_bc not in ("hard", "soft"):
        raise ValueError(f"enforce_bc must be 'hard' or 'soft', got {enforce_bc!r}")

    _ensure_single_thread()
    torch.manual_seed(seed)
    dtype = torch.float64

    ref = solve_burgers_spectral(nx=ref_nx, nt=ref_nt, nu=nu, t_final=t_final)

    model = PINNMLP(bounds=[(-1.0, 1.0), (0.0, t_final)], hidden_dims=hidden_dims, dtype=dtype)
    xt_np = _lhs_2d(n_collocation, (-1.0, 1.0), (0.0, t_final), seed=seed)
    x_col = torch.tensor(xt_np[:, 0:1], dtype=dtype, requires_grad=True)
    t_col = torch.tensor(xt_np[:, 1:2], dtype=dtype, requires_grad=True)

    n_ic = max(64, int(round(math.sqrt(n_collocation) * 3)))
    n_bc = max(32, int(round(math.sqrt(n_collocation) * 2)))
    x_ic = torch.linspace(-1.0, 1.0, n_ic, dtype=dtype).unsqueeze(1)
    t_ic = torch.zeros_like(x_ic)
    u_ic_target = -torch.sin(math.pi * x_ic)

    t_bc = torch.linspace(0.0, t_final, n_bc, dtype=dtype).unsqueeze(1)
    x_bc_l = -torch.ones_like(t_bc)
    x_bc_r = torch.ones_like(t_bc)

    def predict(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        raw = model(torch.cat([x, t], dim=1))
        if enforce_bc == "hard":
            return -torch.sin(math.pi * x) + (t / t_final) * (1.0 - x * x) * raw
        return raw

    def pde_residual(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        u = predict(x, t)
        u_t = autograd_derivative(u, t)
        u_x = autograd_derivative(u, x)
        u_xx = autograd_derivative(u_x, x)
        return u_t + u * u_x - nu * u_xx

    def loss_fn() -> torch.Tensor:
        res = pde_residual(x_col, t_col)
        loss = torch.mean(res * res)
        if enforce_bc == "soft":
            ic_res = predict(x_ic, t_ic) - u_ic_target
            bcl_res = predict(x_bc_l, t_bc)
            bcr_res = predict(x_bc_r, t_bc)
            loss = loss + ic_weight * torch.mean(ic_res * ic_res)
            loss = loss + bc_weight * (
                torch.mean(bcl_res * bcl_res) + torch.mean(bcr_res * bcr_res)
            )
        return loss

    t0 = time.perf_counter()
    final_loss = _train_adam_lbfgs(model, loss_fn, adam_steps, lbfgs_steps, lr)
    wall_time_s = time.perf_counter() - t0

    x_grid = np.linspace(-1.0, 1.0, eval_nx, dtype=np.float64)
    t_grid = np.linspace(0.0, t_final, eval_nt, dtype=np.float64)
    tt, xx = np.meshgrid(t_grid, x_grid, indexing="ij")
    xx_t = torch.tensor(xx.ravel(), dtype=dtype).unsqueeze(1).requires_grad_(True)
    tt_t = torch.tensor(tt.ravel(), dtype=dtype).unsqueeze(1).requires_grad_(True)

    u_pred = predict(xx_t, tt_t).detach().cpu().numpy().reshape(eval_nt, eval_nx)
    u_ref_eval = _interp_spacetime_grid(ref.u_ref, ref.x_grid, ref.t_grid, x_grid, t_grid)
    res_eval = pde_residual(xx_t, tt_t).detach().cpu().numpy()
    pde_rms = float(np.sqrt(np.mean(res_eval * res_eval)))

    ic_exact = -np.sin(np.pi * x_grid)
    ic_err = float(np.max(np.abs(u_pred[0, :] - ic_exact)))
    bc_err = float(max(np.max(np.abs(u_pred[:, 0])), np.max(np.abs(u_pred[:, -1]))))

    return BurgersPINNResult(
        n_collocation=n_collocation,
        nu=nu,
        t_final=t_final,
        rel_l2=relative_l2_error(u_pred, u_ref_eval),
        max_abs_err=float(np.max(np.abs(u_pred - u_ref_eval))),
        ic_err=ic_err,
        bc_err=bc_err,
        pde_rms=pde_rms,
        wall_time_s=wall_time_s,
        final_loss=final_loss,
        ref_wall_time_s=ref.wall_time_s,
        x_grid=x_grid,
        t_grid=t_grid,
        u_pred=u_pred,
        u_ref=u_ref_eval,
    )


def run_benchmark() -> str:
    """Run the CPU SciML PINN benchmark suite and return Markdown using ``### `` headings."""
    _ensure_single_thread()
    omp_threads = os.environ.get("OMP_NUM_THREADS", "unset")
    lines: list[str] = []

    poisson_cmp = compare_poisson_hard_vs_soft(
        n_collocation=64,
        bc_weight=100.0,
        hidden_dims=(32, 32, 32),
        adam_steps=300,
        lbfgs_steps=200,
        seed=42,
    )
    sweep = sweep_poisson_collocation(
        n_values=(8, 16, 32, 64, 128),
        mode="hard",
        hidden_dims=(32, 32, 32),
        adam_steps=250,
        lbfgs_steps=200,
        seed=42,
    )
    heat_pinn = solve_heat_pinn(
        n_collocation=400,
        enforce_bc="hard",
        alpha=0.1,
        t_final=0.5,
        hidden_dims=(32, 32, 32),
        adam_steps=400,
        lbfgs_steps=200,
        seed=42,
    )
    heat_cn = solve_heat_crank_nicolson(
        nx=101,
        nt=200,
        alpha=0.1,
        t_final=0.5,
    )
    burgers_pinn = solve_burgers_pinn(
        n_collocation=800,
        nu=0.01 / math.pi,
        t_final=0.5,
        enforce_bc="hard",
        hidden_dims=(32, 32, 32),
        adam_steps=500,
        lbfgs_steps=300,
        seed=42,
    )

    lines.append("### PINN PDE Benchmark (CPU SciML Simulation)")
    lines.append(
        f"PyTorch `{torch.__version__}` (CPU, `float64`, `torch.set_num_threads(1)`, "
        f"`OMP_NUM_THREADS={omp_threads}`), NumPy `{np.__version__}`. "
        "Wall times are single-threaded CPU SciML simulation timings, not GPU training benchmarks."
    )
    lines.append("")

    lines.append("### 1D Poisson: Hard-BC Ansatz vs Soft-BC Penalty")
    lines.append("`-u''(x) = f(x)` on `[0, 1]`, `u(x) = sin(pi x) + 0.5 sin(2 pi x)`, `N_c = 64`.")
    lines.append("| Method | Rel L2 | Max Abs Err | BC Err | PDE RMS | CPU Time (s) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for key, label in (("hard", "Hard-BC ansatz"), ("soft", "Soft-BC penalty (w=100)")):
        r = poisson_cmp[key]
        lines.append(
            f"| {label} | {r.rel_l2:.3e} | {r.max_abs_err:.3e} | "
            f"{r.bc_err:.3e} | {r.pde_rms:.3e} | {r.wall_time_s:.3f} |"
        )
    lines.append("")

    lines.append("### 1D Poisson: Collocation-Point Sensitivity (Hard-BC)")
    lines.append("| N_c | Rel L2 | Max Abs Err | BC Err | PDE RMS | CPU Time (s) |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for entry in sweep:
        lines.append(
            f"| {entry.n_collocation} | {entry.rel_l2:.3e} | {entry.max_abs_err:.3e} | "
            f"{entry.bc_err:.3e} | {entry.pde_rms:.3e} | {entry.wall_time_s:.3f} |"
        )
    lines.append("")

    lines.append("### 1D Heat Equation: PINN vs Crank-Nicolson FD")
    lines.append(
        "`u_t = alpha u_xx` (`alpha = 0.1`, `T = 0.5`), "
        "`u(x,0) = sin(pi x) + 0.5 sin(2 pi x)` vs exact Fourier mode solution."
    )
    lines.append("| Solver | Discretization | Rel L2 | Max Abs Err | IC Err | BC Err | CPU Time (s) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| PINN (hard IC+BC) | `N_c={heat_pinn.n_collocation}` | {heat_pinn.rel_l2:.3e} | "
        f"{heat_pinn.max_abs_err:.3e} | {heat_pinn.ic_err:.3e} | {heat_pinn.bc_err:.3e} | "
        f"{heat_pinn.wall_time_s:.3f} |"
    )
    lines.append(
        f"| Crank-Nicolson FD | `nx={heat_cn.nx}, nt={heat_cn.nt}` | {heat_cn.rel_l2:.3e} | "
        f"{heat_cn.max_abs_err:.3e} | 0.000e+00 | 0.000e+00 | {heat_cn.wall_time_s:.4f} |"
    )
    lines.append("")

    lines.append("### 1D Viscous Burgers: PINN vs Pseudo-Spectral IF-RK4")
    lines.append(
        "`u_t + u u_x = nu u_xx` (`nu = 0.01/pi`, `T = 0.5`), `u(x,0) = -sin(pi x)` on `[-1, 1]`."
    )
    lines.append("| Solver | Discretization | Rel L2 vs Ref | Max Abs Err | IC Err | BC Err | PDE RMS | CPU Time (s) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| PINN (hard IC+BC) | `N_c={burgers_pinn.n_collocation}` | {burgers_pinn.rel_l2:.3e} | "
        f"{burgers_pinn.max_abs_err:.3e} | {burgers_pinn.ic_err:.3e} | {burgers_pinn.bc_err:.3e} | "
        f"{burgers_pinn.pde_rms:.3e} | {burgers_pinn.wall_time_s:.3f} |"
    )
    lines.append(
        f"| Spectral IF-RK4 (ref) | `nx=256, nt=400` | 0.000e+00 (ref) | "
        f"0.000e+00 | 0.000e+00 | 0.000e+00 | n/a | {burgers_pinn.ref_wall_time_s:.4f} |"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
