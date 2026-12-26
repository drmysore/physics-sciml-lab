"""Diffusion (DDPM) vs Conditional Flow Matching / Rectified Flow on 2D phase space.

Single-threaded CPU numerical/SciML reference module (`OMP_NUM_THREADS=1`,
`torch.set_num_threads(1)`). Not GPU kernel timings.

Provides:
1. Two 2D physical phase-space target distributions with exact analytical
   Hamiltonians and energy gradients:
   - Double-well Boltzmann equilibrium: ``p(q, p) propto exp(-beta * H(q, p))``,
     with ``H(q, p) = p^2 / (2m) + a * (q^2 - q0^2)^2``.
   - Nonlinear-pendulum constant-energy ring shell: ``H(q, p) = E0``,
     with ``H(q, p) = p^2 / (2 m l^2) + m g l * (1 - cos(q))`` sampled along
     the exact microcanonical invariant measure (uniform in orbit time).
2. Parameter-matched time-conditioned MLP generative models:
   - **DDPM**: linear and cosine beta schedules, epsilon prediction, strided
     reverse ancestral sampling with exact NFE accounting.
   - **Conditional Flow Matching / Rectified Flow**: linear interpolant
     ``x_t = (1 - t) x_0 + t x_1``, straight-line velocity field
     ``v_theta(x_t, t)``, Euler and RK2 (midpoint) ODE sampling with exact
     NFE accounting (odd NFE for RK2 finishes with one Euler step).
3. Optional physics-guidance term (energy-shell gradient steering) descending
   ``0.5 * (H(x_hat_0) - E_target)^2`` during sampling.
4. Exact 2D sliced-Wasserstein-1 distance (``SW1``) via uniform angular
   projections (and general random spherical projections), plus energy-shell
   error metrics across sampling budgets ``NFE in {4, 10, 25, 50, 100}``.
5. ``run_benchmark() -> str`` using ``### `` headings only.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
import torch
from torch import nn

ScheduleName = Literal["linear", "cosine"]
FMMethod = Literal["euler", "rk2"]

NFE_BUDGETS: tuple[int, ...] = (4, 10, 25, 50, 100)


# ---------------------------------------------------------------------------
# 2D physical phase-space distributions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DoubleWellBoltzmann:
    """2D double-well Boltzmann equilibrium p(q, p) propto exp(-beta * H(q, p)).

    H(q, p) = p^2 / (2 * mass) + barrier * (q^2 - well_pos^2)^2 / well_pos^4.
    With default ``well_pos=1.0, barrier=1.0, mass=1.0, beta=2.0``, the two
    potential minima sit at ``q = +-1.0``, the saddle barrier at ``q = 0`` has
    height ``barrier``, and ``beta * barrier = 2.0`` yields a crisp bimodal
    density with near-unit marginal variance in both ``q`` and ``p``.
    """

    mass: float = 1.0
    barrier: float = 1.0
    well_pos: float = 1.0
    beta: float = 2.0
    name: str = "double_well_boltzmann"

    def potential_np(self, q: np.ndarray) -> np.ndarray:
        """Potential energy V(q)."""
        r = (q * q - self.well_pos * self.well_pos) / (self.well_pos * self.well_pos)
        return self.barrier * r * r

    def hamiltonian_np(self, x: np.ndarray) -> np.ndarray:
        """Total energy H(q, p) for x with shape (..., 2)."""
        q = x[..., 0]
        p = x[..., 1]
        return 0.5 * (p * p) / self.mass + self.potential_np(q)

    def energy_grad_np(self, x: np.ndarray) -> np.ndarray:
        """Gradient [dH/dq, dH/dp] for x with shape (..., 2)."""
        q = x[..., 0]
        p = x[..., 1]
        w2 = self.well_pos * self.well_pos
        dhdq = 4.0 * self.barrier * q * (q * q - w2) / (w2 * w2)
        dhdp = p / self.mass
        return np.stack([dhdq, dhdp], axis=-1)

    def hamiltonian_torch(self, x: torch.Tensor) -> torch.Tensor:
        """Total energy H(q, p) in PyTorch."""
        q = x[..., 0]
        p = x[..., 1]
        w2 = self.well_pos * self.well_pos
        r = (q * q - w2) / w2
        return 0.5 * (p * p) / self.mass + self.barrier * r * r

    def energy_grad_torch(self, x: torch.Tensor) -> torch.Tensor:
        """Exact gradient [dH/dq, dH/dp] in PyTorch."""
        q = x[..., 0]
        p = x[..., 1]
        w2 = self.well_pos * self.well_pos
        dhdq = 4.0 * self.barrier * q * (q * q - w2) / (w2 * w2)
        dhdp = p / self.mass
        return torch.stack([dhdq, dhdp], axis=-1)

    def log_prob_unnormalized_np(self, x: np.ndarray) -> np.ndarray:
        """Unnormalized log density -beta * H(q, p)."""
        return -self.beta * self.hamiltonian_np(x)

    def sample(self, n_samples: int, seed: int = 0) -> np.ndarray:
        """Exact i.i.d. samples via Gaussian momentum and rejection sampling on q."""
        rng = np.random.default_rng(seed)
        p_std = 1.0 / math.sqrt(self.beta * self.mass)
        p = rng.normal(loc=0.0, scale=p_std, size=n_samples)

        # Envelope for V(q): uniform box covers >99.9999% of Boltzmann mass.
        q_bound = self.well_pos * math.sqrt(1.0 + math.sqrt(18.0 / (self.beta * self.barrier)))
        q_bound = max(q_bound, 2.5 * self.well_pos)

        q_out: list[np.ndarray] = []
        collected = 0
        batch = max(4 * n_samples, 2048)
        while collected < n_samples:
            q_cand = rng.uniform(-q_bound, q_bound, size=batch)
            accept_prob = np.exp(-self.beta * self.potential_np(q_cand))
            keep = rng.random(size=batch) < accept_prob
            accepted = q_cand[keep]
            if accepted.size > 0:
                q_out.append(accepted)
                collected += accepted.size

        q = np.concatenate(q_out, axis=0)[:n_samples]
        return np.stack([q, p], axis=-1).astype(np.float32)


@dataclass(frozen=True)
class PendulumEnergyShell:
    """2D nonlinear-pendulum constant-energy ring shell H(q, p) = E0.

    H(q, p) = p^2 / (2 * m * l^2) + m * g * l * (1 - cos(q)).
    With ``E0 < 2 * m * g * l`` (below the separatrix), the level set is a
    closed anharmonic libration ring. Samples are drawn uniformly in orbit time
    along the Hamiltonian flow (exact microcanonical invariant measure).
    """

    mass: float = 1.0
    length: float = 1.0
    gravity: float = 1.0
    energy: float = 1.4
    energy_noise_std: float = 0.0
    name: str = "pendulum_energy_shell"

    def __post_init__(self) -> None:
        separatrix = 2.0 * self.mass * self.gravity * self.length
        if not (0.0 < self.energy < separatrix):
            raise ValueError(
                f"Pendulum shell energy E0={self.energy} must lie in (0, {separatrix})."
            )

    @property
    def inertia(self) -> float:
        return self.mass * self.length * self.length

    @property
    def mgl(self) -> float:
        return self.mass * self.gravity * self.length

    @property
    def q_max(self) -> float:
        return math.acos(1.0 - self.energy / self.mgl)

    def hamiltonian_np(self, x: np.ndarray) -> np.ndarray:
        """Total energy H(q, p) for x with shape (..., 2)."""
        q = x[..., 0]
        p = x[..., 1]
        return 0.5 * (p * p) / self.inertia + self.mgl * (1.0 - np.cos(q))

    def energy_grad_np(self, x: np.ndarray) -> np.ndarray:
        """Gradient [dH/dq, dH/dp] for x with shape (..., 2)."""
        q = x[..., 0]
        p = x[..., 1]
        dhdq = self.mgl * np.sin(q)
        dhdp = p / self.inertia
        return np.stack([dhdq, dhdp], axis=-1)

    def hamiltonian_torch(self, x: torch.Tensor) -> torch.Tensor:
        """Total energy H(q, p) in PyTorch."""
        q = x[..., 0]
        p = x[..., 1]
        return 0.5 * (p * p) / self.inertia + self.mgl * (1.0 - torch.cos(q))

    def energy_grad_torch(self, x: torch.Tensor) -> torch.Tensor:
        """Exact gradient [dH/dq, dH/dp] in PyTorch."""
        q = x[..., 0]
        p = x[..., 1]
        dhdq = self.mgl * torch.sin(q)
        dhdp = p / self.inertia
        return torch.stack([dhdq, dhdp], axis=-1)

    def _libration_period(self, energy: float) -> float:
        """Exact nonlinear pendulum period via AGM complete elliptic integral K(k^2)."""
        k2 = energy / (2.0 * self.mgl)
        a = 1.0
        b = math.sqrt(max(1.0 - k2, 1e-15))
        for _ in range(32):
            a_next = 0.5 * (a + b)
            b_next = math.sqrt(a * b)
            a, b = a_next, b_next
            if abs(a - b) < 1e-15:
                break
        k_val = 0.5 * math.pi / a
        omega0 = math.sqrt(self.gravity / self.length)
        return 4.0 * k_val / omega0

    def _trace_orbit(self, energy: float, n_grid: int = 2048) -> np.ndarray:
        """Trace one closed period with RK4 in float64 to sub-1e-10 energy accuracy."""
        period = self._libration_period(energy)
        dt = period / n_grid
        q = math.acos(1.0 - energy / self.mgl)
        p = 0.0
        inv_i = 1.0 / self.inertia
        mgl = self.mgl

        def rhs(qi: float, pi: float) -> tuple[float, float]:
            return pi * inv_i, -mgl * math.sin(qi)

        traj = np.empty((n_grid + 1, 2), dtype=np.float64)
        traj[0, 0] = q
        traj[0, 1] = p
        for i in range(n_grid):
            k1q, k1p = rhs(q, p)
            k2q, k2p = rhs(q + 0.5 * dt * k1q, p + 0.5 * dt * k1p)
            k3q, k3p = rhs(q + 0.5 * dt * k2q, p + 0.5 * dt * k2p)
            k4q, k4p = rhs(q + dt * k3q, p + dt * k3p)
            q += (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
            p += (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            traj[i + 1, 0] = q
            traj[i + 1, 1] = p
        return traj

    def sample(self, n_samples: int, seed: int = 0) -> np.ndarray:
        """Sample exact microcanonical invariant measure on H(q, p) = E0."""
        rng = np.random.default_rng(seed)
        if self.energy_noise_std == 0.0:
            n_grid = 2048
            orbit = self._trace_orbit(self.energy, n_grid=n_grid)
            phase = rng.uniform(0.0, n_grid, size=n_samples)
            idx0 = np.floor(phase).astype(np.int64)
            frac = (phase - idx0)[:, None]
            pts = (1.0 - frac) * orbit[idx0] + frac * orbit[idx0 + 1]
            # Radial projection onto exact energy shell removes linear interp sag.
            for _ in range(2):
                e_err = self.hamiltonian_np(pts) - self.energy
                grad = self.energy_grad_np(pts)
                denom = np.sum(grad * grad, axis=-1, keepdims=True) + 1e-12
                pts = pts - (e_err[:, None] / denom) * grad
            return pts.astype(np.float32)

        # Thin shell: sample slightly perturbed energies around E0 and project.
        pts = self.sample_exact_shell(n_samples, seed=seed)
        separatrix = 2.0 * self.mgl
        target_e = np.clip(
            self.energy + rng.normal(0.0, self.energy_noise_std, size=n_samples),
            0.05 * self.mgl,
            0.98 * separatrix,
        )
        pts64 = pts.astype(np.float64)
        for _ in range(3):
            e_err = self.hamiltonian_np(pts64) - target_e
            grad = self.energy_grad_np(pts64)
            denom = np.sum(grad * grad, axis=-1, keepdims=True) + 1e-12
            pts64 = pts64 - (e_err[:, None] / denom) * grad
        return pts64.astype(np.float32)

    def sample_exact_shell(self, n_samples: int, seed: int = 0) -> np.ndarray:
        """Sample strictly on H(q, p) = E0 regardless of energy_noise_std."""
        return PendulumEnergyShell(
            mass=self.mass,
            length=self.length,
            gravity=self.gravity,
            energy=self.energy,
            energy_noise_std=0.0,
        ).sample(n_samples, seed=seed)


PhaseSpaceDist = DoubleWellBoltzmann | PendulumEnergyShell


@dataclass(frozen=True)
class DataStandardizer:
    """Affine per-coordinate normalization shared identically by DDPM and FM."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def from_samples(cls, samples: np.ndarray) -> DataStandardizer:
        mean = samples.mean(axis=0).astype(np.float32)
        std = np.maximum(samples.std(axis=0), 1e-6).astype(np.float32)
        return cls(mean=mean, std=std)

    def normalize_torch(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, dtype=x.dtype, device=x.device)
        std = torch.as_tensor(self.std, dtype=x.dtype, device=x.device)
        return (x - mean) / std

    def denormalize_torch(self, x_norm: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, dtype=x_norm.dtype, device=x_norm.device)
        std = torch.as_tensor(self.std, dtype=x_norm.dtype, device=x_norm.device)
        return x_norm * std + mean

    def normalize_np(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def denormalize_np(self, x_norm: np.ndarray) -> np.ndarray:
        return (x_norm * self.std + self.mean).astype(np.float32)


# ---------------------------------------------------------------------------
# Metrics: exact sliced-Wasserstein-1 (SW1) and energy-shell errors
# ---------------------------------------------------------------------------


def wasserstein_1d_exact(u: np.ndarray, v: np.ndarray) -> float:
    """Exact 1D Wasserstein-1 distance between two empirical point sets."""
    a = np.sort(np.asarray(u, dtype=np.float64).ravel())
    b = np.sort(np.asarray(v, dtype=np.float64).ravel())
    n, m = a.size, b.size
    if n == 0 or m == 0:
        raise ValueError("Empirical distributions must be non-empty.")
    if n == m:
        return float(np.mean(np.abs(a - b)))

    # General exact CDF L1 integral over merged knots.
    all_vals = np.sort(np.concatenate([a, b]))
    deltas = np.diff(all_vals)
    if deltas.size == 0:
        return 0.0
    mids = all_vals[:-1]
    cdf_a = np.searchsorted(a, mids, side="right") / float(n)
    cdf_b = np.searchsorted(b, mids, side="right") / float(m)
    return float(np.sum(np.abs(cdf_a - cdf_b) * deltas))


def sliced_wasserstein_1(
    x: np.ndarray,
    y: np.ndarray,
    n_projections: int = 128,
    uniform_2d: bool = True,
    seed: int = 0,
) -> float:
    """Exact sliced-Wasserstein-1 distance (SW1) between empirical clouds.

    For 2D clouds with ``uniform_2d=True`` (default), uses uniformly spaced
    angles in ``[0, pi)`` for deterministic, zero-variance angular quadrature.
    For general dimensions, draws random unit vectors on ``S^{d-1}``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 2 or y_arr.ndim != 2 or x_arr.shape[1] != y_arr.shape[1]:
        raise ValueError(
            f"Expected 2D arrays with matching feature dims, got {x_arr.shape} and {y_arr.shape}."
        )
    dim = x_arr.shape[1]
    if dim == 2 and uniform_2d:
        angles = np.linspace(0.0, math.pi, num=n_projections, endpoint=False)
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=0)  # (2, L)
    else:
        rng = np.random.default_rng(seed)
        dirs = rng.normal(size=(dim, n_projections))
        dirs /= np.linalg.norm(dirs, axis=0, keepdims=True)

    proj_x = x_arr @ dirs  # (N, L)
    proj_y = y_arr @ dirs  # (M, L)
    if x_arr.shape[0] == y_arr.shape[0]:
        sx = np.sort(proj_x, axis=0)
        sy = np.sort(proj_y, axis=0)
        return float(np.mean(np.abs(sx - sy)))

    total = 0.0
    for k in range(n_projections):
        total += wasserstein_1d_exact(proj_x[:, k], proj_y[:, k])
    return float(total / n_projections)


def energy_shell_error(
    samples: np.ndarray,
    dist: PhaseSpaceDist,
    ref_samples: np.ndarray | None = None,
) -> float:
    """Mean energy-shell error for a phase-space distribution.

    - For ``PendulumEnergyShell``: exact ``mean(|H(x) - E0|)``.
    - For ``DoubleWellBoltzmann``: exact 1D Wasserstein-1 distance between
      generated energies ``H(x)`` and reference equilibrium energies ``H(x_ref)``.
    """
    e_gen = dist.hamiltonian_np(np.asarray(samples, dtype=np.float64))
    if isinstance(dist, PendulumEnergyShell):
        return float(np.mean(np.abs(e_gen - dist.energy)))
    if ref_samples is None:
        raise ValueError("ref_samples is required for DoubleWellBoltzmann energy error.")
    e_ref = dist.hamiltonian_np(np.asarray(ref_samples, dtype=np.float64))
    return wasserstein_1d_exact(e_gen, e_ref)


def well_balance_error(samples: np.ndarray) -> float:
    """Absolute deviation |P(q > 0) - 0.5| for symmetric double-well balance."""
    frac_pos = float(np.mean(np.asarray(samples)[:, 0] > 0.0))
    return abs(frac_pos - 0.5)


# ---------------------------------------------------------------------------
# Shared time-conditioned neural backbone (identical param count for DDPM & FM)
# ---------------------------------------------------------------------------


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding mapping scalar time t in [0, 1] to R^{dim}."""

    def __init__(self, dim: int = 32, max_freq: float = 10.0) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"SinusoidalTimeEmbedding dim must be even, got {dim}.")
        half = dim // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(max_freq), half)) * (2.0 * math.pi)
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: shape (B,) or (B, 1)
        t_col = t.reshape(-1, 1)
        args = t_col * self.freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class TimeConditionedMLP(nn.Module):
    """Parameter-matched MLP predicting epsilon(x_t, t) or v(x_t, t)."""

    def __init__(
        self,
        data_dim: int = 2,
        hidden_dim: int = 128,
        n_hidden: int = 3,
        time_emb_dim: int = 32,
    ) -> None:
        super().__init__()
        self.time_emb = SinusoidalTimeEmbedding(dim=time_emb_dim)
        layers: list[nn.Module] = [nn.Linear(data_dim + time_emb_dim, hidden_dim), nn.SiLU()]
        for _ in range(n_hidden - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.SiLU())
        layers.append(nn.Linear(hidden_dim, data_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = self.time_emb(t)
        return self.net(torch.cat([x, emb], dim=-1))


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Physics-guidance helper (energy-shell gradient steering)
# ---------------------------------------------------------------------------


def _energy_shell_guidance_grad_norm(
    x_hat0_norm: torch.Tensor,
    energy_fn: Callable[[torch.Tensor], torch.Tensor],
    energy_grad_fn: Callable[[torch.Tensor], torch.Tensor],
    target_energy: float,
    standardizer: DataStandardizer,
    max_grad_norm: float = 5.0,
) -> torch.Tensor:
    """Compute clipped gradient of 0.5 * (H(x_hat0) - E_target)^2 wrt x_hat0_norm."""
    x_phys = standardizer.denormalize_torch(x_hat0_norm)
    e_val = energy_fn(x_phys)  # (B,)
    e_err = (e_val - target_energy).unsqueeze(-1)  # (B, 1)
    grad_phys = energy_grad_fn(x_phys)  # (B, 2)
    # Chain rule: dH/dx_norm = dH/dx_phys * std.
    std = torch.as_tensor(standardizer.std, dtype=x_phys.dtype, device=x_phys.device)
    g = e_err * (grad_phys * std)
    norms = torch.linalg.norm(g, dim=-1, keepdim=True)
    scale = torch.clamp(max_grad_norm / (norms + 1e-12), max=1.0)
    return g * scale


# ---------------------------------------------------------------------------
# Model 1: DDPM (linear & cosine noise schedules, epsilon prediction)
# ---------------------------------------------------------------------------


class NoiseSchedule:
    """Discrete DDPM variance schedule (linear or Nichol-Dhariwal cosine)."""

    def __init__(
        self,
        num_timesteps: int = 1000,
        schedule: ScheduleName = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        cosine_s: float = 0.008,
    ) -> None:
        if schedule not in ("linear", "cosine"):
            raise ValueError(f"Unknown DDPM schedule '{schedule}'.")
        self.num_timesteps = num_timesteps
        self.schedule: ScheduleName = schedule

        if schedule == "linear":
            betas = np.linspace(beta_start, beta_end, num_timesteps, dtype=np.float64)
            alphas = 1.0 - betas
            alpha_bars = np.cumprod(alphas)
        else:
            steps = np.arange(num_timesteps + 1, dtype=np.float64)
            t = steps / num_timesteps
            f = np.cos(((t + cosine_s) / (1.0 + cosine_s)) * (0.5 * math.pi)) ** 2
            alpha_bars_full = f / f[0]
            betas = 1.0 - (alpha_bars_full[1:] / alpha_bars_full[:-1])
            betas = np.clip(betas, 1e-6, 0.999)
            alphas = 1.0 - betas
            alpha_bars = np.cumprod(alphas)

        self.betas = torch.tensor(betas, dtype=torch.float32)
        self.alphas = torch.tensor(alphas, dtype=torch.float32)
        self.alpha_bars = torch.tensor(alpha_bars, dtype=torch.float32)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

    def timestep_sequence(self, nfe: int) -> np.ndarray:
        """Strictly increasing integer timestep indices of length ``nfe``."""
        if nfe < 1 or nfe > self.num_timesteps:
            raise ValueError(f"nfe must be in [1, {self.num_timesteps}], got {nfe}.")
        if nfe == self.num_timesteps:
            return np.arange(self.num_timesteps, dtype=np.int64)
        seq = np.linspace(0, self.num_timesteps - 1, num=nfe)
        seq_int = np.rint(seq).astype(np.int64)
        # Ensure strictly increasing indices for non-degenerate strided steps.
        seq_int[0] = 0
        seq_int[-1] = self.num_timesteps - 1
        for i in range(1, nfe):
            if seq_int[i] <= seq_int[i - 1]:
                seq_int[i] = seq_int[i - 1] + 1
        return seq_int


class DDPMModel:
    """DDPM epsilon-prediction model with strided reverse ancestral sampling."""

    def __init__(
        self,
        net: TimeConditionedMLP,
        schedule: NoiseSchedule,
        standardizer: DataStandardizer,
    ) -> None:
        self.net = net
        self.schedule = schedule
        self.standardizer = standardizer

    def _t_normalized(self, idx: torch.Tensor) -> torch.Tensor:
        return idx.float() / float(self.schedule.num_timesteps - 1)

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        nfe: int = 50,
        seed: int = 0,
        guidance_scale: float = 0.0,
        energy_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        energy_grad_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        target_energy: float | None = None,
        clip_x0: float = 6.0,
    ) -> tuple[np.ndarray, int]:
        """Generate samples using reverse ancestral sampling with exact NFE.

        When ``guidance_scale > 0`` and energy functions + ``target_energy`` are
        provided, applies energy-shell gradient steering on the predicted clean
        state ``x_hat_0`` at each step.
        """
        self.net.eval()
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn((n_samples, 2), generator=gen, dtype=torch.float32)

        seq = self.schedule.timestep_sequence(nfe)
        ab_all = self.schedule.alpha_bars
        actual_nfe = 0

        use_guidance = (
            guidance_scale > 0.0
            and energy_fn is not None
            and energy_grad_fn is not None
            and target_energy is not None
        )

        for k in range(len(seq) - 1, -1, -1):
            t_idx = int(seq[k])
            t_prev = int(seq[k - 1]) if k > 0 else -1
            t_tensor = torch.full((n_samples,), t_idx, dtype=torch.long)
            t_norm = self._t_normalized(t_tensor)

            eps_pred = self.net(x, t_norm)
            actual_nfe += 1

            ab_t = ab_all[t_idx]
            ab_prev = ab_all[t_prev] if t_prev >= 0 else torch.tensor(1.0)
            alpha_step = ab_t / ab_prev
            beta_step = torch.clamp(1.0 - alpha_step, min=1e-7, max=0.9999)

            sqrt_one_minus_ab = torch.sqrt(torch.clamp(1.0 - ab_t, min=1e-8))
            sqrt_ab = torch.sqrt(torch.clamp(ab_t, min=1e-8))

            # Estimate clean state x_hat_0 and compute the exact DDPM posterior mean
            # (Ho et al. 2020, Eq. 7). This is algebraically equivalent to the
            # epsilon form when unclipped, and avoids 1/sqrt(alpha_step) blowup
            # on cosine schedules at small NFE when alpha_bar_T is tiny.
            x0_hat = torch.clamp((x - sqrt_one_minus_ab * eps_pred) / sqrt_ab, -clip_x0, clip_x0)
            one_minus_ab_t = torch.clamp(1.0 - ab_t, min=1e-8)
            coef1 = torch.sqrt(ab_prev) * beta_step / one_minus_ab_t
            coef2 = torch.sqrt(torch.clamp(alpha_step, min=1e-8)) * (1.0 - ab_prev) / one_minus_ab_t
            mean = coef1 * x0_hat + coef2 * x

            if k > 0:
                post_var = beta_step * (1.0 - ab_prev) / torch.clamp(1.0 - ab_t, min=1e-8)
                noise = torch.randn((n_samples, 2), generator=gen, dtype=torch.float32)
                x = mean + torch.sqrt(torch.clamp(post_var, min=0.0)) * noise
            else:
                x = mean

            if use_guidance:
                assert energy_fn is not None and energy_grad_fn is not None
                assert target_energy is not None
                # Ramp steering weight smoothly as noise vanishes (t -> 0).
                w_t = float(ab_prev.item())
                g = _energy_shell_guidance_grad_norm(
                    x0_hat if k > 0 else x,
                    energy_fn=energy_fn,
                    energy_grad_fn=energy_grad_fn,
                    target_energy=target_energy,
                    standardizer=self.standardizer,
                )
                step_scale = guidance_scale * (w_t / max(len(seq), 1) * 4.0)
                if k == 0:
                    step_scale = guidance_scale * 0.25
                x = x - step_scale * g

        x_phys = self.standardizer.denormalize_torch(x)
        return x_phys.numpy(), actual_nfe


def train_ddpm(
    data: np.ndarray,
    schedule_name: ScheduleName = "cosine",
    num_timesteps: int = 1000,
    hidden_dim: int = 128,
    n_hidden: int = 3,
    time_emb_dim: int = 32,
    steps: int = 1200,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
    standardizer: DataStandardizer | None = None,
) -> tuple[DDPMModel, float, float]:
    """Train a DDPM epsilon-prediction model on 2D CPU data.

    Returns ``(model, final_loss, train_time_s)``.
    """
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    stdz = standardizer if standardizer is not None else DataStandardizer.from_samples(data)
    x_data = torch.tensor(stdz.normalize_np(data), dtype=torch.float32)
    n_data = x_data.shape[0]

    schedule = NoiseSchedule(num_timesteps=num_timesteps, schedule=schedule_name)
    net = TimeConditionedMLP(
        data_dim=data.shape[1],
        hidden_dim=hidden_dim,
        n_hidden=n_hidden,
        time_emb_dim=time_emb_dim,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    t0 = time.perf_counter()
    final_loss = float("nan")
    net.train()
    for _ in range(steps):
        idx = torch.as_tensor(rng.integers(0, n_data, size=batch_size), dtype=torch.long)
        x0 = x_data[idx]
        t_idx = torch.randint(0, num_timesteps, (batch_size,), dtype=torch.long)
        t_norm = t_idx.float() / float(num_timesteps - 1)
        eps = torch.randn_like(x0)

        sqrt_ab = schedule.sqrt_alpha_bars[t_idx].unsqueeze(-1)
        sqrt_1m_ab = schedule.sqrt_one_minus_alpha_bars[t_idx].unsqueeze(-1)
        xt = sqrt_ab * x0 + sqrt_1m_ab * eps

        eps_pred = net(xt, t_norm)
        loss = torch.mean((eps_pred - eps) ** 2)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lr_sched.step()
        final_loss = float(loss.item())

    train_time_s = time.perf_counter() - t0
    return DDPMModel(net=net, schedule=schedule, standardizer=stdz), final_loss, train_time_s


# ---------------------------------------------------------------------------
# Model 2: Conditional Flow Matching / Rectified Flow
# ---------------------------------------------------------------------------


class FlowMatchingModel:
    """Conditional Flow Matching / Rectified Flow ODE generative model.

    Interpolant: ``x_t = (1 - t) * x_0 + t * x_1`` with ``x_0 ~ p_data`` and
    ``x_1 ~ N(0, I)``. Target velocity: ``u_t = x_1 - x_0``.
    Sampling integrates backward from ``t = 1`` to ``t = 0`` via Euler or RK2
    (midpoint) with exact NFE accounting.
    """

    def __init__(self, net: TimeConditionedMLP, standardizer: DataStandardizer) -> None:
        self.net = net
        self.standardizer = standardizer

    def _velocity(
        self,
        x: torch.Tensor,
        t_scalar: float,
        guidance_scale: float,
        energy_fn: Callable[[torch.Tensor], torch.Tensor] | None,
        energy_grad_fn: Callable[[torch.Tensor], torch.Tensor] | None,
        target_energy: float | None,
    ) -> torch.Tensor:
        t_tensor = torch.full((x.shape[0],), t_scalar, dtype=x.dtype, device=x.device)
        v = self.net(x, t_tensor)
        if (
            guidance_scale > 0.0
            and energy_fn is not None
            and energy_grad_fn is not None
            and target_energy is not None
        ):
            # Straight-line clean-state estimate under Rectified Flow.
            x0_hat = x - t_scalar * v
            g = _energy_shell_guidance_grad_norm(
                x0_hat,
                energy_fn=energy_fn,
                energy_grad_fn=energy_grad_fn,
                target_energy=target_energy,
                standardizer=self.standardizer,
            )
            # Increase steering weight as trajectory approaches the data shell (t -> 0).
            w_t = 1.0 - 0.5 * t_scalar
            v = v + (guidance_scale * w_t) * g
        return v

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        nfe: int = 10,
        method: FMMethod = "euler",
        seed: int = 0,
        guidance_scale: float = 0.0,
        energy_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        energy_grad_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        target_energy: float | None = None,
    ) -> tuple[np.ndarray, int]:
        """Generate samples integrating t: 1 -> 0 with exact NFE count.

        - ``method="euler"``: ``nfe`` Euler steps of size ``dt = 1 / nfe``.
        - ``method="rk2"``: midpoint RK2 (2 NFEs per step). For odd ``nfe``,
          takes ``(nfe - 1) // 2`` RK2 steps followed by 1 Euler step so total
          function evaluations equal ``nfe`` exactly.
        """
        if nfe < 1:
            raise ValueError(f"nfe must be >= 1, got {nfe}.")
        if method not in ("euler", "rk2"):
            raise ValueError(f"Unknown Flow Matching method '{method}'.")

        self.net.eval()
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn((n_samples, 2), generator=gen, dtype=torch.float32)

        actual_nfe = 0
        if method == "euler":
            dt = 1.0 / float(nfe)
            for i in range(nfe):
                t = 1.0 - i * dt
                v = self._velocity(
                    x, t, guidance_scale, energy_fn, energy_grad_fn, target_energy
                )
                actual_nfe += 1
                x = x - dt * v
        else:
            n_rk2 = nfe // 2
            has_tail = (nfe % 2) == 1
            n_steps = n_rk2 + (1 if has_tail else 0)
            dt = 1.0 / float(n_steps)
            for i in range(n_rk2):
                t = 1.0 - i * dt
                v1 = self._velocity(
                    x, t, guidance_scale, energy_fn, energy_grad_fn, target_energy
                )
                x_mid = x - 0.5 * dt * v1
                v2 = self._velocity(
                    x_mid,
                    t - 0.5 * dt,
                    guidance_scale,
                    energy_fn,
                    energy_grad_fn,
                    target_energy,
                )
                actual_nfe += 2
                x = x - dt * v2
            if has_tail:
                t = 1.0 - n_rk2 * dt
                v = self._velocity(
                    x, t, guidance_scale, energy_fn, energy_grad_fn, target_energy
                )
                actual_nfe += 1
                x = x - dt * v

        x_phys = self.standardizer.denormalize_torch(x)
        return x_phys.numpy(), actual_nfe


def train_flow_matching(
    data: np.ndarray,
    hidden_dim: int = 128,
    n_hidden: int = 3,
    time_emb_dim: int = 32,
    steps: int = 1200,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
    standardizer: DataStandardizer | None = None,
) -> tuple[FlowMatchingModel, float, float]:
    """Train a Conditional Flow Matching / Rectified Flow model on 2D CPU data.

    Returns ``(model, final_loss, train_time_s)``.
    """
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    stdz = standardizer if standardizer is not None else DataStandardizer.from_samples(data)
    x_data = torch.tensor(stdz.normalize_np(data), dtype=torch.float32)
    n_data = x_data.shape[0]

    net = TimeConditionedMLP(
        data_dim=data.shape[1],
        hidden_dim=hidden_dim,
        n_hidden=n_hidden,
        time_emb_dim=time_emb_dim,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    t0 = time.perf_counter()
    final_loss = float("nan")
    net.train()
    for _ in range(steps):
        idx = torch.as_tensor(rng.integers(0, n_data, size=batch_size), dtype=torch.long)
        x0 = x_data[idx]
        x1 = torch.randn_like(x0)
        t = torch.rand((batch_size,), dtype=torch.float32)
        t_col = t.unsqueeze(-1)
        xt = (1.0 - t_col) * x0 + t_col * x1
        target_v = x1 - x0

        pred_v = net(xt, t)
        loss = torch.mean((pred_v - target_v) ** 2)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lr_sched.step()
        final_loss = float(loss.item())

    train_time_s = time.perf_counter() - t0
    return FlowMatchingModel(net=net, standardizer=stdz), final_loss, train_time_s


# ---------------------------------------------------------------------------
# Experiment runner & benchmark report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SampleEvalRow:
    """Single evaluation row for a sampler at a fixed NFE budget."""

    dist_name: str
    sampler: str
    nfe: int
    sw1: float
    energy_error: float
    well_error: float | None
    sample_time_ms: float


@dataclass(frozen=True)
class GuidanceEvalRow:
    """Evaluation row for physics-guided energy-shell gradient steering."""

    sampler: str
    nfe: int
    guidance_scale: float
    sw1: float
    energy_mae: float
    energy_p95: float


@dataclass(frozen=True)
class SuiteResult:
    """Full comparison suite results for one phase-space distribution."""

    dist_name: str
    param_count: int
    train_times_s: dict[str, float]
    train_losses: dict[str, float]
    rows: list[SampleEvalRow]


def evaluate_distribution_suite(
    dist: PhaseSpaceDist,
    n_train: int = 4096,
    n_eval: int = 2048,
    train_steps: int = 1200,
    batch_size: int = 256,
    hidden_dim: int = 128,
    n_hidden: int = 3,
    nfe_budgets: tuple[int, ...] = NFE_BUDGETS,
    seed: int = 42,
) -> tuple[SuiteResult, dict[str, DDPMModel | FlowMatchingModel], np.ndarray]:
    """Train DDPM (linear & cosine) and Flow Matching on ``dist`` and sweep NFEs."""
    torch.set_num_threads(1)
    train_data = dist.sample(n_train, seed=seed)
    ref_data = dist.sample(n_eval, seed=seed + 1000)
    stdz = DataStandardizer.from_samples(train_data)

    ddpm_lin, loss_lin, t_lin = train_ddpm(
        train_data,
        schedule_name="linear",
        hidden_dim=hidden_dim,
        n_hidden=n_hidden,
        steps=train_steps,
        batch_size=batch_size,
        seed=seed,
        standardizer=stdz,
    )
    ddpm_cos, loss_cos, t_cos = train_ddpm(
        train_data,
        schedule_name="cosine",
        hidden_dim=hidden_dim,
        n_hidden=n_hidden,
        steps=train_steps,
        batch_size=batch_size,
        seed=seed,
        standardizer=stdz,
    )
    fm, loss_fm, t_fm = train_flow_matching(
        train_data,
        hidden_dim=hidden_dim,
        n_hidden=n_hidden,
        steps=train_steps,
        batch_size=batch_size,
        seed=seed,
        standardizer=stdz,
    )

    param_count = count_parameters(fm.net)
    assert count_parameters(ddpm_lin.net) == param_count
    assert count_parameters(ddpm_cos.net) == param_count

    models: dict[str, DDPMModel | FlowMatchingModel] = {
        "ddpm_linear": ddpm_lin,
        "ddpm_cosine": ddpm_cos,
        "fm": fm,
    }
    train_times = {"ddpm_linear": t_lin, "ddpm_cosine": t_cos, "fm": t_fm}
    train_losses = {"ddpm_linear": loss_lin, "ddpm_cosine": loss_cos, "fm": loss_fm}

    rows: list[SampleEvalRow] = []
    for nfe in nfe_budgets:
        specs: list[tuple[str, Callable[[], tuple[np.ndarray, int]]]] = [
            ("ddpm_linear", lambda n=nfe: ddpm_lin.sample(n_eval, nfe=n, seed=seed + 200)),
            ("ddpm_cosine", lambda n=nfe: ddpm_cos.sample(n_eval, nfe=n, seed=seed + 200)),
            ("fm_euler", lambda n=nfe: fm.sample(n_eval, nfe=n, method="euler", seed=seed + 200)),
            ("fm_rk2", lambda n=nfe: fm.sample(n_eval, nfe=n, method="rk2", seed=seed + 200)),
        ]
        for label, fn in specs:
            ts = time.perf_counter()
            gen_pts, used_nfe = fn()
            elapsed_ms = (time.perf_counter() - ts) * 1000.0
            assert used_nfe == nfe, f"{label}: expected NFE={nfe}, got {used_nfe}"
            sw1 = sliced_wasserstein_1(gen_pts, ref_data, n_projections=128)
            e_err = energy_shell_error(gen_pts, dist, ref_samples=ref_data)
            w_err = (
                well_balance_error(gen_pts)
                if isinstance(dist, DoubleWellBoltzmann)
                else None
            )
            rows.append(
                SampleEvalRow(
                    dist_name=dist.name,
                    sampler=label,
                    nfe=used_nfe,
                    sw1=sw1,
                    energy_error=e_err,
                    well_error=w_err,
                    sample_time_ms=elapsed_ms,
                )
            )

    suite = SuiteResult(
        dist_name=dist.name,
        param_count=param_count,
        train_times_s=train_times,
        train_losses=train_losses,
        rows=rows,
    )
    return suite, models, ref_data


def evaluate_physics_guidance(
    shell: PendulumEnergyShell,
    ddpm_model: DDPMModel,
    fm_model: FlowMatchingModel,
    ref_data: np.ndarray,
    guidance_scales: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0),
    nfe_ddpm: int = 25,
    nfe_fm: int = 10,
    seed: int = 777,
) -> list[GuidanceEvalRow]:
    """Compare unguided vs energy-shell-guided sampling on the pendulum ring."""
    n_eval = ref_data.shape[0]
    results: list[GuidanceEvalRow] = []

    for lam in guidance_scales:
        pts_ddpm, _ = ddpm_model.sample(
            n_eval,
            nfe=nfe_ddpm,
            seed=seed,
            guidance_scale=lam,
            energy_fn=shell.hamiltonian_torch,
            energy_grad_fn=shell.energy_grad_torch,
            target_energy=shell.energy,
        )
        e_ddpm = np.abs(shell.hamiltonian_np(pts_ddpm.astype(np.float64)) - shell.energy)
        results.append(
            GuidanceEvalRow(
                sampler="ddpm_cosine",
                nfe=nfe_ddpm,
                guidance_scale=lam,
                sw1=sliced_wasserstein_1(pts_ddpm, ref_data, n_projections=128),
                energy_mae=float(np.mean(e_ddpm)),
                energy_p95=float(np.percentile(e_ddpm, 95)),
            )
        )

    for lam in guidance_scales:
        pts_fm, _ = fm_model.sample(
            n_eval,
            nfe=nfe_fm,
            method="rk2",
            seed=seed,
            guidance_scale=lam,
            energy_fn=shell.hamiltonian_torch,
            energy_grad_fn=shell.energy_grad_torch,
            target_energy=shell.energy,
        )
        e_fm = np.abs(shell.hamiltonian_np(pts_fm.astype(np.float64)) - shell.energy)
        results.append(
            GuidanceEvalRow(
                sampler="fm_rk2",
                nfe=nfe_fm,
                guidance_scale=lam,
                sw1=sliced_wasserstein_1(pts_fm, ref_data, n_projections=128),
                energy_mae=float(np.mean(e_fm)),
                energy_p95=float(np.percentile(e_fm, 95)),
            )
        )

    return results


def _find_row(rows: list[SampleEvalRow], sampler: str, nfe: int) -> SampleEvalRow:
    for r in rows:
        if r.sampler == sampler and r.nfe == nfe:
            return r
    raise KeyError(f"Missing row for sampler={sampler}, nfe={nfe}")


def run_benchmark() -> str:
    """Run CPU SciML diffusion vs flow-matching benchmark and return Markdown."""
    torch.set_num_threads(1)

    lines: list[str] = [
        "### Diffusion (DDPM) vs Flow Matching on 2D Phase Space (CPU SciML Simulation)",
        "",
        "Single-threaded CPU simulation (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, "
        "PyTorch float32 for neural models, NumPy float64 for exact SW1 & Hamiltonian metrics). "
        "All numbers are CPU numerical/SciML simulations, not GPU kernel timings.",
        "",
    ]

    dw = DoubleWellBoltzmann(mass=1.0, barrier=1.0, well_pos=1.0, beta=2.0)
    shell = PendulumEnergyShell(mass=1.0, length=1.0, gravity=1.0, energy=1.4)

    dw_suite, _, _ = evaluate_distribution_suite(
        dw,
        n_train=4096,
        n_eval=2048,
        train_steps=1500,
        batch_size=256,
        hidden_dim=64,
        n_hidden=3,
        nfe_budgets=NFE_BUDGETS,
        seed=42,
    )
    pend_suite, pend_models, pend_ref = evaluate_distribution_suite(
        shell,
        n_train=4096,
        n_eval=2048,
        train_steps=1500,
        batch_size=256,
        hidden_dim=64,
        n_hidden=3,
        nfe_budgets=NFE_BUDGETS,
        seed=43,
    )

    lines.append("### Model Setup (Parameter-Matched, CPU Training)")
    lines.append("")
    lines.append(
        f"All models share the same `TimeConditionedMLP` (3 hidden layers, width 64, SiLU, "
        f"32-dim sinusoidal time embedding with `max_freq=10`, **{dw_suite.param_count} trainable parameters**), "
        "trained with AdamW (`lr=2e-3`, cosine decay, 1500 steps, batch 256) on standardized "
        "2D coordinates (`n_train=4096`, `n_eval=2048`)."
    )
    lines.append("")
    lines.append(
        "| Distribution | Model | Final train loss | Train (s) |"
    )
    lines.append("|---|---|---:|---:|")
    for suite in (dw_suite, pend_suite):
        for key in ("ddpm_linear", "ddpm_cosine", "fm"):
            lines.append(
                f"| `{suite.dist_name}` | `{key}` | "
                f"{suite.train_losses[key]:.4f} | {suite.train_times_s[key]:.2f} |"
            )
    lines.append("")

    # Table 1: Double-well Boltzmann equilibrium
    lines.append("### Double-Well Boltzmann Equilibrium (`beta=2.0`, `V(q)=(q^2-1)^2`)")
    lines.append("")
    lines.append(
        "Energy error reports exact 1D Wasserstein-1 distance `W1(H_gen, H_ref)` against "
        "i.i.d. Boltzmann samples; well balance reports `|P(q > 0) - 0.5|`."
    )
    lines.append("")
    lines.append("| NFE | Sampler | SW1 | Energy W1 | Well |ΔP| | Sample (ms) |")
    lines.append("|---:|---|---:|---:|---:|---:|")
    for nfe in NFE_BUDGETS:
        for sampler in ("ddpm_linear", "ddpm_cosine", "fm_euler", "fm_rk2"):
            r = _find_row(dw_suite.rows, sampler, nfe)
            w_str = f"{r.well_error:.4f}" if r.well_error is not None else "n/a"
            lines.append(
                f"| {r.nfe} | `{r.sampler}` | {r.sw1:.4f} | {r.energy_error:.4f} | "
                f"{w_str} | {r.sample_time_ms:.1f} |"
            )
    lines.append("")

    # Table 2: Nonlinear pendulum energy shell
    lines.append("### Nonlinear-Pendulum Constant-Energy Ring Shell (`E0=1.4`, `m=l=g=1`)")
    lines.append("")
    lines.append(
        "Exact microcanonical ring shell (`H(q, p) = 1.4 < separatrix 2.0`). "
        "Energy error reports exact mean shell residual `mean(|H(x) - E0|)`."
    )
    lines.append("")
    lines.append("| NFE | Sampler | SW1 | Mean |H-E0| | Sample (ms) |")
    lines.append("|---:|---|---:|---:|---:|")
    for nfe in NFE_BUDGETS:
        for sampler in ("ddpm_linear", "ddpm_cosine", "fm_euler", "fm_rk2"):
            r = _find_row(pend_suite.rows, sampler, nfe)
            lines.append(
                f"| {r.nfe} | `{r.sampler}` | {r.sw1:.4f} | {r.energy_error:.4f} | "
                f"{r.sample_time_ms:.1f} |"
            )
    lines.append("")

    # Few-step efficiency summary
    dw_d4 = _find_row(dw_suite.rows, "ddpm_cosine", 4)
    dw_f4 = _find_row(dw_suite.rows, "fm_rk2", 4)
    p_d4 = _find_row(pend_suite.rows, "ddpm_cosine", 4)
    p_f4 = _find_row(pend_suite.rows, "fm_rk2", 4)
    p_d10 = _find_row(pend_suite.rows, "ddpm_cosine", 10)
    p_f10 = _find_row(pend_suite.rows, "fm_rk2", 10)
    p_d100 = _find_row(pend_suite.rows, "ddpm_cosine", 100)

    lines.append("### Few-Step NFE Efficiency Summary")
    lines.append("")
    lines.append(
        f"- **Double-well at NFE=4:** `fm_rk2` SW1 `{dw_f4.sw1:.4f}` vs `ddpm_cosine` "
        f"`{dw_d4.sw1:.4f}` (**{dw_d4.sw1 / max(dw_f4.sw1, 1e-9):.1f}x** lower SW1)."
    )
    lines.append(
        f"- **Pendulum shell at NFE=4:** `fm_rk2` SW1 `{p_f4.sw1:.4f}` (energy MAE `{p_f4.energy_error:.4f}`) "
        f"vs `ddpm_cosine` `{p_d4.sw1:.4f}` (energy MAE `{p_d4.energy_error:.4f}`, "
        f"**{p_d4.sw1 / max(p_f4.sw1, 1e-9):.1f}x** lower SW1)."
    )
    lines.append(
        f"- **Pendulum shell at NFE=10 vs DDPM NFE=100:** `fm_rk2` @ NFE=10 SW1 `{p_f10.sw1:.4f}` "
        f"vs `ddpm_cosine` @ NFE=10 `{p_d10.sw1:.4f}` and @ NFE=100 `{p_d100.sw1:.4f}`."
    )
    lines.append("")

    # Table 3: Physics-guidance energy-shell steering
    ddpm_cos = pend_models["ddpm_cosine"]
    fm_mod = pend_models["fm"]
    assert isinstance(ddpm_cos, DDPMModel) and isinstance(fm_mod, FlowMatchingModel)
    guidance_rows = evaluate_physics_guidance(
        shell,
        ddpm_model=ddpm_cos,
        fm_model=fm_mod,
        ref_data=pend_ref,
        guidance_scales=(0.0, 0.5, 1.0, 2.0),
        nfe_ddpm=25,
        nfe_fm=10,
        seed=777,
    )

    lines.append("### Physics-Guided Energy-Shell Steering (Nonlinear Pendulum `E0=1.4`)")
    lines.append("")
    lines.append(
        "Optional gradient steering descends `0.5 * (H(x_hat_0) - E0)^2` along the "
        "denoising / ODE sampling trajectory."
    )
    lines.append("")
    lines.append("| Sampler | NFE | Guidance `lambda` | SW1 | Mean |H-E0| | P95 |H-E0| |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for gr in guidance_rows:
        lines.append(
            f"| `{gr.sampler}` | {gr.nfe} | {gr.guidance_scale:.1f} | "
            f"{gr.sw1:.4f} | {gr.energy_mae:.4f} | {gr.energy_p95:.4f} |"
        )
    lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
