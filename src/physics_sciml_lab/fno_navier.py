"""Pseudo-spectral Burgers/Navier-Stokes solvers and 1D Fourier Neural Operator.

All routines run on CPU with NumPy and PyTorch. This module provides:

1. A 2/3-dealiased pseudo-spectral 1D viscous Burgers solver with ETD-RK4 and
   classical RK4 time stepping, plus the exact Cole-Hopf analytical benchmark.
2. A 2/3-dealiased pseudo-spectral 2D incompressible vorticity-streamfunction
   Navier-Stokes solver on a doubly periodic domain, plus the exact Taylor-Green
   vortex analytical benchmark and energy/enstrophy dissipation diagnostics.
3. A resolution-invariant 1D Fourier Neural Operator (``SpectralConv1d`` and
   ``FNO1d``) trained on CPU to map ``u_0(x) -> u(x, T)`` for 1D viscous
   Burgers, including zero-shot super-resolution evaluation and comparisons
   against persistence, MLP, and circular-padded CNN baselines.
4. ``run_benchmark() -> str`` reporting CPU SciML verification and benchmark
   tables using ``### `` Markdown headings only.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def configure_cpu_threads(num_threads: int = 1) -> None:
    """Set PyTorch intra-op CPU thread count for reproducible CPU runs."""
    torch.set_num_threads(num_threads)


def _etdrk4_coeffs(
    linear_op: np.ndarray, dt: float, n_contour: int = 32
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Cox-Matthews ETD-RK4 coefficients for real non-positive ``linear_op``.

    Uses Kassam-Trefethen (2005) contour averaging on the unit circle for
    ``|dt * L| < 1`` to avoid catastrophic cancellation near ``L = 0``, and exact
    closed-form expressions for ``|dt * L| >= 1`` (where ``exp(z) <= exp(-1)``).
    """
    orig_shape = linear_op.shape
    l_flat = np.asarray(linear_op, dtype=np.float64).ravel()
    z = dt * l_flat

    e_full = np.exp(z)
    e_half = np.exp(0.5 * z)

    q = np.empty_like(z)
    f1 = np.empty_like(z)
    f2 = np.empty_like(z)
    f3 = np.empty_like(z)

    small = np.abs(z) < 1.0
    if np.any(small):
        angles = np.pi * (np.arange(1, n_contour + 1, dtype=np.float64) - 0.5) / n_contour
        roots = np.exp(1j * angles)
        lr = z[small, None] + roots[None, :]
        exp_lr = np.exp(lr)
        exp_lr_half = np.exp(0.5 * lr)
        lr2 = lr * lr
        lr3 = lr2 * lr

        q[small] = dt * np.mean((exp_lr_half - 1.0) / lr, axis=1).real
        f1[small] = dt * np.mean((-4.0 - lr + exp_lr * (4.0 - 3.0 * lr + lr2)) / lr3, axis=1).real
        f2[small] = dt * np.mean((2.0 + lr + exp_lr * (-2.0 + lr)) / lr3, axis=1).real
        f3[small] = dt * np.mean((-4.0 - 3.0 * lr - lr2 + exp_lr * (4.0 - lr)) / lr3, axis=1).real

    large = ~small
    if np.any(large):
        zl = z[large]
        ez = e_full[large]
        ez2 = e_half[large]
        zl2 = zl * zl
        zl3 = zl2 * zl

        q[large] = dt * (ez2 - 1.0) / zl
        f1[large] = dt * (-4.0 - zl + ez * (4.0 - 3.0 * zl + zl2)) / zl3
        f2[large] = dt * (2.0 + zl + ez * (-2.0 + zl)) / zl3
        f3[large] = dt * (-4.0 - 3.0 * zl - zl2 + ez * (4.0 - zl)) / zl3

    return (
        e_full.reshape(orig_shape),
        e_half.reshape(orig_shape),
        q.reshape(orig_shape),
        f1.reshape(orig_shape),
        f2.reshape(orig_shape),
        f3.reshape(orig_shape),
    )


def relative_l2_error(pred: np.ndarray, truth: np.ndarray, axis: int | tuple[int, ...] = -1) -> np.ndarray:
    """Compute relative L2 error ``||pred - truth||_2 / ||truth||_2``."""
    num = np.linalg.norm(pred - truth, axis=axis)
    den = np.linalg.norm(truth, axis=axis)
    return num / np.maximum(den, 1e-12)


# ---------------------------------------------------------------------------
# 1D pseudo-spectral viscous Burgers solver
# ---------------------------------------------------------------------------


def burgers_grid(n: int, length: float = 2.0 * math.pi) -> np.ndarray:
    """Return uniform periodic grid on ``[0, length)`` with ``n`` points."""
    return np.linspace(0.0, length, n, endpoint=False, dtype=np.float64)


def cole_hopf_exact(
    x: np.ndarray, t: float, nu: float, offset: float = 2.0
) -> np.ndarray:
    """Exact periodic solution of 1D viscous Burgers via Cole-Hopf transform.

    Derived from the heat-equation solution ``phi(x, t) = offset + exp(-nu t) cos(x)``
    with ``offset > 1`` so ``phi > 0`` everywhere on ``[0, 2*pi)``:
    ``u(x, t) = -2 nu phi_x / phi = 2 nu exp(-nu t) sin(x) / (offset + exp(-nu t) cos(x))``.
    """
    decay = math.exp(-nu * t)
    return (2.0 * nu * decay * np.sin(x)) / (offset + decay * np.cos(x))


@dataclass
class BurgersResult:
    """Trajectory and diagnostics from a 1D viscous Burgers solve."""

    x: np.ndarray
    times: np.ndarray
    trajectory: np.ndarray
    mass: np.ndarray
    energy: np.ndarray
    dissipation: np.ndarray

    @property
    def final(self) -> np.ndarray:
        """Final solution field ``u(x, T)``."""
        return self.trajectory[-1]


class BurgersSpectral1D:
    """2/3-dealiased pseudo-spectral solver for 1D periodic viscous Burgers.

    Solves ``u_t + 0.5 * (u^2)_x = nu * u_xx`` on ``[0, length)`` using real FFTs
    and either Cox-Matthews ETD-RK4 or classical RK4 stepping.
    """

    def __init__(
        self,
        n: int,
        nu: float = 0.05,
        length: float = 2.0 * math.pi,
        method: Literal["etdrk4", "rk4"] = "etdrk4",
    ) -> None:
        if n < 8:
            raise ValueError("Grid size n must be at least 8.")
        if nu < 0.0:
            raise ValueError("Viscosity nu must be non-negative.")
        if method not in ("etdrk4", "rk4"):
            raise ValueError(f"Unsupported method: {method}")

        self.n = n
        self.nu = float(nu)
        self.length = float(length)
        self.method = method
        self.x = burgers_grid(n, length)

        k_idx = np.fft.rfftfreq(n, d=1.0 / n)
        self.k = k_idx * (2.0 * math.pi / self.length)
        self.dealias = k_idx < (n / 3.0)
        self.linear = -self.nu * (self.k**2)

    def _nonlinear_hat(self, u_hat: np.ndarray) -> np.ndarray:
        u_dealiased = np.fft.irfft(u_hat * self.dealias, n=self.n)
        flux_hat = np.fft.rfft(0.5 * u_dealiased * u_dealiased)
        return -1j * self.k * flux_hat * self.dealias

    def _rhs_hat(self, u_hat: np.ndarray) -> np.ndarray:
        return self.linear * u_hat + self._nonlinear_hat(u_hat)

    def step_energy_dissipation(self, u: np.ndarray) -> tuple[float, float, float]:
        """Return ``(mean_mass, kinetic_energy, viscous_dissipation_rate)``."""
        u_hat = np.fft.rfft(u)
        ux = np.fft.irfft(1j * self.k * u_hat, n=self.n)
        mass = float(np.mean(u))
        energy = float(0.5 * np.mean(u * u))
        dissipation = float(self.nu * np.mean(ux * ux))
        return mass, energy, dissipation

    def solve(
        self,
        u0: np.ndarray,
        t_final: float,
        dt: float,
        record_every: int = 1,
    ) -> BurgersResult:
        """Integrate ``u0`` from ``t=0`` to ``t=t_final`` with fixed step ``dt``."""
        u0_arr = np.asarray(u0, dtype=np.float64)
        if u0_arr.shape != (self.n,):
            raise ValueError(f"Expected u0 shape ({self.n},), got {u0_arr.shape}.")
        if t_final <= 0.0 or dt <= 0.0:
            raise ValueError("t_final and dt must be positive.")

        n_steps = int(round(t_final / dt))
        if n_steps < 1:
            n_steps = 1
        h = t_final / n_steps

        u_hat = np.fft.rfft(u0_arr)
        if self.method == "etdrk4":
            e_full, e_half, q, f1, f2, f3 = _etdrk4_coeffs(self.linear, h)

        times = [0.0]
        traj = [u0_arr.copy()]
        m0, e0, d0 = self.step_energy_dissipation(u0_arr)
        masses = [m0]
        energies = [e0]
        diss = [d0]

        for step in range(1, n_steps + 1):
            if self.method == "etdrk4":
                n_u = self._nonlinear_hat(u_hat)
                a = e_half * u_hat + q * n_u
                n_a = self._nonlinear_hat(a)
                b = e_half * u_hat + q * n_a
                n_b = self._nonlinear_hat(b)
                c = e_half * a + q * (2.0 * n_b - n_u)
                n_c = self._nonlinear_hat(c)
                u_hat = e_full * u_hat + f1 * n_u + 2.0 * f2 * (n_a + n_b) + f3 * n_c
            else:
                k1 = self._rhs_hat(u_hat)
                k2 = self._rhs_hat(u_hat + 0.5 * h * k1)
                k3 = self._rhs_hat(u_hat + 0.5 * h * k2)
                k4 = self._rhs_hat(u_hat + h * k3)
                u_hat = u_hat + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            if step % record_every == 0 or step == n_steps:
                u = np.fft.irfft(u_hat, n=self.n)
                m, e, d = self.step_energy_dissipation(u)
                times.append(step * h)
                traj.append(u)
                masses.append(m)
                energies.append(e)
                diss.append(d)

        return BurgersResult(
            x=self.x.copy(),
            times=np.asarray(times, dtype=np.float64),
            trajectory=np.stack(traj, axis=0),
            mass=np.asarray(masses, dtype=np.float64),
            energy=np.asarray(energies, dtype=np.float64),
            dissipation=np.asarray(diss, dtype=np.float64),
        )

    def solve_batch(self, u0_batch: np.ndarray, t_final: float, dt: float) -> np.ndarray:
        """Vectorized pseudo-spectral integration for a batch ``(B, n)``."""
        u0_arr = np.asarray(u0_batch, dtype=np.float64)
        if u0_arr.ndim != 2 or u0_arr.shape[1] != self.n:
            raise ValueError(f"Expected u0_batch shape (B, {self.n}), got {u0_arr.shape}.")

        n_steps = max(1, int(round(t_final / dt)))
        h = t_final / n_steps
        u_hat = np.fft.rfft(u0_arr, axis=-1)

        if self.method == "etdrk4":
            e_full, e_half, q, f1, f2, f3 = _etdrk4_coeffs(self.linear, h)
            for _ in range(n_steps):
                n_u = self._nonlinear_hat_batch(u_hat)
                a = e_half * u_hat + q * n_u
                n_a = self._nonlinear_hat_batch(a)
                b = e_half * u_hat + q * n_a
                n_b = self._nonlinear_hat_batch(b)
                c = e_half * a + q * (2.0 * n_b - n_u)
                n_c = self._nonlinear_hat_batch(c)
                u_hat = e_full * u_hat + f1 * n_u + 2.0 * f2 * (n_a + n_b) + f3 * n_c
        else:
            for _ in range(n_steps):
                k1 = self.linear * u_hat + self._nonlinear_hat_batch(u_hat)
                k2 = self.linear * (u_hat + 0.5 * h * k1) + self._nonlinear_hat_batch(u_hat + 0.5 * h * k1)
                k3 = self.linear * (u_hat + 0.5 * h * k2) + self._nonlinear_hat_batch(u_hat + 0.5 * h * k2)
                k4 = self.linear * (u_hat + h * k3) + self._nonlinear_hat_batch(u_hat + h * k3)
                u_hat = u_hat + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        return np.fft.irfft(u_hat, n=self.n, axis=-1)

    def _nonlinear_hat_batch(self, u_hat: np.ndarray) -> np.ndarray:
        u_d = np.fft.irfft(u_hat * self.dealias, n=self.n, axis=-1)
        flux_hat = np.fft.rfft(0.5 * u_d * u_d, axis=-1)
        return -1j * self.k * flux_hat * self.dealias


# ---------------------------------------------------------------------------
# 2D pseudo-spectral incompressible Navier-Stokes (vorticity-streamfunction)
# ---------------------------------------------------------------------------


def taylor_green_vorticity(
    x: np.ndarray, y: np.ndarray, t: float, nu: float
) -> np.ndarray:
    """Exact decaying Taylor-Green vortex vorticity on ``[0, 2*pi)^2``."""
    return 2.0 * np.sin(x) * np.sin(y) * math.exp(-2.0 * nu * t)


def taylor_green_velocity(
    x: np.ndarray, y: np.ndarray, t: float, nu: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact decaying Taylor-Green velocity ``(u, v)`` on ``[0, 2*pi)^2``."""
    decay = math.exp(-2.0 * nu * t)
    u = np.sin(x) * np.cos(y) * decay
    v = -np.cos(x) * np.sin(y) * decay
    return u, v


@dataclass
class NavierStokes2DResult:
    """Trajectory and physical invariants from a 2D Navier-Stokes solve."""

    x: np.ndarray
    y: np.ndarray
    times: np.ndarray
    omega: np.ndarray
    mean_vorticity: np.ndarray
    energy: np.ndarray
    enstrophy: np.ndarray
    max_divergence: np.ndarray

    @property
    def final_omega(self) -> np.ndarray:
        """Final vorticity field ``omega(x, y, T)``."""
        return self.omega[-1]


class NavierStokes2D:
    """2/3-dealiased pseudo-spectral 2D vorticity-streamfunction Navier-Stokes solver.

    Solves ``omega_t + div(u * omega) = nu * laplacian(omega) + forcing`` on a
    doubly periodic domain ``[0, length)^2`` with ``-laplacian(psi) = omega``,
    ``u = psi_y``, ``v = -psi_x``. Using the conservative flux form ensures
    mean vorticity (net circulation) is preserved to machine precision.
    """

    def __init__(
        self,
        n: int,
        nu: float = 0.01,
        length: float = 2.0 * math.pi,
        method: Literal["etdrk4", "rk4"] = "etdrk4",
    ) -> None:
        if n < 8:
            raise ValueError("Grid size n must be at least 8.")
        if nu < 0.0:
            raise ValueError("Viscosity nu must be non-negative.")
        if method not in ("etdrk4", "rk4"):
            raise ValueError(f"Unsupported method: {method}")

        self.n = n
        self.nu = float(nu)
        self.length = float(length)
        self.method = method

        coords = np.linspace(0.0, length, n, endpoint=False, dtype=np.float64)
        self.x, self.y = np.meshgrid(coords, coords, indexing="ij")

        kx_idx = np.fft.fftfreq(n, d=1.0 / n)
        ky_idx = np.fft.rfftfreq(n, d=1.0 / n)
        scale = 2.0 * math.pi / self.length
        self.kx = kx_idx[:, None] * scale
        self.ky = ky_idx[None, :] * scale
        self.k2 = self.kx * self.kx + self.ky * self.ky
        self.inv_k2 = np.zeros_like(self.k2)
        nonzero = self.k2 > 0.0
        self.inv_k2[nonzero] = 1.0 / self.k2[nonzero]

        self.dealias = (np.abs(kx_idx)[:, None] < (n / 3.0)) & (ky_idx[None, :] < (n / 3.0))
        self.linear = -self.nu * self.k2

    def velocity_from_vorticity_hat(self, omega_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Recover real-space velocity ``(u, v)`` from Fourier vorticity ``omega_hat``."""
        psi_hat = omega_hat * self.inv_k2
        u = np.fft.irfft2(1j * self.ky * psi_hat, s=(self.n, self.n))
        v = np.fft.irfft2(-1j * self.kx * psi_hat, s=(self.n, self.n))
        return u, v

    def diagnostics(self, omega: np.ndarray) -> tuple[float, float, float, float]:
        """Return ``(mean_omega, kinetic_energy, enstrophy, max_abs_div_u)``."""
        omega_hat = np.fft.rfft2(omega)
        psi_hat = omega_hat * self.inv_k2
        u_hat = 1j * self.ky * psi_hat
        v_hat = -1j * self.kx * psi_hat
        u = np.fft.irfft2(u_hat, s=(self.n, self.n))
        v = np.fft.irfft2(v_hat, s=(self.n, self.n))
        div_u = np.fft.irfft2(1j * self.kx * u_hat + 1j * self.ky * v_hat, s=(self.n, self.n))

        mean_w = float(np.mean(omega))
        energy = float(0.5 * np.mean(u * u + v * v))
        enstrophy = float(0.5 * np.mean(omega * omega))
        max_div = float(np.max(np.abs(div_u)))
        return mean_w, energy, enstrophy, max_div

    def _nonlinear_hat(
        self, omega_hat: np.ndarray, forcing_hat: np.ndarray | None
    ) -> np.ndarray:
        w_filt = omega_hat * self.dealias
        psi_hat = w_filt * self.inv_k2
        u = np.fft.irfft2(1j * self.ky * psi_hat, s=(self.n, self.n))
        v = np.fft.irfft2(-1j * self.kx * psi_hat, s=(self.n, self.n))
        w = np.fft.irfft2(w_filt, s=(self.n, self.n))

        fx_hat = np.fft.rfft2(u * w)
        fy_hat = np.fft.rfft2(v * w)
        adv = -(1j * self.kx * fx_hat + 1j * self.ky * fy_hat) * self.dealias
        if forcing_hat is not None:
            return adv + forcing_hat
        return adv

    def solve(
        self,
        omega0: np.ndarray,
        t_final: float,
        dt: float,
        forcing: np.ndarray | Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        record_every: int = 1,
    ) -> NavierStokes2DResult:
        """Integrate initial vorticity ``omega0`` from ``0`` to ``t_final``."""
        w0 = np.asarray(omega0, dtype=np.float64)
        if w0.shape != (self.n, self.n):
            raise ValueError(f"Expected omega0 shape ({self.n}, {self.n}), got {w0.shape}.")
        if t_final <= 0.0 or dt <= 0.0:
            raise ValueError("t_final and dt must be positive.")

        if forcing is None:
            forcing_hat = None
        elif callable(forcing):
            forcing_hat = np.fft.rfft2(forcing(self.x, self.y)) * self.dealias
        else:
            forcing_arr = np.asarray(forcing, dtype=np.float64)
            if forcing_arr.shape != (self.n, self.n):
                raise ValueError(f"Expected forcing shape ({self.n}, {self.n}).")
            forcing_hat = np.fft.rfft2(forcing_arr) * self.dealias

        n_steps = max(1, int(round(t_final / dt)))
        h = t_final / n_steps

        omega_hat = np.fft.rfft2(w0)
        if self.method == "etdrk4":
            e_full, e_half, q, f1, f2, f3 = _etdrk4_coeffs(self.linear, h)

        times = [0.0]
        traj = [w0.copy()]
        mw, en, ens, div_m = self.diagnostics(w0)
        mean_ws = [mw]
        energies = [en]
        enstrophies = [ens]
        max_divs = [div_m]

        for step in range(1, n_steps + 1):
            if self.method == "etdrk4":
                n_u = self._nonlinear_hat(omega_hat, forcing_hat)
                a = e_half * omega_hat + q * n_u
                n_a = self._nonlinear_hat(a, forcing_hat)
                b = e_half * omega_hat + q * n_a
                n_b = self._nonlinear_hat(b, forcing_hat)
                c = e_half * a + q * (2.0 * n_b - n_u)
                n_c = self._nonlinear_hat(c, forcing_hat)
                omega_hat = e_full * omega_hat + f1 * n_u + 2.0 * f2 * (n_a + n_b) + f3 * n_c
            else:
                k1 = self.linear * omega_hat + self._nonlinear_hat(omega_hat, forcing_hat)
                k2 = self.linear * (omega_hat + 0.5 * h * k1) + self._nonlinear_hat(
                    omega_hat + 0.5 * h * k1, forcing_hat
                )
                k3 = self.linear * (omega_hat + 0.5 * h * k2) + self._nonlinear_hat(
                    omega_hat + 0.5 * h * k2, forcing_hat
                )
                k4 = self.linear * (omega_hat + h * k3) + self._nonlinear_hat(
                    omega_hat + h * k3, forcing_hat
                )
                omega_hat = omega_hat + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            if step % record_every == 0 or step == n_steps:
                w = np.fft.irfft2(omega_hat, s=(self.n, self.n))
                mw, en, ens, div_m = self.diagnostics(w)
                times.append(step * h)
                traj.append(w)
                mean_ws.append(mw)
                energies.append(en)
                enstrophies.append(ens)
                max_divs.append(div_m)

        return NavierStokes2DResult(
            x=self.x.copy(),
            y=self.y.copy(),
            times=np.asarray(times, dtype=np.float64),
            omega=np.stack(traj, axis=0),
            mean_vorticity=np.asarray(mean_ws, dtype=np.float64),
            energy=np.asarray(energies, dtype=np.float64),
            enstrophy=np.asarray(enstrophies, dtype=np.float64),
            max_divergence=np.asarray(max_divs, dtype=np.float64),
        )


def random_vorticity_ic(
    n: int,
    seed: int = 0,
    max_mode: int = 4,
    decay_power: float = 1.5,
    rms: float = 1.0,
) -> np.ndarray:
    """Generate a smooth zero-mean periodic 2D vorticity field."""
    rng = np.random.default_rng(seed)
    kx = np.fft.fftfreq(n, d=1.0 / n)[:, None]
    ky = np.fft.rfftfreq(n, d=1.0 / n)[None, :]
    k = np.sqrt(kx * kx + ky * ky)

    amp = np.zeros_like(k)
    band = (k >= 1.0) & (k <= max_mode)
    amp[band] = k[band] ** (-decay_power)
    coeffs = amp * (rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape))
    coeffs[0, 0] = 0.0

    w = np.fft.irfft2(coeffs, s=(n, n))
    w -= np.mean(w)
    cur_rms = float(np.sqrt(np.mean(w * w)))
    if cur_rms > 0.0:
        w *= rms / cur_rms
    return w


# ---------------------------------------------------------------------------
# Burgers dataset generation (shared continuous ICs across resolutions)
# ---------------------------------------------------------------------------


def sample_periodic_grf_coeffs(
    n_samples: int,
    n_modes: int = 6,
    tau: float = 2.0,
    alpha: float = 2.5,
    amplitude: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample cosine/sine Fourier coefficients for smooth periodic 1D ICs."""
    rng = np.random.default_rng(seed)
    k = np.arange(1, n_modes + 1, dtype=np.float64)
    scale = (k * k + tau * tau) ** (-0.5 * alpha)
    a = rng.standard_normal((n_samples, n_modes)) * scale
    b = rng.standard_normal((n_samples, n_modes)) * scale

    # Normalize each continuous function to unit RMS using Parseval's identity.
    rms = np.sqrt(0.5 * np.sum(a * a + b * b, axis=1, keepdims=True))
    rms = np.maximum(rms, 1e-12)
    a = a * (amplitude / rms)
    b = b * (amplitude / rms)
    return a, b


def eval_periodic_grf(
    a: np.ndarray, b: np.ndarray, n: int, length: float = 2.0 * math.pi
) -> np.ndarray:
    """Evaluate Fourier-series initial conditions ``(a, b)`` on an ``n``-point grid."""
    x = burgers_grid(n, length)
    k = np.arange(1, a.shape[1] + 1, dtype=np.float64)
    angles = np.outer(k, x)  # (K, n)
    return a @ np.cos(angles) + b @ np.sin(angles)


def generate_burgers_dataset(
    n_samples: int,
    n: int,
    nu: float = 0.05,
    t_final: float = 0.5,
    dt: float = 0.005,
    seed: int = 0,
    coeffs: tuple[np.ndarray, np.ndarray] | None = None,
    n_modes: int = 6,
    amplitude: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate paired ``(u0, uT)`` Burgers arrays at grid resolution ``n``."""
    if coeffs is None:
        coeffs = sample_periodic_grf_coeffs(
            n_samples=n_samples, n_modes=n_modes, amplitude=amplitude, seed=seed
        )
    a, b = coeffs
    u0 = eval_periodic_grf(a, b, n=n)
    solver = BurgersSpectral1D(n=n, nu=nu, method="etdrk4")
    u_t = solver.solve_batch(u0, t_final=t_final, dt=dt)
    return u0, u_t


# ---------------------------------------------------------------------------
# Compact 1D Fourier Neural Operator and baselines
# ---------------------------------------------------------------------------


class SpectralConv1d(nn.Module):
    """1D Fourier spectral convolution layer with learnable low-mode weights.

    Stores real and imaginary parts as explicit real parameters so optimizers
    work uniformly across PyTorch CPU builds. Because the operator acts only on
    the lowest ``modes`` Fourier coefficients using resolution-independent FFT
    normalization, the same weights evaluate directly at any grid size ``N``.
    """

    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        if modes < 1:
            raise ValueError("modes must be at least 1.")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        scale = 1.0 / math.sqrt(in_channels * out_channels)
        self.weight_real = nn.Parameter(
            scale * torch.randn(modes, in_channels, out_channels)
        )
        self.weight_imag = nn.Parameter(
            scale * torch.randn(modes, in_channels, out_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply spectral convolution to ``x`` of shape ``(B, C_in, N)``."""
        batch, _, n = x.shape
        x_ft = torch.fft.rfft(x, dim=-1, norm="forward")
        m = min(self.modes, x_ft.shape[-1])

        wr = self.weight_real[:m]
        wi = self.weight_imag[:m]
        xr = x_ft[:, :, :m].real.permute(2, 0, 1)  # (m, B, C_in)
        xi = x_ft[:, :, :m].imag.permute(2, 0, 1)

        out_r = (torch.bmm(xr, wr) - torch.bmm(xi, wi)).permute(1, 2, 0)
        out_i = (torch.bmm(xr, wi) + torch.bmm(xi, wr)).permute(1, 2, 0)

        out_ft = torch.zeros(
            batch, self.out_channels, x_ft.shape[-1], dtype=x_ft.dtype, device=x.device
        )
        out_ft[:, :, :m] = torch.complex(out_r, out_i)
        return torch.fft.irfft(out_ft, n=n, dim=-1, norm="forward")


class FNO1d(nn.Module):
    """Compact resolution-invariant 1D Fourier Neural Operator for periodic PDEs.

    Uses periodic coordinate features ``(sin x, cos x)`` concatenated with the
    input field ``u_0(x)``, followed by a pointwise lifting layer, ``n_layers``
    Fourier blocks combining ``SpectralConv1d`` with a pointwise skip branch,
    and a pointwise projection head. No fixed-grid spatial convolutions are
    used, enabling genuine zero-shot super-resolution.
    """

    def __init__(
        self,
        modes: int = 12,
        width: int = 32,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.modes = modes
        self.width = width
        self.n_layers = n_layers

        self.lift = nn.Conv1d(3, width, kernel_size=1)
        self.spectral_layers = nn.ModuleList(
            [SpectralConv1d(width, width, modes) for _ in range(n_layers)]
        )
        self.pointwise_layers = nn.ModuleList(
            [nn.Conv1d(width, width, kernel_size=1) for _ in range(n_layers)]
        )
        self.proj = nn.Sequential(
            nn.Conv1d(width, width * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(width * 2, 1, kernel_size=1),
        )

    def forward(self, u0: torch.Tensor) -> torch.Tensor:
        """Map ``u0`` of shape ``(B, N)`` to predicted ``u(x, T)`` of shape ``(B, N)``."""
        if u0.ndim != 2:
            raise ValueError(f"Expected input shape (B, N), got {tuple(u0.shape)}.")
        batch, n = u0.shape
        theta = torch.linspace(
            0.0, 2.0 * math.pi, n + 1, device=u0.device, dtype=u0.dtype
        )[:-1]
        sin_x = torch.sin(theta).view(1, 1, n).expand(batch, 1, n)
        cos_x = torch.cos(theta).view(1, 1, n).expand(batch, 1, n)

        x = torch.cat([u0.unsqueeze(1), sin_x, cos_x], dim=1)
        x = self.lift(x)
        for spec, pw in zip(self.spectral_layers, self.pointwise_layers):
            x = F.gelu(spec(x) + pw(x))
        return self.proj(x).squeeze(1)


class MLP1d(nn.Module):
    """Fixed-resolution MLP baseline operating on flattened ``(B, N_train)`` grids."""

    def __init__(self, n_grid: int, hidden: int = 128) -> None:
        super().__init__()
        self.n_grid = n_grid
        self.net = nn.Sequential(
            nn.Linear(n_grid, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_grid),
        )

    def forward(self, u0: torch.Tensor) -> torch.Tensor:
        """Predict ``u(x, T)``, interpolating linearly if ``N != n_grid``."""
        n = u0.shape[-1]
        if n == self.n_grid:
            return self.net(u0)
        u_res = F.interpolate(
            u0.unsqueeze(1), size=self.n_grid, mode="linear", align_corners=False
        ).squeeze(1)
        out_res = self.net(u_res)
        return F.interpolate(
            out_res.unsqueeze(1), size=n, mode="linear", align_corners=False
        ).squeeze(1)


class CNN1d(nn.Module):
    """Circular-padded local 1D CNN baseline with fixed grid-space kernel size."""

    def __init__(self, width: int = 32, kernel_size: int = 5, n_layers: int = 4) -> None:
        super().__init__()
        pad = kernel_size // 2
        layers: list[nn.Module] = [
            nn.Conv1d(1, width, kernel_size=kernel_size, padding=pad, padding_mode="circular"),
            nn.GELU(),
        ]
        for _ in range(n_layers - 1):
            layers.extend(
                [
                    nn.Conv1d(
                        width, width, kernel_size=kernel_size, padding=pad, padding_mode="circular"
                    ),
                    nn.GELU(),
                ]
            )
        layers.append(nn.Conv1d(width, 1, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(self, u0: torch.Tensor) -> torch.Tensor:
        """Predict ``u(x, T)`` using local circular convolutions."""
        return self.net(u0.unsqueeze(1)).squeeze(1)


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def relative_l2_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean batch relative L2 loss ``E[||pred - target||_2 / ||target||_2]``."""
    diff = torch.linalg.vector_norm(pred - target, dim=-1)
    norm = torch.linalg.vector_norm(target, dim=-1).clamp_min(1e-8)
    return torch.mean(diff / norm)


@dataclass
class TrainResult:
    """Trained model plus optimization diagnostics."""

    model: nn.Module
    final_train_loss: float
    train_seconds: float
    n_params: int


def train_operator(
    model: nn.Module,
    u0_train: np.ndarray,
    ut_train: np.ndarray,
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 4e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> TrainResult:
    """Train a 1D operator model on CPU with AdamW and cosine LR decay."""
    configure_cpu_threads(1)
    torch.manual_seed(seed)

    x_tr = torch.tensor(u0_train, dtype=torch.float32)
    y_tr = torch.tensor(ut_train, dtype=torch.float32)
    n_samples = x_tr.shape[0]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    gen = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    final_loss = float("nan")
    model.train()

    for _ in range(epochs):
        perm = torch.randperm(n_samples, generator=gen)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_tr[idx]
            yb = y_tr[idx]

            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = relative_l2_loss(pred, yb)
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        final_loss = epoch_loss / max(n_batches, 1)

    train_seconds = time.perf_counter() - t0
    model.eval()
    return TrainResult(
        model=model,
        final_train_loss=final_loss,
        train_seconds=train_seconds,
        n_params=count_parameters(model),
    )


@torch.no_grad()
def evaluate_operator(
    model: nn.Module, u0: np.ndarray, ut: np.ndarray
) -> tuple[float, float]:
    """Return ``(mean_relative_l2_error, forward_ms_per_batch)`` on CPU."""
    model.eval()
    x = torch.tensor(u0, dtype=torch.float32)
    t0 = time.perf_counter()
    pred = model(x).cpu().numpy().astype(np.float64)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    err = float(np.mean(relative_l2_error(pred, ut, axis=-1)))
    return err, elapsed_ms


def run_benchmark() -> str:
    """Run CPU SciML verification and FNO super-resolution benchmark.

    Returns a Markdown report using ``### `` headings only.
    """
    configure_cpu_threads(1)

    # 1. 1D viscous Burgers verification
    nu_b = 0.05
    t_b = 0.5
    b_resolutions = [32, 64, 128]
    b_rows: list[str] = []
    for n in b_resolutions:
        solver = BurgersSpectral1D(n=n, nu=nu_b, method="etdrk4")
        u0_ch = cole_hopf_exact(solver.x, 0.0, nu_b)
        u_exact = cole_hopf_exact(solver.x, t_b, nu_b)
        res = solver.solve(u0_ch, t_final=t_b, dt=0.005)
        rel_err = float(relative_l2_error(res.final, u_exact, axis=0))
        mass_drift = float(np.max(np.abs(res.mass - res.mass[0])))
        energy_delta = float(res.energy[-1] - res.energy[0])
        b_rows.append(
            f"| {n} | {rel_err:.3e} | {mass_drift:.3e} | {energy_delta:+.3e} |"
        )

    # Temporal convergence check (ETD-RK4 vs RK4 on nonlinear Burgers)
    solver_ref = BurgersSpectral1D(n=64, nu=0.05, method="etdrk4")
    u0_conv = np.sin(solver_ref.x) + 0.35 * np.cos(2.0 * solver_ref.x)
    u_ref = solver_ref.solve(u0_conv, t_final=0.4, dt=0.0005).final
    dts = [0.04, 0.02, 0.01]
    etd_errs = [
        float(
            relative_l2_error(
                BurgersSpectral1D(n=64, nu=0.05, method="etdrk4").solve(u0_conv, 0.4, dt).final,
                u_ref,
                axis=0,
            )
        )
        for dt in dts
    ]
    etd_order = math.log(etd_errs[0] / etd_errs[2]) / math.log(dts[0] / dts[2])

    # 2. 2D incompressible Navier-Stokes verification
    nu_ns = 0.05
    t_ns = 0.5
    ns_rows: list[str] = []
    for n in [32, 48]:
        ns = NavierStokes2D(n=n, nu=nu_ns, method="etdrk4")
        w0 = taylor_green_vorticity(ns.x, ns.y, 0.0, nu_ns)
        w_exact = taylor_green_vorticity(ns.x, ns.y, t_ns, nu_ns)
        res_ns = ns.solve(w0, t_final=t_ns, dt=0.01)
        rel_err = float(relative_l2_error(res_ns.final_omega, w_exact, axis=(0, 1)))
        mean_drift = float(np.max(np.abs(res_ns.mean_vorticity - res_ns.mean_vorticity[0])))
        max_div = float(np.max(res_ns.max_divergence))
        e_ratio = float(res_ns.energy[-1] / res_ns.energy[0])
        z_ratio = float(res_ns.enstrophy[-1] / res_ns.enstrophy[0])
        ns_rows.append(
            f"| {n}x{n} | {rel_err:.3e} | {mean_drift:.3e} | {max_div:.3e} | {e_ratio:.4f} | {z_ratio:.4f} |"
        )

    # Multi-mode unforced decay energy-enstrophy balance check
    ns_dec = NavierStokes2D(n=48, nu=0.02, method="etdrk4")
    w0_dec = random_vorticity_ic(48, seed=7, max_mode=4, rms=2.0)
    res_dec = ns_dec.solve(w0_dec, t_final=0.6, dt=0.005, record_every=1)
    dE_actual = float(res_dec.energy[-1] - res_dec.energy[0])
    dE_theory = float(-2.0 * 0.02 * np.trapezoid(res_dec.enstrophy, res_dec.times))
    balance_rel = abs(dE_actual - dE_theory) / max(abs(dE_theory), 1e-12)

    # 3. FNO1d training at N=64 and zero-shot super-resolution at N=128, 256
    nu_ml = 0.05
    t_ml = 0.5
    dt_ml = 0.005
    n_train = 192
    n_test = 64

    train_coeffs = sample_periodic_grf_coeffs(n_train, n_modes=6, amplitude=1.0, seed=101)
    test_coeffs = sample_periodic_grf_coeffs(n_test, n_modes=6, amplitude=1.0, seed=202)

    u0_tr64, ut_tr64 = generate_burgers_dataset(
        n_train, n=64, nu=nu_ml, t_final=t_ml, dt=dt_ml, coeffs=train_coeffs
    )
    t_sp0 = time.perf_counter()
    u0_te64, ut_te64 = generate_burgers_dataset(
        n_test, n=64, nu=nu_ml, t_final=t_ml, dt=dt_ml, coeffs=test_coeffs
    )
    sp64_ms = (time.perf_counter() - t_sp0) * 1000.0
    u0_te128, ut_te128 = generate_burgers_dataset(
        n_test, n=128, nu=nu_ml, t_final=t_ml, dt=dt_ml, coeffs=test_coeffs
    )
    t_sp256 = time.perf_counter()
    u0_te256, ut_te256 = generate_burgers_dataset(
        n_test, n=256, nu=nu_ml, t_final=t_ml, dt=dt_ml, coeffs=test_coeffs
    )
    sp256_ms = (time.perf_counter() - t_sp256) * 1000.0

    # Persistence baseline
    pers_64 = float(np.mean(relative_l2_error(u0_te64, ut_te64, axis=-1)))
    pers_128 = float(np.mean(relative_l2_error(u0_te128, ut_te128, axis=-1)))
    pers_256 = float(np.mean(relative_l2_error(u0_te256, ut_te256, axis=-1)))

    # Train models at N=64
    torch.manual_seed(0)
    fno = FNO1d(modes=12, width=24, n_layers=3)
    fno_tr = train_operator(fno, u0_tr64, ut_tr64, epochs=90, batch_size=64, lr=6e-3, seed=0)

    torch.manual_seed(1)
    mlp = MLP1d(n_grid=64, hidden=128)
    mlp_tr = train_operator(mlp, u0_tr64, ut_tr64, epochs=90, batch_size=64, lr=6e-3, seed=1)

    torch.manual_seed(2)
    cnn = CNN1d(width=24, kernel_size=5, n_layers=3)
    cnn_tr = train_operator(cnn, u0_tr64, ut_tr64, epochs=90, batch_size=64, lr=6e-3, seed=2)

    fno_64, fno_64_ms = evaluate_operator(fno_tr.model, u0_te64, ut_te64)
    fno_128, _ = evaluate_operator(fno_tr.model, u0_te128, ut_te128)
    fno_256, fno_256_ms = evaluate_operator(fno_tr.model, u0_te256, ut_te256)

    mlp_64, _ = evaluate_operator(mlp_tr.model, u0_te64, ut_te64)
    mlp_128, _ = evaluate_operator(mlp_tr.model, u0_te128, ut_te128)
    mlp_256, _ = evaluate_operator(mlp_tr.model, u0_te256, ut_te256)

    cnn_64, _ = evaluate_operator(cnn_tr.model, u0_te64, ut_te64)
    cnn_128, _ = evaluate_operator(cnn_tr.model, u0_te128, ut_te128)
    cnn_256, _ = evaluate_operator(cnn_tr.model, u0_te256, ut_te256)

    lines = [
        "### Overview (CPU SciML Simulation)",
        "",
        "Pseudo-spectral 1D viscous Burgers and 2D incompressible vorticity-streamfunction "
        "Navier-Stokes solvers (2/3-dealiased FFT + Cox-Matthews ETD-RK4) paired with a compact "
        "1D Fourier Neural Operator (`FNO1d`), executed on CPU (`OMP_NUM_THREADS=1`, "
        "`torch.set_num_threads(1)`).",
        "",
        "### 1D Viscous Burgers Pseudo-Spectral Verification",
        "",
        f"Exact Cole-Hopf solution (`nu={nu_b}`, `T={t_b}`, `dt=0.005`), plus ETD-RK4 empirical "
        f"temporal convergence order `{etd_order:.2f}` across `dt={dts}` (expected ~4.0).",
        "",
        "| Grid N | Cole-Hopf rel L2 | Max mass drift | Energy change |",
        "| ---: | ---: | ---: | ---: |",
        *b_rows,
        "",
        "### 2D Navier-Stokes Vorticity-Streamfunction Verification",
        "",
        f"Exact decaying Taylor-Green vortex (`nu={nu_ns}`, `T={t_ns}`, `dt=0.01`). "
        f"Multi-mode unforced decay (`48x48`, `nu=0.02`, `T=0.6`) energy-enstrophy balance "
        f"relative error: `{balance_rel:.3e}`.",
        "",
        "| Grid | Taylor-Green rel L2 | Max mean-w drift | Max abs(div u) | E(T)/E(0) | Z(T)/Z(0) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        *ns_rows,
        "",
        "### 1D Burgers Operator Benchmark and Zero-Shot Super-Resolution",
        "",
        f"Models trained strictly at `N=64` on `{n_train}` samples (`nu={nu_ml}`, `T={t_ml}`, "
        f"90 epochs, batch size 64, AdamW + cosine schedule) and evaluated on `{n_test}` unseen "
        "continuous initial conditions sampled at `N=64`, `N=128`, and `N=256` against "
        "pseudo-spectral truth.",
        "",
        "| Model | Params | Train (s) | rel L2 N=64 | rel L2 N=128 (zero-shot) | rel L2 N=256 (zero-shot) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| Persistence (`u_0`) | 0 | 0.00 | {pers_64:.4f} | {pers_128:.4f} | {pers_256:.4f} |",
        f"| MLP1d (interp resize) | {mlp_tr.n_params} | {mlp_tr.train_seconds:.2f} | {mlp_64:.4f} | {mlp_128:.4f} | {mlp_256:.4f} |",
        f"| CNN1d (circular k=5) | {cnn_tr.n_params} | {cnn_tr.train_seconds:.2f} | {cnn_64:.4f} | {cnn_128:.4f} | {cnn_256:.4f} |",
        f"| FNO1d (modes=12, w=24) | {fno_tr.n_params} | {fno_tr.train_seconds:.2f} | {fno_64:.4f} | {fno_128:.4f} | {fno_256:.4f} |",
        "",
        f"CPU batch inference latency (`{n_test}` trajectories): "
        f"FNO1d `{fno_64_ms:.2f} ms` (`N=64`), `{fno_256_ms:.2f} ms` (`N=256`) vs "
        f"pseudo-spectral ETD-RK4 `{sp64_ms:.2f} ms` (`N=64`), `{sp256_ms:.2f} ms` (`N=256`).",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
