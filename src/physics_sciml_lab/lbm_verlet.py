"""CPU reference implementations for D2Q9 BGK LBM and 2D Lennard-Jones Velocity Verlet MD.

Both solvers are pure NumPy, deterministic (seeded RNG), and designed for
single-threaded CPU execution (OMP_NUM_THREADS=1).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Literal

import numpy as np

# ---------------------------------------------------------------------------
# D2Q9 Lattice Boltzmann Method (BGK + Guo forcing + bounce-back / Zou-He)
# ---------------------------------------------------------------------------

# Lattice velocities ordered (rest, E, N, W, S, NE, NW, SW, SE) with shape (9, 2) as (cx, cy).
D2Q9_C: np.ndarray = np.array(
    [
        [0, 0],
        [1, 0],
        [0, 1],
        [-1, 0],
        [0, -1],
        [1, 1],
        [-1, 1],
        [-1, -1],
        [1, -1],
    ],
    dtype=np.int64,
)
D2Q9_CX: np.ndarray = D2Q9_C[:, 0]
D2Q9_CY: np.ndarray = D2Q9_C[:, 1]
D2Q9_W: np.ndarray = np.array(
    [4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0],
    dtype=np.float64,
)
D2Q9_OPP: np.ndarray = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
CS2: float = 1.0 / 3.0


def equilibrium_d2q9(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    """Compute the D2Q9 Maxwell-Boltzmann equilibrium distribution f_eq.

    Parameters
    ----------
    rho, ux, uy:
        Macroscopic density and velocity arrays of identical shape (e.g. (ny, nx) or scalar).

    Returns
    -------
    np.ndarray
        Equilibrium populations of shape (9, *rho.shape).
    """
    rho_arr = np.asarray(rho, dtype=np.float64)
    ux_arr = np.asarray(ux, dtype=np.float64)
    uy_arr = np.asarray(uy, dtype=np.float64)

    u_sq = ux_arr * ux_arr + uy_arr * uy_arr
    feq = np.empty((9, *rho_arr.shape), dtype=np.float64)
    for i in range(9):
        cu = D2Q9_CX[i] * ux_arr + D2Q9_CY[i] * uy_arr
        feq[i] = D2Q9_W[i] * rho_arr * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u_sq)
    return feq


def compute_moments_d2q9(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute zeroth and first velocity moments (rho, ux, uy) from populations f (9, ny, nx)."""
    rho = np.sum(f, axis=0)
    inv_rho = np.divide(1.0, rho, out=np.zeros_like(rho), where=rho > 0.0)
    jx = np.tensordot(D2Q9_CX.astype(np.float64), f, axes=(0, 0))
    jy = np.tensordot(D2Q9_CY.astype(np.float64), f, axes=(0, 0))
    return rho, jx * inv_rho, jy * inv_rho


def compute_second_moment_d2q9(f: np.ndarray) -> np.ndarray:
    """Compute the second velocity moment tensor Pi_{ab} = sum_i c_{ia} c_{ib} f_i."""
    cx = D2Q9_CX.astype(np.float64)
    cy = D2Q9_CY.astype(np.float64)
    pi_xx = np.tensordot(cx * cx, f, axes=(0, 0))
    pi_xy = np.tensordot(cx * cy, f, axes=(0, 0))
    pi_yy = np.tensordot(cy * cy, f, axes=(0, 0))
    return np.stack(
        [np.stack([pi_xx, pi_xy], axis=0), np.stack([pi_xy, pi_yy], axis=0)],
        axis=0,
    )


def verify_equilibrium_moments(seed: int = 0, shape: tuple[int, int] = (16, 16)) -> dict[str, float]:
    """Verify exact density, momentum, and stress-tensor moments of equilibrium_d2q9."""
    rng = np.random.default_rng(seed)
    rho = rng.uniform(0.7, 1.3, size=shape)
    ux = rng.uniform(-0.15, 0.15, size=shape)
    uy = rng.uniform(-0.15, 0.15, size=shape)

    feq = equilibrium_d2q9(rho, ux, uy)
    rho_m, ux_m, uy_m = compute_moments_d2q9(feq)
    pi_m = compute_second_moment_d2q9(feq)

    pi_exact = np.empty_like(pi_m)
    pi_exact[0, 0] = rho * (CS2 + ux * ux)
    pi_exact[0, 1] = rho * ux * uy
    pi_exact[1, 0] = rho * ux * uy
    pi_exact[1, 1] = rho * (CS2 + uy * uy)

    return {
        "max_rho_err": float(np.max(np.abs(rho_m - rho))),
        "max_jx_err": float(np.max(np.abs(rho_m * ux_m - rho * ux))),
        "max_jy_err": float(np.max(np.abs(rho_m * uy_m - rho * uy))),
        "max_stress_err": float(np.max(np.abs(pi_m - pi_exact))),
    }


def _guo_forcing_source(
    ux: np.ndarray,
    uy: np.ndarray,
    fx: float,
    fy: float,
    tau: float,
) -> np.ndarray:
    """Compute Guo et al. (2002) forcing term S_i for constant body force (fx, fy)."""
    pref = 1.0 - 0.5 / tau
    src = np.empty((9, *ux.shape), dtype=np.float64)
    for i in range(9):
        cx = float(D2Q9_CX[i])
        cy = float(D2Q9_CY[i])
        cu = cx * ux + cy * uy
        term_x = 3.0 * (cx - ux) + 9.0 * cu * cx
        term_y = 3.0 * (cy - uy) + 9.0 * cu * cy
        src[i] = pref * D2Q9_W[i] * (term_x * fx + term_y * fy)
    return src


def _apply_zou_he_inlet_left(f: np.ndarray, ux_in: np.ndarray, uy_in: np.ndarray) -> None:
    """Apply Zou-He velocity boundary condition on x = 0 (interior y = 1..ny-2)."""
    s = slice(1, -1)
    f0 = f[0, s, 0]
    f2 = f[2, s, 0]
    f3 = f[3, s, 0]
    f4 = f[4, s, 0]
    f6 = f[6, s, 0]
    f7 = f[7, s, 0]
    ux = ux_in[s]
    uy = uy_in[s]
    rho = (f0 + f2 + f4 + 2.0 * (f3 + f6 + f7)) / (1.0 - ux)
    diff24 = 0.5 * (f2 - f4)
    f[1, s, 0] = f3 + (2.0 / 3.0) * rho * ux
    f[5, s, 0] = f7 - diff24 + (1.0 / 6.0) * rho * ux + 0.5 * rho * uy
    f[8, s, 0] = f6 + diff24 + (1.0 / 6.0) * rho * ux - 0.5 * rho * uy


def _apply_zou_he_outlet_right(f: np.ndarray, rho_out: float = 1.0) -> None:
    """Apply Zou-He constant-density outlet (u_y = 0) on x = nx - 1 (interior y = 1..ny-2)."""
    s = slice(1, -1)
    f0 = f[0, s, -1]
    f1 = f[1, s, -1]
    f2 = f[2, s, -1]
    f4 = f[4, s, -1]
    f5 = f[5, s, -1]
    f8 = f[8, s, -1]
    ux = -1.0 + (f0 + f2 + f4 + 2.0 * (f1 + f5 + f8)) / rho_out
    diff24 = 0.5 * (f2 - f4)
    f[3, s, -1] = f1 - (2.0 / 3.0) * rho_out * ux
    f[7, s, -1] = f5 + diff24 - (1.0 / 6.0) * rho_out * ux
    f[6, s, -1] = f8 - diff24 - (1.0 / 6.0) * rho_out * ux


class LBM2Q9:
    """D2Q9 BGK Lattice Boltzmann solver on a (ny, nx) grid."""

    def __init__(
        self,
        ny: int,
        nx: int,
        tau: float,
        solid: np.ndarray | None = None,
        wall_velocity: tuple[float, float] = (0.0, 0.0),
        moving_wall_mask: np.ndarray | None = None,
        force: tuple[float, float] = (0.0, 0.0),
        rho0: float = 1.0,
    ) -> None:
        if tau <= 0.5:
            raise ValueError(f"Relaxation time tau must exceed 0.5 for positive viscosity, got {tau}.")
        self.ny = ny
        self.nx = nx
        self.tau = float(tau)
        self.omega = 1.0 / self.tau
        self.nu = CS2 * (self.tau - 0.5)
        self.rho0 = float(rho0)
        self.fx, self.fy = float(force[0]), float(force[1])
        self.uw_x, self.uw_y = float(wall_velocity[0]), float(wall_velocity[1])

        if solid is None:
            self.solid = np.zeros((ny, nx), dtype=bool)
        else:
            if solid.shape != (ny, nx):
                raise ValueError(f"solid mask shape {solid.shape} does not match grid {(ny, nx)}.")
            self.solid = solid.astype(bool, copy=True)
        self.fluid = ~self.solid

        if moving_wall_mask is None:
            self.moving_wall_mask = np.zeros((ny, nx), dtype=bool)
        else:
            if moving_wall_mask.shape != (ny, nx):
                raise ValueError(
                    f"moving_wall_mask shape {moving_wall_mask.shape} does not match grid {(ny, nx)}."
                )
            self.moving_wall_mask = moving_wall_mask.astype(bool, copy=True) & self.solid

        # Precompute boolean masks of fluid nodes receiving a link from a solid (or moving-wall) neighbor.
        self._bb_masks: list[np.ndarray] = []
        self._mv_masks: list[np.ndarray] = []
        for i in range(9):
            if i == 0:
                self._bb_masks.append(np.zeros((ny, nx), dtype=bool))
                self._mv_masks.append(np.zeros((ny, nx), dtype=bool))
                continue
            src_solid = np.roll(self.solid, shift=(int(D2Q9_CY[i]), int(D2Q9_CX[i])), axis=(0, 1))
            src_moving = np.roll(self.moving_wall_mask, shift=(int(D2Q9_CY[i]), int(D2Q9_CX[i])), axis=(0, 1))
            self._bb_masks.append(self.fluid & src_solid)
            self._mv_masks.append(self.fluid & src_moving)

        rho_init = np.full((ny, nx), self.rho0, dtype=np.float64)
        u_zero = np.zeros((ny, nx), dtype=np.float64)
        self.f = equilibrium_d2q9(rho_init, u_zero, u_zero)

    def macroscopic(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (rho, ux, uy) with Guo half-force velocity shift on fluid nodes."""
        rho, ux, uy = compute_moments_d2q9(self.f)
        if self.fx != 0.0 or self.fy != 0.0:
            inv_rho = np.divide(1.0, rho, out=np.zeros_like(rho), where=rho > 0.0)
            ux = ux + 0.5 * self.fx * inv_rho
            uy = uy + 0.5 * self.fy * inv_rho
        ux = np.where(self.fluid, ux, 0.0)
        uy = np.where(self.fluid, uy, 0.0)
        return rho, ux, uy

    def step(
        self,
        inlet_ux: np.ndarray | None = None,
        inlet_uy: np.ndarray | None = None,
        outlet_rho: float | None = None,
    ) -> None:
        """Advance the lattice by one BGK collide + periodic stream + bounce-back step."""
        rho, ux, uy = self.macroscopic()
        feq = equilibrium_d2q9(rho, ux, uy)
        f_post = self.f - self.omega * (self.f - feq)
        if self.fx != 0.0 or self.fy != 0.0:
            f_post = f_post + _guo_forcing_source(ux, uy, self.fx, self.fy, self.tau)

        f_next = np.empty_like(f_post)
        f_next[0] = f_post[0]
        for i in range(1, 9):
            f_next[i] = np.roll(f_post[i], shift=(int(D2Q9_CY[i]), int(D2Q9_CX[i])), axis=(0, 1))
            bb = self._bb_masks[i]
            if np.any(bb):
                opp = int(D2Q9_OPP[i])
                f_next[i][bb] = f_post[opp][bb]
                if self.uw_x != 0.0 or self.uw_y != 0.0:
                    mv = self._mv_masks[i]
                    if np.any(mv):
                        cu_w = float(D2Q9_CX[i]) * self.uw_x + float(D2Q9_CY[i]) * self.uw_y
                        f_next[i][mv] += 6.0 * D2Q9_W[i] * self.rho0 * cu_w

        if inlet_ux is not None:
            uy_in = np.zeros_like(inlet_ux) if inlet_uy is None else inlet_uy
            _apply_zou_he_inlet_left(f_next, inlet_ux, uy_in)
        if outlet_rho is not None:
            _apply_zou_he_outlet_right(f_next, rho_out=outlet_rho)

        # Keep solid-node populations finite at equilibrium to avoid numerical drift.
        for i in range(9):
            f_next[i][self.solid] = D2Q9_W[i] * self.rho0
        self.f = f_next


def compute_vorticity(ux: np.ndarray, uy: np.ndarray, fluid: np.ndarray | None = None) -> np.ndarray:
    """Compute 2D z-vorticity omega_z = du_y/dx - du_x/dy via central differences."""
    duy_dx = np.gradient(uy, axis=1)
    dux_dy = np.gradient(ux, axis=0)
    omega = duy_dx - dux_dy
    if fluid is not None:
        omega = np.where(fluid, omega, 0.0)
    return omega


@dataclass
class PoiseuilleResult:
    ny: int
    nx: int
    tau: float
    nu: float
    steps: int
    channel_height: float
    force_x: float
    y_coords: np.ndarray
    ux_num: np.ndarray
    ux_exact: np.ndarray
    l2_rel_error: float
    linf_rel_error: float
    mass_rel_drift: float
    u_max_num: float
    u_max_exact: float
    elapsed_s: float
    mlups: float


def run_poiseuille_flow(
    ny: int = 26,
    nx: int = 4,
    tau: float = 0.8,
    force_x: float = 1e-5,
    steps: int = 6500,
    rho0: float = 1.0,
) -> PoiseuilleResult:
    """Run periodic body-forced Poiseuille channel flow and compare to the analytical parabola."""
    solid = np.zeros((ny, nx), dtype=bool)
    solid[0, :] = True
    solid[-1, :] = True
    solver = LBM2Q9(ny=ny, nx=nx, tau=tau, solid=solid, force=(force_x, 0.0), rho0=rho0)

    initial_mass = float(np.sum(solver.f[:, solver.fluid]))
    t0 = time.perf_counter()
    for _ in range(steps):
        solver.step()
    elapsed = time.perf_counter() - t0

    rho, ux, _ = solver.macroscopic()
    final_mass = float(np.sum(rho[solver.fluid]))
    mass_rel_drift = abs(final_mass - initial_mass) / initial_mass

    # Half-way bounce-back places walls at y = 0.5 and y = ny - 1.5, giving H = ny - 2.
    h = float(ny - 2)
    y_fluid = np.arange(1, ny - 1, dtype=np.float64) - 0.5
    ux_num = np.mean(ux[1:-1, :], axis=1)
    ux_exact = (force_x / (2.0 * rho0 * solver.nu)) * y_fluid * (h - y_fluid)

    diff = ux_num - ux_exact
    l2_rel_error = float(np.linalg.norm(diff) / np.linalg.norm(ux_exact))
    linf_rel_error = float(np.max(np.abs(diff)) / np.max(np.abs(ux_exact)))
    mlups = (ny * nx * steps) / max(elapsed, 1e-12) / 1e6

    return PoiseuilleResult(
        ny=ny,
        nx=nx,
        tau=tau,
        nu=solver.nu,
        steps=steps,
        channel_height=h,
        force_x=force_x,
        y_coords=y_fluid,
        ux_num=ux_num,
        ux_exact=ux_exact,
        l2_rel_error=l2_rel_error,
        linf_rel_error=linf_rel_error,
        mass_rel_drift=mass_rel_drift,
        u_max_num=float(np.max(ux_num)),
        u_max_exact=float(force_x * h * h / (8.0 * rho0 * solver.nu)),
        elapsed_s=elapsed,
        mlups=mlups,
    )


@dataclass
class CavityResult:
    size: int
    reynolds: float
    tau: float
    u_lid: float
    steps: int
    ux: np.ndarray
    uy: np.ndarray
    vorticity: np.ndarray
    vortex_center_norm: tuple[float, float]
    vortex_min_omega: float
    mass_rel_drift: float
    elapsed_s: float
    mlups: float


def run_lid_driven_cavity(
    size: int = 49,
    reynolds: float = 100.0,
    u_lid: float = 0.08,
    steps: int = 3500,
    rho0: float = 1.0,
) -> CavityResult:
    """Run the 2D lid-driven cavity flow and locate the primary clockwise vortex center."""
    solid = np.zeros((size, size), dtype=bool)
    solid[0, :] = True
    solid[-1, :] = True
    solid[:, 0] = True
    solid[:, -1] = True

    moving_wall = np.zeros((size, size), dtype=bool)
    moving_wall[-1, 1:-1] = True

    h = float(size - 2)
    nu = u_lid * h / reynolds
    tau = 0.5 + nu / CS2
    solver = LBM2Q9(
        ny=size,
        nx=size,
        tau=tau,
        solid=solid,
        wall_velocity=(u_lid, 0.0),
        moving_wall_mask=moving_wall,
        rho0=rho0,
    )

    initial_mass = float(np.sum(solver.f[:, solver.fluid]))
    t0 = time.perf_counter()
    for _ in range(steps):
        solver.step()
    elapsed = time.perf_counter() - t0

    rho, ux, uy = solver.macroscopic()
    final_mass = float(np.sum(rho[solver.fluid]))
    mass_rel_drift = abs(final_mass - initial_mass) / initial_mass

    omega = compute_vorticity(ux, uy, fluid=solver.fluid)
    # Locate the primary interior vortex center as the minimum speed point in the core region.
    speed_sq = ux * ux + uy * uy
    iy0, iy1 = int(0.35 * size), int(0.90 * size)
    ix0, ix1 = int(0.25 * size), int(0.85 * size)
    core_speed = speed_sq[iy0:iy1, ix0:ix1]
    rel_y, rel_x = np.unravel_index(int(np.argmin(core_speed)), core_speed.shape)
    cy = iy0 + rel_y
    cx = ix0 + rel_x
    center_norm = ((cx - 0.5) / h, (cy - 0.5) / h)

    # Measure primary core vorticity strictly away from the singular top-lid boundary layer.
    interior_omega = omega[2 : size - 3, 2 : size - 2]
    mlups = (size * size * steps) / max(elapsed, 1e-12) / 1e6

    return CavityResult(
        size=size,
        reynolds=reynolds,
        tau=tau,
        u_lid=u_lid,
        steps=steps,
        ux=ux,
        uy=uy,
        vorticity=omega,
        vortex_center_norm=center_norm,
        vortex_min_omega=float(np.min(interior_omega)),
        mass_rel_drift=mass_rel_drift,
        elapsed_s=elapsed,
        mlups=mlups,
    )


@dataclass
class CylinderWakeResult:
    ny: int
    nx: int
    radius: float
    center: tuple[float, float]
    reynolds: float
    tau: float
    u_inlet_max: float
    steps: int
    ux: np.ndarray
    uy: np.ndarray
    vorticity: np.ndarray
    wake_max_abs_omega: float
    wake_upper_omega_min: float
    wake_lower_omega_max: float
    recirculation_length: float
    elapsed_s: float
    mlups: float


def run_cylinder_wake(
    nx: int = 128,
    ny: int = 48,
    radius: float = 6.0,
    center: tuple[float, float] | None = None,
    reynolds: float = 30.0,
    u_inlet_max: float = 0.08,
    steps: int = 1400,
    rho0: float = 1.0,
) -> CylinderWakeResult:
    """Run 2D Poiseuille-inlet flow past a circular cylinder and detect counter-rotating wake vortices."""
    if center is None:
        center = (float(nx) * 0.22, float(ny - 1) * 0.5)
    cx, cy = center

    yy, xx = np.mgrid[0:ny, 0:nx]
    solid = np.zeros((ny, nx), dtype=bool)
    solid[0, :] = True
    solid[-1, :] = True
    solid |= ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius * radius

    # Parabolic inlet velocity profile.
    h = float(ny - 2)
    y_dist = np.clip(np.arange(ny, dtype=np.float64) - 0.5, 0.0, h)
    u_in_x_full = 4.0 * u_inlet_max * (y_dist / h) * (1.0 - y_dist / h)
    u_in_x_full[0] = 0.0
    u_in_x_full[-1] = 0.0
    u_in_y = np.zeros(ny, dtype=np.float64)

    u_mean = (2.0 / 3.0) * u_inlet_max
    nu = u_mean * (2.0 * radius) / reynolds
    tau = 0.5 + nu / CS2

    solver = LBM2Q9(ny=ny, nx=nx, tau=tau, solid=solid, rho0=rho0)
    ramp_steps = max(1, min(200, steps // 5))

    t0 = time.perf_counter()
    for step_idx in range(steps):
        ramp = 0.5 * (1.0 - np.cos(np.pi * min(1.0, (step_idx + 1) / ramp_steps)))
        solver.step(inlet_ux=ramp * u_in_x_full, inlet_uy=u_in_y, outlet_rho=rho0)
    elapsed = time.perf_counter() - t0

    _, ux, uy = solver.macroscopic()
    omega = compute_vorticity(ux, uy, fluid=solver.fluid)

    # Sample the downstream wake region behind the cylinder, away from channel walls.
    x_start = int(np.ceil(cx + radius + 1.0))
    x_end = min(nx - 4, int(np.ceil(cx + 8.0 * radius)))
    y_mid = int(round(cy))
    wake_upper = omega[y_mid : ny - 4, x_start:x_end]
    wake_lower = omega[4:y_mid, x_start:x_end]
    wake_all = omega[4 : ny - 4, x_start:x_end]

    # Measure centerline recirculation zone length (where u_x < 0 behind the cylinder).
    centerline = ux[y_mid, int(np.ceil(cx + radius + 1.0)) : nx - 2]
    neg_idx = np.where(centerline < 0.0)[0]
    recirc_len = float(neg_idx[-1] + 1) if neg_idx.size > 0 else 0.0
    mlups = (ny * nx * steps) / max(elapsed, 1e-12) / 1e6

    return CylinderWakeResult(
        ny=ny,
        nx=nx,
        radius=radius,
        center=center,
        reynolds=reynolds,
        tau=tau,
        u_inlet_max=u_inlet_max,
        steps=steps,
        ux=ux,
        uy=uy,
        vorticity=omega,
        wake_max_abs_omega=float(np.max(np.abs(wake_all))),
        wake_upper_omega_min=float(np.min(wake_upper)),
        wake_lower_omega_max=float(np.max(wake_lower)),
        recirculation_length=recirc_len,
        elapsed_s=elapsed,
        mlups=mlups,
    )


# ---------------------------------------------------------------------------
# 2D Lennard-Jones Molecular Dynamics (Velocity Verlet + PBC + MIC + g(r))
# ---------------------------------------------------------------------------


def minimum_image(delta: np.ndarray, box_length: np.ndarray) -> np.ndarray:
    """Apply the minimum-image convention to displacement vectors."""
    return delta - box_length * np.round(delta / box_length)


def init_lattice_2d(
    n_particles: int,
    density: float,
    lattice: Literal["triangular", "square"] = "square",
) -> tuple[np.ndarray, np.ndarray]:
    """Initialize 2D particle positions on a periodic lattice without overlaps.

    Returns
    -------
    positions : np.ndarray of shape (n_particles, 2)
    box : np.ndarray of shape (2,) holding (Lx, Ly)
    """
    if n_particles <= 0 or density <= 0.0:
        raise ValueError("n_particles and density must be positive.")

    if lattice == "square":
        side = int(np.ceil(np.sqrt(n_particles)))
        box_l = np.sqrt(n_particles / density)
        box = np.array([box_l, box_l], dtype=np.float64)
        spacing = box_l / side
        coords = []
        for iy in range(side):
            for ix in range(side):
                if len(coords) == n_particles:
                    break
                coords.append([(ix + 0.5) * spacing, (iy + 0.5) * spacing])
        return np.array(coords, dtype=np.float64), box

    if lattice == "triangular":
        target_ratio = 2.0 / np.sqrt(3.0)
        best_pair: tuple[int, int] | None = None
        best_score = np.inf
        for cand_ny in range(2, n_particles + 1, 2):
            if n_particles % cand_ny == 0:
                cand_nx = n_particles // cand_ny
                score = abs((cand_nx / cand_ny) - target_ratio)
                if score < best_score:
                    best_score = score
                    best_pair = (cand_nx, cand_ny)
        if best_pair is not None and best_score < 0.75:
            nx, ny = best_pair
        else:
            nx = int(np.ceil(np.sqrt(n_particles * target_ratio)))
            ny = int(np.ceil(n_particles / nx))
            # Ensure ny is even so alternating rows wrap seamlessly across the periodic y boundary.
            if ny % 2 == 1:
                ny += 1
        a = np.sqrt(2.0 / (np.sqrt(3.0) * density))
        lx = nx * a
        ly = ny * a * np.sqrt(3.0) / 2.0
        box = np.array([lx, ly], dtype=np.float64)
        coords = []
        for iy in range(ny):
            x_shift = 0.5 * a if (iy % 2 == 1) else 0.0
            for ix in range(nx):
                if len(coords) == n_particles:
                    break
                x = (ix * a + x_shift + 0.25 * a) % lx
                y = (iy * a * np.sqrt(3.0) / 2.0 + 0.25 * a) % ly
                coords.append([x, y])
        return np.array(coords, dtype=np.float64), box

    raise ValueError(f"Unsupported lattice type: {lattice!r}.")


def init_velocities_2d(
    n_particles: int,
    temperature: float,
    rng: np.random.Generator,
    mass: float = 1.0,
    remove_com_dof: bool = True,
) -> np.ndarray:
    """Sample Gaussian velocities, remove COM drift, and rescale to exact target temperature."""
    vel = rng.standard_normal((n_particles, 2))
    vel -= np.mean(vel, axis=0, keepdims=True)
    current_t = compute_temperature_2d(vel, mass=mass, remove_com_dof=remove_com_dof)
    if current_t > 0.0:
        vel *= np.sqrt(temperature / current_t)
    return vel


def compute_temperature_2d(
    velocities: np.ndarray,
    mass: float = 1.0,
    remove_com_dof: bool = True,
) -> float:
    """Compute instantaneous 2D kinetic temperature (k_B = 1)."""
    n_particles = velocities.shape[0]
    dof = 2 * (n_particles - 1) if (remove_com_dof and n_particles > 1) else 2 * n_particles
    ke = 0.5 * mass * float(np.sum(velocities * velocities))
    return 2.0 * ke / dof


def lj_forces_and_potential(
    positions: np.ndarray,
    box: np.ndarray,
    rcut: float = 2.5,
    epsilon: float = 1.0,
    sigma: float = 1.0,
    shift: Literal["force", "potential", "none"] = "force",
) -> tuple[np.ndarray, float]:
    """Compute 2D Lennard-Jones forces and potential energy with PBC and minimum image.

    The default ``shift="force"`` uses the force-shifted LJ potential so both V(r) and
    F(r) vanish continuously at ``rcut``, eliminating cutoff impulses in NVE dynamics.
    """
    n = positions.shape[0]
    if rcut > 0.5 * float(np.min(box)):
        raise ValueError(
            f"Cutoff rcut={rcut:.3f} exceeds half the minimum box length {0.5 * float(np.min(box)):.3f}."
        )

    # Pairwise minimum-image displacement r_ij = r_i - r_j, shape (n, n, 2).
    dr = positions[:, None, :] - positions[None, :, :]
    dr = minimum_image(dr, box[None, None, :])
    r2 = np.sum(dr * dr, axis=-1)
    np.fill_diagonal(r2, np.inf)

    rcut2 = rcut * rcut
    mask = r2 < rcut2

    inv_r2 = np.zeros_like(r2)
    inv_r2[mask] = (sigma * sigma) / r2[mask]
    inv_r6 = inv_r2 * inv_r2 * inv_r2
    inv_r12 = inv_r6 * inv_r6

    f_over_r = np.zeros_like(r2)
    pair_v = np.zeros_like(r2)
    f_over_r[mask] = 24.0 * epsilon * (2.0 * inv_r12[mask] - inv_r6[mask]) / r2[mask]
    pair_v[mask] = 4.0 * epsilon * (inv_r12[mask] - inv_r6[mask])

    if shift in ("potential", "force"):
        sr2_c = (sigma / rcut) ** 2
        sr6_c = sr2_c * sr2_c * sr2_c
        sr12_c = sr6_c * sr6_c
        v_c = 4.0 * epsilon * (sr12_c - sr6_c)
        if shift == "potential":
            pair_v[mask] -= v_c
        else:
            f_c = 24.0 * epsilon * (2.0 * sr12_c - sr6_c) / rcut
            r = np.sqrt(r2[mask])
            pair_v[mask] += -v_c + (r - rcut) * f_c
            f_over_r[mask] -= f_c / r

    forces = np.sum(f_over_r[:, :, None] * dr, axis=1)
    potential = 0.5 * float(np.sum(pair_v))
    return forces, potential


def compute_radial_distribution_2d(
    positions: np.ndarray,
    box: np.ndarray,
    r_max: float | None = None,
    n_bins: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the 2D radial distribution function g(r) for a single configuration."""
    n = positions.shape[0]
    half_box = 0.5 * float(np.min(box))
    if r_max is None:
        r_max = half_box
    if r_max > half_box + 1e-12:
        raise ValueError(f"r_max={r_max:.3f} exceeds half box length {half_box:.3f}.")

    iu, ju = np.triu_indices(n, k=1)
    dr = minimum_image(positions[iu] - positions[ju], box[None, :])
    dists = np.linalg.norm(dr, axis=1)
    dists = dists[dists < r_max]

    edges = np.linspace(0.0, r_max, n_bins + 1)
    counts, _ = np.histogram(dists, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    annulus_area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    density = n / float(box[0] * box[1])
    g_r = (2.0 * counts) / (n * density * annulus_area)
    return centers, g_r


def find_gr_first_peak(r: np.ndarray, g_r: np.ndarray, r_min: float = 0.6) -> tuple[float, float]:
    """Return (r_peak, g_peak) for the primary coordination-shell peak of g(r)."""
    valid = r >= r_min
    r_sub = r[valid]
    g_sub = g_r[valid]
    idx = int(np.argmax(g_sub))
    return float(r_sub[idx]), float(g_sub[idx])


@dataclass
class LJMDResult:
    n_particles: int
    box: np.ndarray
    density: float
    dt: float
    steps: int
    rcut: float
    shift: str
    energies_total: np.ndarray
    energies_kinetic: np.ndarray
    energies_potential: np.ndarray
    temperatures: np.ndarray
    mean_temperature: float
    relative_energy_drift: float
    max_relative_energy_drift: float
    com_momentum_norm: float
    r_grid: np.ndarray
    g_r: np.ndarray
    g_r_peak_r: float
    g_r_peak_val: float
    final_positions: np.ndarray
    final_velocities: np.ndarray
    elapsed_s: float
    particle_steps_per_s: float


def run_lj_md_nve(
    n_particles: int = 64,
    density: float = 0.72,
    temperature: float = 1.0,
    dt: float = 0.002,
    equil_steps: int = 400,
    prod_steps: int = 1200,
    rcut: float = 2.5,
    shift: Literal["force", "potential", "none"] = "force",
    lattice: Literal["triangular", "square"] = "triangular",
    gr_bins: int = 64,
    gr_sample_every: int = 10,
    seed: int = 42,
    mass: float = 1.0,
) -> LJMDResult:
    """Run 2D Lennard-Jones NVE Molecular Dynamics using Velocity Verlet."""
    rng = np.random.default_rng(seed)
    pos, box = init_lattice_2d(n_particles, density, lattice=lattice)
    actual_density = n_particles / float(box[0] * box[1])
    vel = init_velocities_2d(n_particles, temperature, rng, mass=mass, remove_com_dof=True)
    forces, pot = lj_forces_and_potential(pos, box, rcut=rcut, shift=shift)

    # Brief velocity-rescaling equilibration to relax lattice strain before NVE production.
    for step_idx in range(equil_steps):
        vel += (0.5 * dt / mass) * forces
        pos = (pos + dt * vel) % box
        forces, pot = lj_forces_and_potential(pos, box, rcut=rcut, shift=shift)
        vel += (0.5 * dt / mass) * forces
        if (step_idx + 1) % 25 == 0:
            vel -= np.mean(vel, axis=0, keepdims=True)
            t_cur = compute_temperature_2d(vel, mass=mass, remove_com_dof=True)
            if t_cur > 0.0:
                vel *= np.sqrt(temperature / t_cur)

    # Remove residual COM drift once at the start of strict NVE production.
    vel -= np.mean(vel, axis=0, keepdims=True)
    forces, pot = lj_forces_and_potential(pos, box, rcut=rcut, shift=shift)

    energies_k = np.empty(prod_steps, dtype=np.float64)
    energies_u = np.empty(prod_steps, dtype=np.float64)
    energies_e = np.empty(prod_steps, dtype=np.float64)
    temps = np.empty(prod_steps, dtype=np.float64)

    r_max = min(0.5 * float(np.min(box)), 4.0)
    g_accum = np.zeros(gr_bins, dtype=np.float64)
    g_count = 0
    r_grid = np.empty(gr_bins, dtype=np.float64)

    t0 = time.perf_counter()
    for step_idx in range(prod_steps):
        vel += (0.5 * dt / mass) * forces
        pos = (pos + dt * vel) % box
        forces, pot = lj_forces_and_potential(pos, box, rcut=rcut, shift=shift)
        vel += (0.5 * dt / mass) * forces

        ke = 0.5 * mass * float(np.sum(vel * vel))
        energies_k[step_idx] = ke
        energies_u[step_idx] = pot
        energies_e[step_idx] = ke + pot
        temps[step_idx] = compute_temperature_2d(vel, mass=mass, remove_com_dof=True)

        if step_idx % gr_sample_every == 0:
            r_grid, g_cur = compute_radial_distribution_2d(pos, box, r_max=r_max, n_bins=gr_bins)
            g_accum += g_cur
            g_count += 1
    elapsed = time.perf_counter() - t0

    g_r = g_accum / max(g_count, 1)
    peak_r, peak_val = find_gr_first_peak(r_grid, g_r)

    e0 = float(energies_e[0])
    scale = max(abs(e0), 1e-12)
    rel_drift = abs(float(energies_e[-1]) - e0) / scale
    max_rel_drift = float(np.max(np.abs(energies_e - e0))) / scale
    com_p = float(np.linalg.norm(mass * np.sum(vel, axis=0)))
    ps_per_s = (n_particles * prod_steps) / max(elapsed, 1e-12)

    return LJMDResult(
        n_particles=n_particles,
        box=box,
        density=actual_density,
        dt=dt,
        steps=prod_steps,
        rcut=rcut,
        shift=shift,
        energies_total=energies_e,
        energies_kinetic=energies_k,
        energies_potential=energies_u,
        temperatures=temps,
        mean_temperature=float(np.mean(temps)),
        relative_energy_drift=rel_drift,
        max_relative_energy_drift=max_rel_drift,
        com_momentum_norm=com_p,
        r_grid=r_grid,
        g_r=g_r,
        g_r_peak_r=peak_r,
        g_r_peak_val=peak_val,
        final_positions=pos,
        final_velocities=vel,
        elapsed_s=elapsed,
        particle_steps_per_s=ps_per_s,
    )


def run_benchmark() -> str:
    """Run CPU physics benchmarks for D2Q9 BGK LBM and 2D LJ Velocity Verlet MD."""
    eq_err = verify_equilibrium_moments(seed=0, shape=(16, 16))
    pois = run_poiseuille_flow(ny=26, nx=4, tau=0.8, force_x=1e-5, steps=6500)
    cav = run_lid_driven_cavity(size=49, reynolds=100.0, u_lid=0.08, steps=3500)
    cyl = run_cylinder_wake(nx=128, ny=48, radius=6.0, reynolds=30.0, u_inlet_max=0.08, steps=1400)
    md = run_lj_md_nve(
        n_particles=64,
        density=0.72,
        temperature=1.0,
        dt=0.002,
        equil_steps=400,
        prod_steps=1200,
        rcut=2.5,
        shift="force",
        seed=42,
    )

    lines = [
        "### D2Q9 BGK LBM & 2D Lennard-Jones Velocity Verlet (CPU Physics Simulation)",
        "",
        "All measurements run in single-threaded NumPy on CPU (`OMP_NUM_THREADS=1`).",
        "",
        "### D2Q9 Equilibrium Moments",
        f"- Max density residual: `{eq_err['max_rho_err']:.3e}`",
        f"- Max x-momentum residual: `{eq_err['max_jx_err']:.3e}`",
        f"- Max y-momentum residual: `{eq_err['max_jy_err']:.3e}`",
        f"- Max stress-tensor residual: `{eq_err['max_stress_err']:.3e}`",
        "",
        "### Poiseuille Channel Flow (D2Q9 BGK + Guo Forcing)",
        f"- Grid: `{pois.ny}x{pois.nx}` (channel height `H={pois.channel_height:.0f}`), `tau={pois.tau:.3f}`, `steps={pois.steps}`",
        f"- Relative L2 error vs exact parabola: `{pois.l2_rel_error:.3e}` (Linf: `{pois.linf_rel_error:.3e}`)",
        f"- Centerline velocity: `{pois.u_max_num:.6f}` vs exact `{pois.u_max_exact:.6f}`",
        f"- Mass relative drift: `{pois.mass_rel_drift:.3e}`",
        f"- Throughput: `{pois.mlups:.2f}` MLUPS (`{pois.elapsed_s * 1e3:.1f}` ms)",
        "",
        "### Lid-Driven Cavity & Cylinder Wake Vortices (D2Q9 BGK)",
        f"- Cavity (`{cav.size}x{cav.size}`, `Re={cav.reynolds:.0f}`, `steps={cav.steps}`): "
        f"primary vortex center `({cav.vortex_center_norm[0]:.3f}, {cav.vortex_center_norm[1]:.3f})`, "
        f"min interior vorticity `{cav.vortex_min_omega:.4e}`, mass drift `{cav.mass_rel_drift:.3e}`, "
        f"`{cav.mlups:.2f}` MLUPS (`{cav.elapsed_s * 1e3:.1f}` ms)",
        f"- Cylinder wake (`{cyl.nx}x{cyl.ny}`, `R={cyl.radius:.1f}`, `Re={cyl.reynolds:.0f}`, `steps={cyl.steps}`): "
        f"upper/lower wake omega extrema `({cyl.wake_upper_omega_min:.4e}, {cyl.wake_lower_omega_max:.4e})`, "
        f"recirculation length `{cyl.recirculation_length:.1f}` lu, "
        f"`{cyl.mlups:.2f}` MLUPS (`{cyl.elapsed_s * 1e3:.1f}` ms)",
        "",
        "### 2D Lennard-Jones NVE Molecular Dynamics (Velocity Verlet, CPU)",
        f"- System: `N={md.n_particles}`, `rho={md.density:.3f}`, box `({md.box[0]:.3f}, {md.box[1]:.3f})`, "
        f"`rcut={md.rcut:.2f}` ({md.shift}-shifted), `dt={md.dt}`, `prod_steps={md.steps}`",
        f"- Total energy relative drift (end vs start): `{md.relative_energy_drift:.3e}` "
        f"(max: `{md.max_relative_energy_drift:.3e}`)",
        f"- Total COM momentum norm: `{md.com_momentum_norm:.3e}`",
        f"- Mean kinetic temperature: `{md.mean_temperature:.4f}` (target `1.0000`)",
        f"- Radial distribution `g(r)` first peak: `r={md.g_r_peak_r:.3f}`, `g(r)={md.g_r_peak_val:.3f}`",
        f"- Throughput: `{md.particle_steps_per_s:.2e}` particle-steps/s (`{md.elapsed_s * 1e3:.1f}` ms)",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
