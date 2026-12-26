"""Unit and physics-verification tests for D2Q9 BGK LBM and 2D LJ Velocity Verlet MD."""

from __future__ import annotations

import numpy as np
import pytest

from physics_sciml_lab.lbm_verlet import (
    CS2,
    D2Q9_C,
    D2Q9_CX,
    D2Q9_CY,
    D2Q9_OPP,
    D2Q9_W,
    compute_radial_distribution_2d,
    compute_temperature_2d,
    find_gr_first_peak,
    init_lattice_2d,
    init_velocities_2d,
    lj_forces_and_potential,
    minimum_image,
    run_benchmark,
    run_cylinder_wake,
    run_lid_driven_cavity,
    run_lj_md_nve,
    run_poiseuille_flow,
    verify_equilibrium_moments,
)


def test_d2q9_lattice_symmetry_and_isotropy() -> None:
    assert np.isclose(np.sum(D2Q9_W), 1.0, atol=1e-15)
    assert np.allclose(D2Q9_OPP[D2Q9_OPP], np.arange(9))
    assert np.all(D2Q9_C[D2Q9_OPP] == -D2Q9_C)

    # First moment vanishes; second moment is isotropic with sound speed squared c_s^2 = 1/3.
    assert np.isclose(np.sum(D2Q9_W * D2Q9_CX), 0.0, atol=1e-15)
    assert np.isclose(np.sum(D2Q9_W * D2Q9_CY), 0.0, atol=1e-15)
    assert np.isclose(np.sum(D2Q9_W * D2Q9_CX * D2Q9_CX), CS2, atol=1e-15)
    assert np.isclose(np.sum(D2Q9_W * D2Q9_CY * D2Q9_CY), CS2, atol=1e-15)
    assert np.isclose(np.sum(D2Q9_W * D2Q9_CX * D2Q9_CY), 0.0, atol=1e-15)


def test_equilibrium_moments_exact() -> None:
    errs = verify_equilibrium_moments(seed=123, shape=(24, 24))
    assert errs["max_rho_err"] < 1e-14
    assert errs["max_jx_err"] < 1e-14
    assert errs["max_jy_err"] < 1e-14
    assert errs["max_stress_err"] < 1e-14


def test_poiseuille_analytical_profile() -> None:
    res = run_poiseuille_flow(ny=26, nx=4, tau=0.8, force_x=1e-5, steps=6000)
    assert res.l2_rel_error < 1e-2
    assert res.linf_rel_error < 2e-2
    assert res.mass_rel_drift < 1e-12
    assert abs(res.u_max_num - res.u_max_exact) / res.u_max_exact < 1e-2
    # Velocity profile must be symmetric about the channel centerline.
    assert np.allclose(res.ux_num, res.ux_num[::-1], rtol=1e-10, atol=1e-12)


def test_poiseuille_magic_tau_exactness() -> None:
    # At BGK magic relaxation tau = 0.5 + sqrt(3)/4, half-way bounce-back matches the parabola to machine accuracy.
    tau_magic = 0.5 + np.sqrt(3.0) / 4.0
    res = run_poiseuille_flow(ny=18, nx=4, tau=tau_magic, force_x=1e-5, steps=3500)
    assert res.l2_rel_error < 1e-3
    assert res.mass_rel_drift < 1e-12


def test_lid_driven_cavity_vortex_formation() -> None:
    res = run_lid_driven_cavity(size=41, reynolds=100.0, u_lid=0.08, steps=2500)
    cx, cy = res.vortex_center_norm
    # At Re=100, Ghia et al. (1982) primary vortex sits near (0.617, 0.734).
    assert 0.50 < cx < 0.75
    assert 0.55 < cy < 0.88
    assert res.vortex_min_omega < -1e-3
    assert res.mass_rel_drift < 1e-11


def test_cylinder_wake_vortices() -> None:
    res = run_cylinder_wake(nx=112, ny=44, radius=5.5, reynolds=30.0, u_inlet_max=0.08, steps=1100)
    # Counter-rotating vortex pair behind the cylinder: negative omega above centerline, positive below.
    assert res.wake_upper_omega_min < -5e-4
    assert res.wake_lower_omega_max > 5e-4
    assert res.recirculation_length > 1.0


def test_minimum_image_and_newton_third_law() -> None:
    box = np.array([10.0, 8.0])
    delta = np.array([[6.0, -5.0], [-9.2, 4.1]])
    wrapped = minimum_image(delta, box[None, :])
    assert np.allclose(wrapped, np.array([[-4.0, 3.0], [0.8, -3.9]]), atol=1e-14)

    pos, lj_box = init_lattice_2d(36, density=0.7, lattice="square")
    rng = np.random.default_rng(7)
    pos = (pos + rng.uniform(-0.1, 0.1, size=pos.shape)) % lj_box
    f1, u1 = lj_forces_and_potential(pos, lj_box, rcut=2.5, shift="force")
    assert np.linalg.norm(np.sum(f1, axis=0)) < 1e-12

    # Periodic translation invariance.
    shifted_pos = (pos + np.array([2.3, 4.7])) % lj_box
    f2, u2 = lj_forces_and_potential(shifted_pos, lj_box, rcut=2.5, shift="force")
    assert np.allclose(f1, f2, atol=1e-12)
    assert np.isclose(u1, u2, atol=1e-12)


@pytest.mark.parametrize("shift", ["potential", "force"])
def test_lj_force_matches_finite_difference(shift: str) -> None:
    box = np.array([10.0, 10.0])
    pos = np.array([[1.0, 1.0], [2.15, 1.4], [0.3, 9.5], [8.9, 1.2]])
    forces, _ = lj_forces_and_potential(pos, box, rcut=2.5, shift=shift)

    eps = 1e-6
    fd_forces = np.zeros_like(pos)
    for i in range(pos.shape[0]):
        for d in range(2):
            p_plus = pos.copy()
            p_minus = pos.copy()
            p_plus[i, d] = (p_plus[i, d] + eps) % box[d]
            p_minus[i, d] = (p_minus[i, d] - eps) % box[d]
            _, u_plus = lj_forces_and_potential(p_plus, box, rcut=2.5, shift=shift)
            _, u_minus = lj_forces_and_potential(p_minus, box, rcut=2.5, shift=shift)
            fd_forces[i, d] = -(u_plus - u_minus) / (2.0 * eps)

    assert np.allclose(forces, fd_forces, rtol=1e-6, atol=1e-6)


def test_lj_force_cutoff_continuity() -> None:
    box = np.array([12.0, 12.0])
    rcut = 2.5
    pos_in = np.array([[0.0, 0.0], [rcut - 1e-6, 0.0]])
    f_in, u_in = lj_forces_and_potential(pos_in, box, rcut=rcut, shift="force")
    assert np.linalg.norm(f_in) < 1e-5
    assert abs(u_in) < 1e-10


def test_temperature_and_velocity_init() -> None:
    rng = np.random.default_rng(11)
    vel = init_velocities_2d(48, temperature=1.35, rng=rng, mass=1.0, remove_com_dof=True)
    assert np.linalg.norm(np.mean(vel, axis=0)) < 1e-14
    assert np.isclose(compute_temperature_2d(vel, mass=1.0, remove_com_dof=True), 1.35, atol=1e-13)


def test_lj_nve_conservation_and_gr_peak() -> None:
    res = run_lj_md_nve(
        n_particles=64,
        density=0.72,
        temperature=1.0,
        dt=0.002,
        equil_steps=300,
        prod_steps=800,
        rcut=2.5,
        shift="force",
        seed=42,
    )
    assert res.relative_energy_drift < 1e-3
    assert res.max_relative_energy_drift < 2e-3
    assert res.com_momentum_norm < 1e-11
    assert 0.65 < res.mean_temperature < 1.35
    assert np.all(res.final_positions >= 0.0)
    assert np.all(res.final_positions < res.box[None, :])

    # Repulsive core must be depleted and primary coordination shell peak must sit near r ~ 1.1.
    core_mask = res.r_grid < 0.75
    assert np.all(res.g_r[core_mask] < 0.05)
    assert 0.95 < res.g_r_peak_r < 1.35
    assert res.g_r_peak_val > 1.8

    # Standalone helper agrees with run output.
    pr, pv = find_gr_first_peak(res.r_grid, res.g_r)
    assert pr == res.g_r_peak_r
    assert pv == res.g_r_peak_val


def test_velocity_verlet_second_order_energy_scaling() -> None:
    rng = np.random.default_rng(99)
    pos0, box = init_lattice_2d(36, density=0.65, lattice="triangular")
    vel0 = init_velocities_2d(36, temperature=0.9, rng=rng, mass=1.0, remove_com_dof=True)

    def _max_energy_error(dt: float, steps: int) -> float:
        pos = pos0.copy()
        vel = vel0.copy()
        forces, pot = lj_forces_and_potential(pos, box, rcut=2.5, shift="force")
        e0 = 0.5 * float(np.sum(vel * vel)) + pot
        max_err = 0.0
        for _ in range(steps):
            vel += 0.5 * dt * forces
            pos = (pos + dt * vel) % box
            forces, pot = lj_forces_and_potential(pos, box, rcut=2.5, shift="force")
            vel += 0.5 * dt * forces
            e = 0.5 * float(np.sum(vel * vel)) + pot
            max_err = max(max_err, abs(e - e0))
        return max_err

    err_coarse = _max_energy_error(dt=0.004, steps=100)
    err_fine = _max_energy_error(dt=0.002, steps=200)
    ratio = err_coarse / max(err_fine, 1e-15)
    assert 3.5 < ratio < 4.5


def test_radial_distribution_rejects_oversized_rmax() -> None:
    pos, box = init_lattice_2d(16, density=0.5, lattice="square")
    with pytest.raises(ValueError, match="exceeds half box length"):
        compute_radial_distribution_2d(pos, box, r_max=0.6 * float(np.min(box)))


def test_run_benchmark_format() -> None:
    out = run_benchmark()
    headings = [line for line in out.splitlines() if line.startswith("#")]
    assert len(headings) >= 4
    assert all(line.startswith("### ") for line in headings)
    assert "CPU" in out
