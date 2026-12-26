"""CPU-verifiable symplectic integrators, HNN, PINNs, FNO zero-shot SR, D2Q9 LBM, 2D LJ Verlet MD, Lagrangian NN, O(1)-memory Neural ODE adjoint, DDPM vs Flow Matching phase space, and Split-Operator FFT Schrödinger TDSE."""

from physics_sciml_lab import (
    hamiltonian_nn,
    pinn_pde,
    fno_navier,
    lbm_verlet,
    lagrangian_nn,
    neural_ode_adjoint,
    diffusion_phys,
    spectral_schrodinger,
)

__all__ = [
    "hamiltonian_nn",
    "pinn_pde",
    "fno_navier",
    "lbm_verlet",
    "lagrangian_nn",
    "neural_ode_adjoint",
    "diffusion_phys",
    "spectral_schrodinger",
]
