from dataclasses import dataclass

@dataclass
class D1Params:
    D: float = 1.0                    # diffusion coefficient
    eps: float = 0.2                  # Gaussian width (physical units)
    d: float = 1.0                    # source-sink separation (z-direction)
    tau: float = 0.5                  # residence time (delay)
    k_cap: float = 1.0                # low-occupancy capture coefficient
    J_max: float = 1.0                # conveyor ceiling (B_max / tau)
    c_infty: float = 1.0              # far-field concentration

    # numerics
    Lx: float = 8.0
    Ly: float = 8.0
    Lz: float = 8.0
    Nx: int = 32
    Ny: int = 32
    Nz: int = 32
    dt: float = 1e-2
    steps: int = 200