import numpy as np
from numpy.fft import rfftn, irfftn, fftn, ifftn, rfftfreq, fftfreq
from dataclasses import dataclass
from tqdm import tqdm

from ..kernels import gaussian_kernel_3d, shift_kernel_z
from ..projection import projected_concentration
from ..closure import step_closure

@dataclass
class State:
    c: np.ndarray
    Ck: np.ndarray
    j_queue: np.ndarray

def _k2_grid(Nx, Ny, Nz, Lx, Ly, Lz):
    """Squared wavenumbers for periodic box with physical lengths (Lx,Ly,Lz)."""
    kx = 2.0 * np.pi * fftfreq(Nx, d=Lx / Nx)
    ky = 2.0 * np.pi * fftfreq(Ny, d=Ly / Ny)
    kz = 2.0 * np.pi * fftfreq(Nz, d=Lz / Nz)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    return KX**2 + KY**2 + KZ**2

def simulate_d1_spectral(
    D=1.0, eps=0.2, d=1.0, tau=0.5, k_cap=1.0, J_max=1.0, c_infty=1.0,
    Lx=8.0, Ly=8.0, Lz=8.0, Nx=32, Ny=32, Nz=32, dt=1e-2, steps=200, progress=True
):
    """
    3D periodic spectral solver (semi-implicit exact in Fourier space) for:
        ∂_t c = D Δ c - j(t) K(x) + j(t-τ) K(x - x_s),   x_s = (0,0,d).
    Delay implemented with FIFO queue for j-history (integer multiple of dt).
    Sink/source kernels are discrete Gaussians normalized in physical measure.
    """

    # Grid & measures
    dx, dy, dz = Lx / Nx, Ly / Ny, Lz / Nz
    dV = dx * dy * dz

    # Kernels: centered at origin + shifted by integer cells along z
    K = gaussian_kernel_3d(Nx, Ny, Nz, Lx, Ly, Lz, eps)
    shift_cells = int(round(d / dz))
    d_actual = shift_cells * dz  # report actual shift back
    Ksrc = shift_kernel_z(K, shift_cells)

    # Fourier-space precomputations
    k2 = _k2_grid(Nx, Ny, Nz, Lx, Ly, Lz)
    E = np.exp(-D * k2 * dt)
    B = np.empty_like(E)
    mask = k2 > 0
    B[mask] = (1.0 - E[mask]) / (D * k2[mask])
    B[~mask] = dt  # k=0 mode

    # Precompute FFTs of kernels
    Kk = fftn(K)
    Ksrc_k = fftn(Ksrc)

    # Initial condition: uniform far-field
    c = np.full((Nx, Ny, Nz), float(c_infty), dtype=np.float64)
    Ck = fftn(c)

    # Delay queue for j(t)
    delay_steps = max(1, int(round(tau / dt)))
    j_queue = np.zeros(delay_steps, dtype=np.float64)

    t = 0.0
    times = np.zeros(steps+1)
    c_eps_hist = np.zeros(steps+1)
    j_hist = np.zeros(steps+1)

    # Initial projected concentration & flux
    c_eps = projected_concentration(c, K, dV)
    j = step_closure(c_eps, k_cap, J_max)

    times[0] = t
    c_eps_hist[0] = c_eps
    j_hist[0] = j

    iterator = range(1, steps+1)
    if progress:
        iterator = tqdm(iterator, desc="D1 spectral", ncols=100)

    for n in iterator:
        # Delayed source flux
        j_delay = float(j_queue[0])

        # Source term in Fourier space
        Sk = -j * Kk + j_delay * Ksrc_k

        # Advance in Fourier space (exact for linear term with const source on [t,t+dt])
        Ck = E * Ck + B * Sk
        c = np.real(ifftn(Ck))

        # Update time & observables
        t = n * dt
        c_eps = projected_concentration(c, K, dV)
        j = step_closure(c_eps, k_cap, J_max)

        # Rotate queue
        j_queue = np.roll(j_queue, -1)
        j_queue[-1] = j

        # Log
        times[n] = t
        c_eps_hist[n] = c_eps
        j_hist[n] = j

    out = dict(
        times=times, c_eps=c_eps_hist, j=j_hist,
        grid_shape=(Nx,Ny,Nz), L=(Lx,Ly,Lz), d_actual=d_actual, dt=dt
    )
    return out