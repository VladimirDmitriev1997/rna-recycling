import numpy as np

def gaussian_kernel_3d(Nx, Ny, Nz, Lx, Ly, Lz, eps):
    """
    Construct a discrete, periodic 3D Gaussian kernel K on a uniform grid of size (Nx,Ny,Nz)
    with physical domain lengths (Lx,Ly,Lz) and width `eps`. K is normalized so that sum(K)*dx*dy*dz ≈ 1.
    The kernel is centered at the origin (grid index [0,0,0]).
    """
    x = (np.arange(Nx) - (0)) * (Lx / Nx)
    y = (np.arange(Ny) - (0)) * (Ly / Ny)
    z = (np.arange(Nz) - (0)) * (Lz / Nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    r2 = X**2 + Y**2 + Z**2
    K = np.exp(-r2 / (4.0 * eps * eps)) / ((4.0 * np.pi * eps * eps) ** 1.5)
    # normalize discrete sum:
    dV = (Lx / Nx) * (Ly / Ny) * (Lz / Nz)
    K = K / (K.sum() * dV)
    return K

def shift_kernel_z(K, shift_cells):
    """Periodic shift of a kernel K by `shift_cells` along z (third axis)."""
    return np.roll(K, shift_cells, axis=2)