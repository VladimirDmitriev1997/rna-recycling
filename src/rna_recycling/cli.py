import argparse
import numpy as np
import matplotlib.pyplot as plt
from .solvers.d1_fft import simulate_d1_spectral
from .params import D1Params

def main():
    p = argparse.ArgumentParser(description="Run D1 spectral solver demo.")
    p.add_argument("--D", type=float, default=1.0)
    p.add_argument("--eps", type=float, default=0.2)
    p.add_argument("--d", type=float, default=1.0)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--k-cap", type=float, default=1.0)
    p.add_argument("--J-max", type=float, default=1.0)
    p.add_argument("--c-infty", type=float, default=1.0)
    p.add_argument("--L", type=float, nargs=3, default=[8.0, 8.0, 8.0])
    p.add_argument("--N", type=int, nargs=3, default=[32, 32, 32])
    p.add_argument("--dt", type=float, default=1e-2)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    Lx, Ly, Lz = args.L
    Nx, Ny, Nz = args.N

    out = simulate_d1_spectral(
        D=args.D, eps=args.eps, d=args.d, tau=args.tau, k_cap=args.__dict__["k_cap"],
        J_max=args.__dict__["J_max"], c_infty=args.__dict__["c_infty"],
        Lx=Lx, Ly=Ly, Lz=Lz, Nx=Nx, Ny=Ny, Nz=Nz,
        dt=args.dt, steps=args.steps, progress=True
    )

    if args.plot:
        t = out["times"]
        c_eps = out["c_eps"]
        j = out["j"]
        fig, ax = plt.subplots(1, 2, figsize=(10,4))
        ax[0].plot(t, c_eps); ax[0].set_xlabel("t"); ax[0].set_ylabel("c_epsilon(t)")
        ax[1].plot(t, j); ax[1].set_xlabel("t"); ax[1].set_ylabel("j(t)")
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()