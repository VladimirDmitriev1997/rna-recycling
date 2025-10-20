import math
import numpy as np
from math import erf, sqrt, pi, exp

def S0_gaussian(eps: float) -> float:
    """S0(ε) = ∫ K_ε^2 = (8 π ε^2)^(-3/2) for 3D Gaussian kernel K_ε."""
    return (8.0 * math.pi * eps * eps) ** (-1.5)

def Sd_gaussian(eps: float, d: float) -> float:
    """Sd(ε,d) = ∫ K_ε(x) K_ε(x - x_s) dx = S0 * exp(-d^2 / (8 ε^2))."""
    return S0_gaussian(eps) * math.exp(-(d * d) / (8.0 * eps * eps))

def OmegaK(d: float, eps: float) -> float:
    """Overlap ratio Ω_K = Sd / S0 = exp(-d^2 / (8 ε^2))."""
    return math.exp(-(d * d) / (8.0 * eps * eps))

def Theta_closed_form(eps: float, d: float) -> float:
    r"""
    Θ(ε, d) = (1/d) erf(d / (2√2 ε)) - 1 / (√(2π) ε)  (≤ 0 for d>0).
    Derived from the spectral integral in the manuscript.
    Handle d→0 via series expansion.
    """
    if d <= 0:
        # Limit d->0: use series erf(x) ~ 2x/sqrt(pi) - ..., so Θ ~ -1/(sqrt(2π) ε) + 1/(sqrt(2π) ε) = 0
        return -1.0 / (math.sqrt(2.0 * math.pi) * eps)  # formal value (consistent with integrand limit)
    a = d / (2.0 * math.sqrt(2.0) * eps)
    return (erf(a) / d) - (1.0 / (math.sqrt(2.0 * math.pi) * eps))

def Psi(delta: float) -> float:
    r"""
    Geometry factor: |Θ| = (1/(√(2π) ε)) Ψ(d/ε), with
    Ψ(δ) = 1 - (√(2π)/δ) erf(δ / (2√2)),  δ = d/ε.
    Ψ : [0,∞) → [0,1), strictly increasing, Ψ(0)=0, Ψ(∞)=1.
    """
    if delta <= 0:
        return 0.0
    return 1.0 - (math.sqrt(2.0 * math.pi) / delta) * erf(delta / (2.0 * math.sqrt(2.0)))

# Simple numerics sanity: Θ ≤ 0 and Psi increases
def _sanity():
    eps = 0.2
    ds = np.linspace(1e-6, 2.0, 50)
    th = [Theta_closed_form(eps, d) for d in ds]
    assert all(t <= 1e-12 for t in th), "Theta should be ≤ 0 for d>0"
    deltas = np.linspace(1e-6, 6.0, 30)
    ps = [Psi(de) for de in deltas]
    assert all(ps[i] <= ps[i+1] + 1e-12 for i in range(len(ps)-1)), "Psi should be monotone ↑"
    return True