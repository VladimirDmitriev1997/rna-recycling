import numpy as np

def projected_concentration(c, K, dV):
    """
    c_ε(t) = ∫ K(x) c(x,t) dx  ≈ sum(K * c) dV
    """
    return float((K * c).sum() * dV)