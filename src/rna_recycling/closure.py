import numpy as np

def step_closure(c_eps: float, k_cap: float, J_max: float) -> float:
    """Finite-capacity step closure: j = min(k_cap * c_eps, J_max)."""
    return float(min(k_cap * float(c_eps), J_max))