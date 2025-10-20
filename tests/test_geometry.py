import numpy as np
from rna_recycling.geometry import Theta_closed_form, Psi, S0_gaussian, Sd_gaussian, OmegaK

def test_overlap_relations():
    eps = 0.3
    d = 1.2
    s0 = S0_gaussian(eps)
    sd = Sd_gaussian(eps, d)
    assert np.isclose(sd / s0, OmegaK(d, eps), rtol=1e-12, atol=1e-12)

def test_theta_sign_and_limits():
    eps = 0.2
    ds = np.linspace(1e-6, 3.0, 40)
    th = [Theta_closed_form(eps, d) for d in ds]
    assert all(t <= 1e-12 for t in th)  # non-positive

def test_psi_monotone():
    deltas = np.linspace(1e-6, 6.0, 40)
    ps = [Psi(de) for de in deltas]
    assert all(ps[i] <= ps[i+1] + 1e-12 for i in range(len(ps)-1))
    assert ps[0] >= -1e-12 and ps[-1] < 1.0 + 1e-12