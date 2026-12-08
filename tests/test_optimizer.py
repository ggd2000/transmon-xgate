"Unit tests for the gradient and the optimizers tested against a quadratic function"

import numpy as np
from pytest import approx
from src.optimizer import optimize, optimize_ncg, gradient

a0, eps, eta_0, c, beta, M = np.array([0.1,0.2]), 0.0001, 1, 1e-4, 0.5, 35

def J(a):
    Jfunc = (a[0] + a[1] - 0.6)**2 + 10*(a[0] - a[1])**2
    return Jfunc

def test_gradient():
    assert gradient(J, np.array([0.2,0.2]), eps) == approx(np.array([-0.4,-0.4]))

def test_optimizer_grad_desc():
    afinal, _ = optimize(a0, eps, eta_0, c, beta, J, M)
    assert afinal == approx(np.array([0.3,0.3]), abs=1e-3)

def test_optimizer_ncg():
    afinal, _ = optimize_ncg(a0, eps, eta_0, c, beta, J, M)
    assert afinal == approx(np.array([0.3,0.3]), abs=1e-3)