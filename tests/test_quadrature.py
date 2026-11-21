"""Unit tests for functions associated with Gauss-Hermite quadrature."""

import numpy as np

from src.quadrature import (
        _gauss_hermite, 
        _scaled_gauss_hermite, 
        quasistatic_average
)


def test_gauss_hermite():
    """
    Verify that the numerical Gauss-Hermite quadrature implement is accurate for
    polynomials of degrees up to 2 * N_q - 1, for which exactness is
    theoretically guaranteed.
    """
    for N_q in [1, 5]:
        nodes, weights = _gauss_hermite(N_q)

        # Analytical degree-k Gaussian moments
        moments = np.zeros(2 * N_q)
        moments[0] = np.sqrt(np.pi)
        for k in range(2, 2 * N_q, 2):
            # Odd moments are zero by symmetry, so we skip them
            moments[k] = ((k - 1) / 2.) * moments[k - 2]

        # Compare numerical and analytical Gaussian moments
        for k in range(2 * N_q):
            numerical = np.sum(weights * (nodes ** k))
            analytical = moments[k]

            assert np.isclose(numerical, analytical, rtol = 1e-12, atol = 1e-12)


def test_scaled_gauss_hermite():
    """
    Verify that the scaled Gauss-Hermite quadrature implement reproduces the
    zeroth, first and second moments for a zero-mean Gaussian.
    """
    N_q = 5
    sigma = 0.5
    nodes, weights = _scaled_gauss_hermite(N_q, sigma)

    rtol = atol = 1e-12

    # Analytical moments
    moments = [1., 0., sigma ** 2]

    # Numerical moments
    numerical = [
            np.sum(weights),
            np.sum(weights * nodes),
            np.sum(weights * nodes ** 2)
    ]

    for k in range(3):
        analytical = moments[k]

        assert np.isclose(numerical[k], analytical, rtol=rtol, atol=atol)


def test_quasistatic_average():
    """
    Verify that the quasistatic ensemble average is calculated correctly.
    TBD, namely, still unsure on the structure of `quasistatic_average`. Might
    wait on density-matrix formulation.
    """
    pass
