"""Gauss-Hermite quadrature implementation for quasistatic ensemble averaging."""

import numpy as np


def _gauss_hermite(N_q):
    """
    Compute Gauss-Hermite nodes and weights via the Golub-Welsch algorithm.

    Args
    ----
    N_q (int):
        Quadrature order.

    Returns
    -------
    tuple:
        Quadrature nodes and weights, respectively, as `numpy.ndarray` types.
    """
    if not isinstance(N_q, int) or N_q < 1:
        raise ValueError('`N_q` must be a positive integer.')

    # Construct the Jacobi matrix (main diagonal is zero for Hermite polynomials)
    k = np.arange(1, N_q)
    b = np.sqrt(k / 2.)
    J = np.diag(b, 1) + np.diag(b, -1)

    # Nodes correspond to eigenvalues (`x`) of J
    x, v = np.linalg.eigh(J)

    # Compute weights from the first component of each eigenvector (`v`)
    w = np.sqrt(np.pi) * (v[0, :] ** 2)

    return x, w


def _scaled_gauss_hermite(N_q, sigma):
    """
    Re-scale Gauss-Hermite nodes and weights for a zero-mean Gaussian
    distribution.

    Args
    ----
    N_q (int):
        Quadrature order.
    sigma (float):
        Standard deviation of the Gaussian distribution.

    Returns
    -------
    tuple:
        Re-scaled quadrature nodes and normalised quadrature weights,
        respectively, as `numpy.ndarray` types.
    """
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError('`sigma` must be finite and non-negative.')

    nodes, weights = _gauss_hermite(N_q)

    nodes *= np.sqrt(2.) * sigma
    weights /= np.sqrt(np.pi)

    return nodes, weights


def quasistatic_average(f, N_q, sigma):
    """
    Compute the quasistatic ensemble average via Gauss-Hermite quadrature.

    Args
    ----
    f (callable):
        Function that accepts a noise offset and returns the final density
        matrix.
    N_q (int):
        Quadrature order.
    sigma (float):
        Standard deviation of the quasistatic noise.

    Returns
    -------
    average (numpy.ndarray):
        Ensemble-averaged density matrix.
    """
    if not callable(f):
        raise TypeError('`f` must be callable.')

    nodes, weights = _scaled_gauss_hermite(N_q, sigma)

    average = 0.
    for x, w in zip(nodes, weights):
        average += w * f(x)

    return average
