import numpy as np

def hamiltonian(E_J, E_C,n_g,N_c):
    """
    H = 4 E_C (n-n_g)^2 - E_J cos(phi) in the charge basis n = -N_c,...,N_c.

    returns the (2 N_c + 1) x (2 N_c + 1) tridiagonal matrix:
    4 E_C (n-n_g)^2 on diagonal and -E_J/2 on the two neighboring diagonals.
    """

    n = np.arange(-N_c, N_c +1)
    off = np.full(len(n)-1,-E_J/2)
    return np.diag(4 * E_C * (n - n_g) ** 2) + np.diag(off,1) + np.diag(off,-1)

def N(H,N_c):
    M = H.shape[0]
    _,V = np.linalg.eigh(H)
    return V.conj().T @ np.diag(np.arange(-N_c,N_c+1)) @ V