"""
Validate Gauss-Hermite quadrature for quasistatic ensemble averaging against
dense, uniform-grid integration.
"""

import numpy as np
import matplotlib.pyplot as plt

from src.propagation import solve_ivp, quasistatic_noise
from src.transmon import hamiltonian


### Global constants

N_g = 200
L = 8.
N_q_values = [5, 9, 15, 25, 35, 50, 75, 100]
T = 10.
A = 0.1
sigma = 0.1
dt = 0.005
rtol = 1e-13
atol = 1e-13


### Functions

def pulse(t):
    """Representative charge-drive pulse."""
    return A*np.cos(w01*t)


def dense_grid_noise(sigma, N_g, times, L=8.):
    """
    Construct a quasistatic noise specification for dense, uniform-grid
    integration using the composite trapezoidal rule.

    Args
    ----
    sigma (float):
        Standard deviation of the quasistatic noise.
    N_g (int):
        Number of uniform-grid points.
    times (array-like):
        Temporal grid for propagation.
    L (float):
        Integration bound in units of the standard deviation.

    Returns
    -------
    tuple:
        Noise offsets, integration weights and temporal edges, respectively.
    """
    z = np.linspace(-L, L, N_g)
    h = 2.*L / (N_g - 1)

    # Trapezoidal weights
    w = np.ones(N_g)
    w[0] = 0.5
    w[-1] = 0.5

    # Incorporate the Gaussian weighting function
    weights = h*w*np.exp(-z**2 / 2.) / np.sqrt(2.*np.pi)

    # Normalise the integration weights
    weights /= np.sum(weights)

    nodes = sigma*z

    return nodes[:, None], weights, np.array([times[0], times[-1]])


### Routine

# Construct the transmon Hamiltonian and charge operator
E_C = 0.386
E_J = 45.*E_C
n_g = 0.
N_c = 8

H0 = hamiltonian(E_J, E_C, n_g, N_c)

n = np.arange(-N_c, N_c + 1)
N = -2.*np.diag(n).astype(float)

# Obtain the eigenenergies and eigenstates
E, V = np.linalg.eigh(H0)
psi0, psi1 = V[:, 0], V[:, 1]
w01 = E[1] - E[0]

times = np.array([0., T])


### Dense-grid convergence study

# N_g_values = [50, 100, 200]
# results = []
#
# for N_g_val in N_g_values:
#     noise = dense_grid_noise(sigma, N_g_val, times, L)
#
#     rho = solve_ivp(
#             H0, N, pulse, psi0, noise, dt,
#             rtol = rtol,
#             atol = atol
#     )
#     results.append(rho)
#
#     print(f'Completed N_g = {N_g_val}', flush=True)
#
# # Compare successive dense-grid solutions
# E_g = np.zeros(len(N_g_values) - 1)
#
# for j in range(1, len(N_g_values)):
#     E_g[j - 1] = np.linalg.norm(results[j] - results[j - 1])
#
#     print(
#             f'N_g = {N_g_values[j - 1]} -> {N_g_values[j]}: '
#             f'E = {E_g[j - 1]:.4e}'
#     )
#
# # Save numerical results
# np.savez(
#         'results/dense_grid_convergence.npz',
#         N_g_values = N_g_values,
#         E_g = E_g,
#         rho = np.array(results),
#         sigma = sigma,
#         dt = dt,
#         rtol = rtol,
#         atol = atol,
#         L = L,
#         T = T,
#         A = A,
#         E_C = E_C,
#         E_J = E_J,
#         n_g = n_g,
#         N_c = N_c
# )


### Load dense-grid reference solution

with np.load('results/dense_grid_convergence.npz') as data:
    N_g_values = data['N_g_values']
    rho_ref = data['rho'][N_g_values == N_g][0]


### Gauss-Hermite convergence study

results = []
E_q = np.zeros(len(N_q_values))

for j, N_q in enumerate(N_q_values):
    noise = quasistatic_noise(sigma, N_q, times)

    rho = solve_ivp(
            H0, N, pulse, psi0, noise, dt,
            rtol = rtol,
            atol = atol
    )
    results.append(rho)

    # Compute the absolute error relative to the dense-grid solution
    E_q[j] = np.linalg.norm(rho - rho_ref)

    print(
            f'N_q = {N_q}: E = {E_q[j]:.4e}',
            flush=True
    )

# Save numerical results
np.savez(
        'results/gauss_hermite_convergence.npz',
        N_q_values = N_q_values,
        E_q = E_q,
        rho = np.array(results),
        rho_ref = rho_ref,
        N_g = N_g,
        sigma = sigma,
        dt = dt,
        rtol = rtol,
        atol = atol,
        L = L,
        T = T,
        A = A,
        E_C = E_C,
        E_J = E_J,
        n_g = n_g,
        N_c = N_c
)


### Plot Gauss-Hermite convergence

plt.figure()

plt.semilogy(
        N_q_values, E_q,
        marker = 'o',
        linestyle = '-'
)

plt.xlabel(r'Quadrature order, $N_q$')
plt.ylabel(r'Absolute error, $E_q$')
plt.xticks(N_q_values)
plt.title('Gauss-Hermite quadrature convergence')
plt.grid(True, which='both')
plt.tight_layout()

#plt.savefig('results/gauss_hermite_convergence.png', dpi=300)
plt.show()


### End
