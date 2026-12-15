"""
Establish dense, uniform-grid reference solutions for quasistatic ensemble
averaging of representative charge-drive pulses.
"""

import numpy as np

from src.baseline import baseline_heights
from src.evaluate import Evaluate
from src.fidelity import fidelity, leakage
from src.propagation import solve_ivp
from src.pulse import pulse


### Global constants

E_C = 0.386
E_J = 45.*E_C
n_g = 0.
N_c = 8
n_levels = 5

T = 40.
dt = 0.1
D = 0.01992
sigma = 0.2615
n_traj = 20
seed = 0
n_seg = 40

N_g_values = [50, 100, 200, 400]
L = 8.

pulse_names = ['baseline', 'white', 'QS']

N_g_ref = 200


### Functions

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


def evaluate_dense_grid(ev, a, T, N_g, L=8.):
    """
    Compute the ensemble-averaged fidelity and leakage using dense,
    uniform-grid integration.

    Adapted from src.evaluate.Evaluate.__call__.
    """
    noise = dense_grid_noise(ev.sigma, N_g, [0., T], L)

    # Construct the charge-drive pulse
    curve = pulse(a, T)
    drive = lambda t: curve(t)*np.cos(ev.w01*t)

    # Construct the rotating-frame transformation
    U0 = np.diag(np.exp(-1j*ev.E[:2]*T))

    F = 0.
    P_leak = 0.

    # Average over the six Pauli eigenstates
    for c in ev.inputs:
        psi = ev.Vq @ c

        rho = solve_ivp(
                ev.H0, ev.H1, drive, psi, noise, ev.dt
        )

        block = ev.Vq.conj().T @ rho @ ev.Vq
        rho_in = np.outer(c, c.conj())

        target = U0 @ ev.X @ rho_in @ ev.X.conj().T @ U0.conj().T

        F += fidelity(block, target)
        P_leak += leakage(block).real

    return F / 6., P_leak / 6.


### Routine

# Initialise the evaluator using the standardised simulation parameters
ev = Evaluate(
        E_J, E_C, n_g, N_c, dt, D, sigma,
        9, n_traj, seed, n_seg,
        n_levels = n_levels
)

# Construct the baseline Gaussian pulse
a_baseline = baseline_heights(10, T, ev)

# Load the optimised pulses
with np.load('results/pulses/ncg_alpha_0.0_edge_1.npz') as data:
    a_white = data['a']

with np.load('results/pulses/ncg_alpha_1.0_edge_1.npz') as data:
    a_QS = data['a']

pulses = [a_baseline, a_white, a_QS]


### Dense-grid convergence study

for i, a in enumerate(pulses):
    name = pulse_names[i]

    print(f'\nPulse: {name}', flush = True)

    F_g = np.zeros(len(N_g_values))
    P_g = np.zeros(len(N_g_values))

    for j, N_g in enumerate(N_g_values):
        F_g[j], P_g[j] = evaluate_dense_grid(ev, a, T, N_g, L)

        print(
                f'N_g = {N_g}: '
                f'F = {F_g[j]:.12f}, '
                f'P_leak = {P_g[j]:.12f}',
                flush = True
        )

    # Compare successive dense-grid solutions
    E_F_g = np.abs(np.diff(F_g))
    E_P_g = np.abs(np.diff(P_g))

    for j in range(len(N_g_values) - 1):
        print(
                f'N_g = {N_g_values[j]} -> {N_g_values[j + 1]}: '
                f'E_F = {E_F_g[j]:.4e}, '
                f'E_P = {E_P_g[j]:.4e}'
        )

    # Adopt the 200-pt dense-grid soltuion as the reference 
    j_ref = N_g_values.index(N_g_ref)
    F_ref = F_g[j_ref]
    P_ref = P_g[j_ref]

    # Save numerical results
    np.savez(
            f'results/data/dense_grid_convergence_{name}.npz',
            N_g_values = N_g_values,
            F_g = F_g,
            P_g = P_g,
            E_F_g = E_F_g,
            E_P_g = E_P_g,
            F_ref = F_ref,
            P_ref = P_ref,
            N_g = N_g_ref,
            L = L,
            a = a,
            T = T,
            dt = dt,
            D = D,
            sigma = sigma,
            E_C = E_C,
            E_J = E_J,
            n_g = n_g,
            N_c = N_c,
            n_levels = n_levels,
            n_traj = n_traj,
            seed = seed,
            n_seg = n_seg
    )
