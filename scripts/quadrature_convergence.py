"""
Validate Gauss-Hermite quadrature for quasistatic ensemble averaging against
dense, uniform-grid reference solutions for representative charge-drive pulses.
"""

import numpy as np
import matplotlib.pyplot as plt

from src.evaluate import Evaluate


### Global constants

N_q_values = [5, 9, 15, 25]

pulse_names = ['baseline', 'white', 'QS']

pulse_labels = [
        'Baseline',
        'White-noise optimised',
        'Quasistatic-noise optimised'
]

markers = ['o', 's', '^']


### Routine

# Initialise arrays for the fidelity and leakage errors
E_F_q = np.zeros((len(pulse_names), len(N_q_values)))
E_P_q = np.zeros((len(pulse_names), len(N_q_values)))


### Gauss-Hermite convergence study

for i, name in enumerate(pulse_names):
    print(f'\nPulse: {name}', flush = True)

    # Load the dense-grid reference solution and simulation parameters
    with np.load(f'results/data/dense_grid_convergence_{name}.npz') as data:
        F_ref = float(data['F_ref'])
        P_ref = float(data['P_ref'])

        N_g = int(data['N_g'])
        L = float(data['L'])

        a = data['a']
        T = float(data['T'])
        dt = float(data['dt'])

        E_C = float(data['E_C'])
        E_J = float(data['E_J'])
        n_g = float(data['n_g'])
        N_c = int(data['N_c'])
        n_levels = int(data['n_levels'])

        D = float(data['D'])
        sigma = float(data['sigma'])
        n_traj = int(data['n_traj'])
        seed = int(data['seed'])
        n_seg = int(data['n_seg'])

    # Initialise the evaluator using the reference simulation parameters
    ev = Evaluate(
            E_J, E_C, n_g, N_c, dt, D, sigma,
            9, n_traj, seed, n_seg,
            n_levels = n_levels
    )

    F_q = np.zeros(len(N_q_values))
    P_q = np.zeros(len(N_q_values))

    for j, N_q in enumerate(N_q_values):
        ev.N_q = N_q

        F_q[j], P_q[j] = ev(a, T, 'QS')

        print(
                f'N_q = {N_q}: '
                f'F = {F_q[j]:.12f}, '
                f'P_leak = {P_q[j]:.12f}',
                flush = True
        )

    # Compute absolute errors relative to the dense-grid solution
    E_F_q[i, :] = np.abs(F_q - F_ref)
    E_P_q[i, :] = np.abs(P_q - P_ref)

    for j, N_q in enumerate(N_q_values):
        print(
                f'N_q = {N_q}: '
                f'E_F = {E_F_q[i, j]:.4e}, '
                f'E_P = {E_P_q[i, j]:.4e}'
        )

    # Save numerical results
    np.savez(
            f'results/data/gauss_hermite_convergence_{name}.npz',
            N_q_values = N_q_values,
            F_q = F_q,
            P_q = P_q,
            E_F_q = E_F_q[i, :],
            E_P_q = E_P_q[i, :],
            F_ref = F_ref,
            P_ref = P_ref,
            N_g = N_g,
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


### Plot Gauss-Hermite convergence

fig, ax = plt.subplots(1, 2, figsize = (10, 4))

for i in range(len(pulse_names)):
    ax[0].semilogy(
            N_q_values,
            E_F_q[i, :],
            marker = markers[i],
            linestyle = '-',
            label = pulse_labels[i]
    )

    ax[1].semilogy(
            N_q_values,
            E_P_q[i, :],
            marker = markers[i],
            linestyle = '-',
            label = pulse_labels[i]
    )

ax[0].set_ylabel(r'$E_F$')
ax[1].set_ylabel(r'$E_P$')

for axis in ax:
    axis.set_xlabel(r'$N_q$')
    axis.set_xticks(N_q_values)
    axis.legend()
    axis.grid(True, which = 'both')

plt.tight_layout()
#plt.savefig('results/figures/fig_quadrature_convergence.png', dpi = 300)
#plt.savefig('results/figures/fig_quadrature_convergence.pdf')
plt.show()
