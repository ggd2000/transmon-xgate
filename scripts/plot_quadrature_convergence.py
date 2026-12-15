"""
Plot Gauss-Hermite quadrature convergence results (without re-computing
anything).
"""

import numpy as np
import matplotlib.pyplot as plt

### Global constants
pulse_names = ['baseline', 'white', 'QS']
pulse_labels = [
        'Baseline',
        'White-noise optimised',
        'Quasistatic-noise optimised'
]
colors = ['tab:blue', 'tab:orange', 'tab:green']
markers = ['o', 's', '^']
N_q_prod = 9

### Routine
fig, ax = plt.subplots(1, 2, figsize = (10, 4))

for i, name in enumerate(pulse_names):
    # Load numerical convergence results
    with np.load(
            f'results/data/gauss_hermite_convergence_{name}.npz'
    ) as data:
        N_q_values = data['N_q_values']
        E_F_q = data['E_F_q']
        E_P_q = data['E_P_q']

    # Plot fidelity and leakage errors
    ax[0].semilogy(
            N_q_values, E_F_q,
            color = colors[i],
            marker = markers[i],
            label = pulse_labels[i]
    )
    ax[1].semilogy(
            N_q_values, E_P_q,
            color = colors[i],
            marker = markers[i],
            label = pulse_labels[i]
    )

### Figure formatting
ax[0].set_ylabel(r'$E_F$')
ax[1].set_ylabel(r'$E_P$')

for axis in ax:
    axis.axvline(
            N_q_prod,
            color = 'gray',
            linestyle = '--',
            linewidth = 1.
    )
    axis.set_xlabel(r'$N_q$')
    axis.set_xticks(N_q_values)
    axis.set_ylim(1e-8, 1e-4)
    axis.grid(True, which = 'major', alpha = 0.3)

# Construct a shared legend above both panels
handles, labels = ax[0].get_legend_handles_labels()
fig.legend(
        handles, labels,
        loc = 'upper center',
        ncol = 3,
        frameon = False
)

plt.tight_layout(rect = [0., 0., 1., 0.90])

### Save figure
#plt.savefig(
#        'results/figures/fig_quadrature_convergence.pdf',
#        bbox_inches = 'tight'
#)
#plt.savefig(
#        'results/figures/fig_quadrature_convergence.png',
#        dpi = 300,
#        bbox_inches = 'tight'
#)
plt.show()
