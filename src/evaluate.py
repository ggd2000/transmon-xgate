import numpy as np
from src.transmon import hamiltonian
from src.propagation import solve_ivp, white_noise, quasistatic_noise, no_noise
from src.fidelity import fidelity, leakage
from src.pulse import pulse

# This class was adapted from the cells 8 and 23 of the tests/test_propagation.ipynb notebook for the most part.
# The following additions were made:
# Added the option to do level truncation to use only the M lowest levels
# Used the Kranz 2019 paper to correctly find the Fidelity in the rotating frame 
# Added the 6 input states that are used to compute the fidiliety
# Made the drive curve from the envelope cos(w01t)

class Evaluate:
    def __init__(self, E_J, E_C, n_g, N_c, dt, D, sigma, N_q, n_traj, seed, n_seg, n_levels=None):
        self.E_J = E_J
        self.E_C = E_C
        self.n_g = n_g
        self.N_c = N_c
        self.dt = dt
        self.D = D
        self.sigma = sigma
        self.N_q = N_q
        self.n_traj = n_traj
        self.seed = seed
        self.n_seg = n_seg
        self.n_levels = n_levels

        self.H0 = hamiltonian(self.E_J, self.E_C, self.n_g, self.N_c)
        self.n = np.arange(-self.N_c, self.N_c + 1)
        self.H1 = -2 * np.diag(self.n).astype(float)
        self.E, self.V = np.linalg.eigh(self.H0)
        self.w01 = self.E[1] - self.E[0]
        self.Vq = self.V[:, :2]

        if self.n_levels is not None:
            Vm = self.V[:, :n_levels]
            self.H0 = np.diag(self.E[:n_levels]).astype(complex)
            self.H1 = Vm.conj().T @ self.H1 @ Vm
            self.Vq = np.eye(n_levels, dtype=complex)[:, :2]

        # Six input states
        s = 1 / np.sqrt(2)
        self.inputs = [
            np.array([1, 0], dtype=complex),
            np.array([0, 1], dtype=complex),
            np.array([s, s], dtype=complex),
            np.array([s, -s], dtype=complex),
            np.array([s, 1j * s], dtype=complex),
            np.array([s, -1j * s], dtype=complex),
        ]
        self.X = np.array([[0, 1], [1, 0]], dtype=complex)

    def __call__(self, a, T, noise):
        """Returns (F, P_leak) for heights a, gate time T and noise "white" or "QS" or "none"."""
        if noise == "white":
            edges = np.linspace(0, T, self.n_seg + 1)
            noise_model = white_noise(self.D, edges, self.n_traj, self.seed)
        elif noise == "QS":
            noise_model = quasistatic_noise(self.sigma, self.N_q, [0, T])
        elif noise == "none":
            noise_model = no_noise([0, T])
        else:
            raise ValueError('noise must be "white" or "QS" or "none"')

        curve = pulse(a, T)
        drive = lambda t: curve(t) * np.cos(self.w01 * t)

        # measuring with respect to the rotating frame
        U0 = np.diag(np.exp(-1j * self.E[:2] * T))

        F = 0
        P_leak = 0
        for c in self.inputs:
            psi = self.Vq @ c
            rho = solve_ivp(self.H0, self.H1, drive, psi, noise_model, self.dt)
            block = self.Vq.conj().T @ rho @ self.Vq
            rho_in = np.outer(c, c.conj())
            target = U0 @ self.X @ rho_in @ self.X.conj().T @ U0.conj().T
            F = F + fidelity(block, target)
            P_leak = P_leak + leakage(block).real
        return F / 6, P_leak / 6