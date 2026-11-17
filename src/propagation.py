import numpy as np

'''This file contains the an explicit RK method.'''
#TODO: implement solve_ivp
#TODO: make it take output the average of the final state over the noise distribution, after quadrature is implemented.
def solve_ivp(H0, N, pulse, psi0, noise,dt):
    '''Solve IVP from a intial state and a time dependent piece with 
    time steps given, also given noise model.
    H0,N : (M,M) matrices for the initial hamiltonian and the charge noise offset.
    pulse(t) is the full scalar function for the time dependent pulse.
    psi0 : initial state vector / density matrix
    noise : (xi, weights, edges) for noise model, where xi(s,t) is the noise function weights that multiply N from t to t+dt,
    and weights are weights for the gaussian quadrature for sample s, and edges are the t to t+dt. This can also be used for more coarse noise distributions.
    dt : time step for the integration

    return psi of shape (M,M): the final state after propagation.
    
    '''
    return None

def no_noise(times):
    return np.zeros((1,1),np.ones(1), np.array([times[0],times[-1]]))

def white_noise(D, times, n_traj,seed):
    """ <xi(t) xi(t')> = 2 D delta(t-t'): vairance on each segment is 2 D/dt.
    Also the seed is for reproducibility of the random numbers."""
    times = np.asarray(times,float)
    z = np.random.default_rng(seed).standard_normal((n_traj, len(times)-1))
    return z * 2 * D / np.diff(times), np.full(n_traj, 1/n_traj), times

#TODO: this may have to wait until after quadrature is implemented.
def quasistatic_noise():
    """
    
    """