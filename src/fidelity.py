import numpy as np

'''This files contains the functions for the fidelity calculation and leakage calculation.
The fidelity is defined as the overlap between the target state and the final state after propagation.
The leakage is defined as the probability of being in the computational subspace after propagation (1-tr(p_final))'''

def fidelity(p_final, p_target):
    """Calculates the fidelity between the final state and the target state"""
    return np.abs(np.trace(np.dot(p_final, p_target)))**2

def leakage(p_final):
    """Calculates the leakage of the final state"""
    return 1 - np.trace(p_final)