import numpy as np


def baseline_heights(L, T, ev):
    t = np.linspace(0, T, L)
    s = T/6
    n01 = abs(ev.Vq[:, 0] @ ev.H1 @ ev.Vq[:, 1])
    A0 = np.pi/(n01*np.sqrt(2*np.pi)*s)
    a = A0*np.exp(-(t - T/2)**2/(2*s**2))
    return a
