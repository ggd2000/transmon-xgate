import numpy as np
from scipy.interpolate import CubicSpline

def pulse(a, T):
    """Pulse curve obtained using a Cubic spline interpolation. 
       a is the vector of discrete node heights and T is the duration of the pulse.
       Nodes are evenly spaced from 0 to T both ends included.
       Returns the curve itself which can be called using curve(t) to give the height at any time "t" """
    times = np.linspace(0, T, len(a))
    curve = CubicSpline(times, a)
    return curve