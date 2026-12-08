from src.evaluate import Evaluate
from src.baseline import baseline_heights
## This script calibrates the noise strengths D and sigma (for white and QS resepctively) to obtain fidliety 0.95 for the baseline pulse.
ev = Evaluate(45*0.386, 0.386, 0.0, 8, 0.1, 0.001, 0.1, 9, 20, 0, 40, n_levels=5)
T = 40.0
a = baseline_heights(10, T, ev)


def bisection(f, a, b):
    tol = 1e-6
    fa = f(a)
    fb = f(b)
    if fa*fb > 0:
        print("Choose a different interval. The function doesn't change sign in this one.")
        return
    while abs(b - a) > tol:
        m = (a + b)/2
        if fa*f(m) < 0:
            b = m
        else:
            a = m
    return a


def fqs(sigma):
    ev.sigma = sigma
    Fqs = ev(a, T, "QS")[0]
    if not (0 <= Fqs <= 1):
        raise ValueError("Fidelity outside [0, 1]. Exiting")
    return Fqs - 0.95


def fwhite(D):
    ev.D = D
    Fwhite = ev(a, T, "white")[0]
    if not (0 <= Fwhite <= 1):
        raise ValueError("Fidelity outside [0, 1]. Exiting")
    return Fwhite - 0.95


sigma = bisection(fqs, 0.1, 0.3)
D = bisection(fwhite, 0.001, 0.1)
print("D and sigma are:", D, sigma)