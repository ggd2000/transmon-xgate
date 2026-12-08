import os
import sys
import numpy as np
from src.evaluate import Evaluate
from src.baseline import baseline_heights
from src.objectives import J
from src.optimizer import optimize, optimize_ncg
# Taking input from the terminal
alpha = float(sys.argv[1])
edgeswitch = int(sys.argv[2])
method = sys.argv[3]

ev = Evaluate(45*0.386, 0.386, 0.0, 8, 0.1, 0.01992, 0.2615, 9, 20, 0, 40, n_levels=5)
T = 40.0
a0 = baseline_heights(10, T, ev)

obj = J(alpha, 0.5, 0.5, edgeswitch, T, ev)

if method == "gd":
    a, Jhistory = optimize(a0, 1e-4, 0.05, 1e-4, 0.5, obj, 35, Amax=0.27)
elif method == "ncg":
    a, Jhistory = optimize_ncg(a0, 1e-4, 0.05, 1e-4, 0.5, obj, 35, Amax=0.27)
else:
    raise ValueError('method must be "gd" or "ncg"')


# Saving the reuslts as npz files. 
os.makedirs("results/pulses", exist_ok=True)
name = f"results/pulses/{method}_alpha_{alpha}_edge_{edgeswitch}.npz"
np.savez(name, a=a, Jhistory=Jhistory, counter=obj.counter, a0=a0)
print("final J:", Jhistory[-1], "number of function calls:", obj.counter, "save location", name)