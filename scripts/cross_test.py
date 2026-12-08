import csv
import glob
import os
import numpy as np
from src.evaluate import Evaluate
from src.baseline import baseline_heights

ev = Evaluate(45*0.386, 0.386, 0.0, 8, 0.1, 0.01992, 0.2615, 9, 20, 0, 40, n_levels=5)
T = 40.0

pulses = {"baseline": baseline_heights(10, T, ev)}
for f in sorted(glob.glob("results/pulses/*.npz")):
    name = os.path.basename(f)[:-4]
    pulses[name] = np.load(f)["a"]

os.makedirs("results/data", exist_ok=True)
with open("results/data/cross_test.csv", "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(["pulse", "F_none", "P_none", "F_QS", "P_QS",
                "F_white_seed0", "P_white_seed0"])
    for name, a in pulses.items():
        F_none, P_none = ev(a, T, "none")
        F_QS, P_QS = ev(a, T, "QS")
        F_w0, P_w0 = ev(a, T, "white")
        row = [name, F_none, P_none, F_QS, P_QS, F_w0, P_w0]
        w.writerow(row)
        out.flush()
        print(name, "none %.4f  QS %.4f  white %.4f" % (F_none, F_QS, F_w0), flush=True)