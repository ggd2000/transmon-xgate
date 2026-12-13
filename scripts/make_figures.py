# ---------------------------------------------------------------------------
# Taken from Claude: this whole file (plotting code only).
#
# Makes the results figures from the saved runs and the cross-test table:
#   fig_pulses.png          pulse shapes, GD (35 and 120 iterations) and NCG, all alpha, with the baseline
#   fig_convergence.png     J against iteration, GD vs NCG, one panel per alpha
#   fig_cross_test.png      infidelity under white and QS noise
#   fig_alpha_tradeoff.png  F_white(alpha) and F_QS(alpha)
#   fig_leakage.png         leakage with no noise, per pulse (log scale)
#
# Reads  results/pulses/*.npz  and  results/data/cross_test.csv
# Writes results/figures/  (png and pdf)
# Run from the repo root:  python -m scripts.make_figures
# ---------------------------------------------------------------------------
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

T = 40.0
L = 10
ALPHAS = ["0.0", "0.25", "0.5", "0.75", "1.0"]
PULSES = "results/pulses"
TABLE = "results/data/cross_test.csv"
OUT = "results/figures"

# Colours: one per alpha, one per method, one per noise model
ALPHA_COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
GD_COL, NCG_COL = "#f47230", "#257de0"
QS_COL, WHITE_COL = "#257de0", "#f47230"
BASE_COL = "#9c9c9c"
TEXT, MUTED, GRID, AXIS = "#000000", "#000000", "#eeeeee", "#000000"


def style(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.png", dpi=200)
    fig.savefig(f"{OUT}/{name}.pdf")
    plt.close(fig)


def load_run(method, alpha, edge=1):
    return np.load(f"{PULSES}/{method}_alpha_{alpha}_edge_{edge}.npz")


def baseline_heights():
    # The baseline heights are saved as a0 in every run file
    t = np.linspace(0, T, L)
    a0 = load_run("gd", "1.0")["a0"]
    return t, a0


def read_table():
    rows = {}
    with open(TABLE) as f:
        for r in csv.DictReader(f):
            rows[r["pulse"]] = {k: float(v) for k, v in r.items() if k != "pulse"}
    return rows


def fig_pulses():
    t, a0 = baseline_heights()
    tt = np.linspace(0, T, 400)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
    panels = [("gd", "", "Gradient descent (35 iterations)"),
              ("ncg", "", "Nonlinear conjugate gradient (35 iterations)"),
              ("gd", "_long", "Gradient descent (120 iterations)")]
    for ax, (method, suffix, title) in zip(axs, panels):
        ax.plot(tt, CubicSpline(t, a0)(tt), color=BASE_COL, lw=1.5, ls="--", label="baseline Gaussian")
        for col, alpha in zip(ALPHA_COL, ALPHAS):
            a = np.load(f"{PULSES}/{method}_alpha_{alpha}_edge_1{suffix}.npz")["a"]
            ax.plot(tt, CubicSpline(t, a)(tt), color=col, lw=2, label=f"α = {float(alpha):g}")
            ax.plot(t, a, "o", color=col, ms=4.5, mec="white", mew=1)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("time t (ns)", color=MUTED)
        ax.set_xlim(0, T)
        ax.set_ylim(0, 0.095)
        style(ax)
    axs[0].set_ylabel("envelope A(t)", color=MUTED)
    axs[0].legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_pulses")


def fig_convergence():
    fig, axs = plt.subplots(1, 5, figsize=(13, 3.4), sharey=True)
    for ax, alpha in zip(axs, ALPHAS):
        for method, col, ls, lab in [("gd", GD_COL, "--", "GD"), ("ncg", NCG_COL, "-", "NCG")]:
            Jh = load_run(method, alpha)["Jhistory"]
            ax.plot(np.arange(len(Jh)), Jh, color=col, ls=ls, lw=2, label=lab)
        ax.set_title(f"α = {float(alpha):g}", color=TEXT, fontsize=10.5, loc="left")
        ax.set_xlabel("iteration", color=MUTED)
        ax.set_xlim(0, 35)
        style(ax)
    axs[0].set_ylabel("objective J", color=MUTED)
    axs[0].legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper right")
    fig.tight_layout()
    save(fig, "fig_convergence")


def fig_cross_test(rows):
    names = ["baseline"] + [f"ncg_alpha_{a}_edge_1" for a in ["0.0", "0.5", "1.0"]]
    labels = ["baseline", "white-optimised\n(α = 0)", "joint\n(α = 0.5)", "QS-optimised\n(α = 1)"]
    x = np.arange(len(names))
    w = 0.36
    inf_white = [1 - rows[n]["F_white_seed0"] for n in names]
    inf_qs = [1 - rows[n]["F_QS"] for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    b1 = ax.bar(x - w / 2 - 0.01, inf_white, w, color=WHITE_COL, label="tested under white noise")
    b2 = ax.bar(x + w / 2 + 0.01, inf_qs, w, color=QS_COL, label="tested under quasistatic noise")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.0008, f"{b.get_height():.4f}",
                    ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.set_xticks(x, labels, color=TEXT, fontsize=9)
    ax.set_ylabel("infidelity 1 − F", color=MUTED)
    ax.set_ylim(0, 0.068)
    ax.set_title("Cross-test: every pulse under both noise models (NCG pulses)", color=TEXT,
                 fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper right")
    style(ax)
    fig.tight_layout()
    save(fig, "fig_cross_test")


def fig_alpha_tradeoff(rows):
    al = [float(a) for a in ALPHAS]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for key, col, lab in [("F_QS", QS_COL, "F under quasistatic noise"),
                          ("F_white_seed0", WHITE_COL, "F under white noise")]:
        ncg = [rows[f"ncg_alpha_{a}_edge_1"][key] for a in ALPHAS]
        gd = [rows[f"gd_alpha_{a}_edge_1"][key] for a in ALPHAS]
        ax.plot(al, ncg, color=col, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=f"{lab}, NCG")
        ax.plot(al, gd, color=col, lw=1.5, ls="--", marker="o", ms=5, mfc="white", label=f"{lab}, GD")
    # Both noise strengths were calibrated so the baseline gives F = 0.95, so one line serves both
    ax.axhline(rows["baseline"]["F_QS"], color=MUTED, lw=1, ls=":")
    ax.text(1.0, rows["baseline"]["F_QS"] + 0.0005, "baseline (both noise models)", ha="right",
            fontsize=7.5, color=MUTED)
    ax.set_xticks(al)
    ax.set_xlabel("α  (0 = optimise for white noise only, 1 = quasistatic only)", color=MUTED)
    ax.set_ylabel("gate fidelity F", color=MUTED)
    ax.set_ylim(0.945, 0.972)
    ax.set_title("α-tradeoff", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower left", bbox_to_anchor=(0.02, 0.28),
              handlelength=4)
    style(ax)
    fig.tight_layout()
    save(fig, "fig_alpha_tradeoff")


def fig_leakage(rows):
    names = ["baseline"] + [f"ncg_alpha_{a}_edge_1" for a in ["0.0", "0.5", "1.0"]]
    labels = ["baseline", "white-optimised\n(α = 0)", "joint\n(α = 0.5)", "QS-optimised\n(α = 1)"]
    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, (key, col, lab) in enumerate([("P_none", "#000000", "no noise"),
                                         ("P_white_seed0", WHITE_COL, "under white noise"),
                                         ("P_QS", QS_COL, "under quasistatic noise")]):
        ax.bar(x + (i - 1) * (w + 0.02), [rows[n][key] for n in names], w, color=col, label=lab)
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1e-1)
    ax.set_xticks(x, labels, color=TEXT, fontsize=9)
    ax.set_ylabel("leakage (log scale)", color=MUTED)
    ax.set_title("Leakage, without and with noise (NCG pulses)", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper right", ncol=3)
    style(ax)
    fig.tight_layout()
    save(fig, "fig_leakage")


if __name__ == "__main__":
    rows = read_table()
    fig_pulses()
    fig_convergence()
    fig_cross_test(rows)
    fig_alpha_tradeoff(rows)
    fig_leakage(rows)
    print("saved to", OUT)
