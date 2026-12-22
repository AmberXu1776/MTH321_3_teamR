# -*- coding: utf-8 -*-
"""Redraw e0_linf.png and e1_linf.png from the saved L-infinity CSVs."""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "data_package", "results")
OUT = os.path.join(os.path.dirname(HERE), "data_package", "figures")
FN = os.path.join(os.path.dirname(HERE), "data_package", "figures")

NPG = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4"]
SC = {"ftcs": NPG[0], "cn": NPG[3], "be": NPG[2]}
SMK = {"ftcs": "o", "cn": "^", "be": "s"}
SLB = {"ftcs": "FTCS", "cn": "CN", "be": "BE"}
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelsize": 10.5, "xtick.labelsize": 8.6, "ytick.labelsize": 9,
    "legend.fontsize": 7.2, "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "figure.dpi": 150, "savefig.dpi": 300,
})

def read(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FN, name + ".svg"), format="svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)

def hticks(ax, h):
    ax.set_xticks(h)
    ax.set_xticklabels(["1/%d" % round(1.0 / v) for v in h])
    ax.tick_params(axis="x", which="minor", labelbottom=False)

# ---------------------------------------------------------------- E0
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
for ax, fname, xcol, title in [
        (axes[0], "e0_linf_space.csv", "h", "E0: combined refinement"),
        (axes[1], "e0_linf_time.csv", "dt", "E0: temporal refinement")]:
    tab = read(fname)
    for sch in ("ftcs", "cn", "be"):
        sub = [r for r in tab if r["scheme"] == sch and r["face"] == "harmonic"]
        x = np.array([float(r[xcol]) for r in sub])
        ax.loglog(x, [float(r["rms"]) for r in sub], "-", marker=SMK[sch],
                  color=SC[sch], ms=4, lw=1.1, label="%s rms" % SLB[sch])
        ax.loglog(x, [float(r["linf"]) for r in sub], "--", marker=SMK[sch],
                  color=SC[sch], ms=4, lw=1.0, mfc="none",
                  label="%s $L^\\infty$" % SLB[sch])
    if xcol == "h":
        hticks(ax, x)
        ax.text(0.03, 0.93, "FTCS/CN/BE coincide (same stencil)",
                transform=ax.transAxes, fontsize=6.8, color="#444444")
    ax.set_xlabel("$h$" if xcol == "h" else "$\\Delta t$")
    ax.set_ylabel("error at $T=0.5$")
    ax.set_title(title)
    ax.legend(loc="lower right", ncol=2, fontsize=6.3)
save(fig, "e0_linf")

# ---------------------------------------------------------------- E1
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
for ax, fname, xcol, title in [
        (axes[0], "e1_linf_time.csv", "dt", "E1: temporal refinement"),
        (axes[1], "e1_linf_space.csv", "h", "E1: spatial refinement")]:
    tab = read(fname)
    for sch in ("ftcs", "cn", "be"):
        sub = [r for r in tab if r["scheme"] == sch]
        x = np.array([float(r[xcol]) for r in sub])
        ax.loglog(x, [float(r["rms"]) for r in sub], "-", marker=SMK[sch],
                  color=SC[sch], ms=4, lw=1.1, label="%s rms" % SLB[sch])
        ax.loglog(x, [float(r["linf"]) for r in sub], "--", marker=SMK[sch],
                  color=SC[sch], ms=4, lw=1.0, mfc="none",
                  label="%s $L^\\infty$" % SLB[sch])
    if xcol == "h":
        hticks(ax, x)
    ax.set_xlabel("$\\Delta t$" if xcol == "dt" else "$h$")
    ax.set_ylabel("error at $T=0.1$")
    ax.set_title(title)
    ax.legend(loc="lower right", ncol=2, fontsize=6.3)
save(fig, "e1_linf")
