# -*- coding: utf-8 -*-
"""Generate the missing P3 figures from archived results (no re-run):
   e5_landscape.png  -- all 44 E5 configurations, cost vs accuracy
   e4_linf.png       -- E4 convergence, rms and L-infinity
   amp_theory.png    -- modal amplification factors and the sine-IC trap
"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "data_package", "results")
OUT = os.path.join(os.path.dirname(HERE), "data_package", "figures")
FN = os.path.join(os.path.dirname(HERE), "data_package", "figures")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FN, exist_ok=True)

NPG = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4",
       "#91D1C2", "#DC0000", "#7E6148"]
GREY = "#666666"
SC = {"ftcs": NPG[0], "cn": NPG[3], "be": NPG[2]}
SMK = {"ftcs": "o", "cn": "^", "be": "s"}
SLB = {"ftcs": "FTCS", "cn": "CN", "be": "BE"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelsize": 10.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 7.6, "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "figure.dpi": 150, "savefig.dpi": 300,
})

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FN, name + ".svg"), format="svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".png"))

def pair_orders(x, y):
    return [float(np.log(y[i-1] / y[i]) / np.log(x[i-1] / x[i]))
            for i in range(1, len(y))]

# ---------------------------------------------------------------- E5 landscape
rows = list(csv.DictReader(open(os.path.join(RES, "e5_cost.csv"))))
for r in rows:
    r["err"] = float(r["err"]); r["wall"] = float(r["wall_median_s"])
    r["N"] = int(r["N"]); r["target"] = float(r["target"])

fig, ax = plt.subplots(figsize=(7.4, 3.8))
for sch in ("ftcs", "cn", "be"):
    sub = [r for r in rows if r["scheme"] == sch]
    sub.sort(key=lambda r: r["wall"])
    ax.loglog([r["wall"] for r in sub], [r["err"] for r in sub],
              SMK[sch], color=SC[sch], ms=5.2, mfc="none", mew=1.2,
              ls="none", label="%s (%d configs)" % (SLB[sch], len(sub)))
    # Pareto envelope: strictly decreasing error as cost grows
    px, py = [], []
    for r in sub:
        if not py or r["err"] < py[-1]:
            px.append(r["wall"]); py.append(r["err"])
    ax.loglog(px, py, "-", color=SC[sch], lw=1.0, alpha=0.9)
    best = [r for r in sub if r["is_best"] == "1"]
    ax.loglog([r["wall"] for r in best], [r["err"] for r in best],
              "o", ms=9.5, mfc="none", mec="k", mew=1.0, ls="none")

for t in (1e-3, 1e-4, 1e-5):
    ax.axhline(t, color=GREY, ls=":", lw=0.7, zorder=0)
    ax.text(0.015, t, "target %g" % t, color=GREY, fontsize=6.8,
            transform=ax.get_yaxis_transform(), va="bottom")

ax.set_xlabel("wall-clock median (s)")
ax.set_ylabel("rms error at $T=0.1$")
ax.set_title("E5: all 44 configurations (cost vs accuracy)")
ax.set_xlim(3e-5, 1.0)
ax.set_ylim(2e-6, 2e-3)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
save(fig, "e5_landscape")

# ---------------------------------------------------------------- E4 rms vs Linf
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))
for ax, fname, title in zip(
        axes, ("e4_smooth_conv.csv", "e4_jump_conv.csv"),
        ("smooth $a=1+0.5\\cos(2\\pi x)$", "layered $a=2.0\\,|\\,0.5$ at $x=0.5$")):
    tab = list(csv.DictReader(open(os.path.join(RES, fname))))
    for face, col, mk in (("harmonic", NPG[3], "o"), ("arithmetic", NPG[0], "s")):
        sub = [r for r in tab if r["face"] == face]
        h = np.array([float(r["h"]) for r in sub])
        er = np.array([float(r["err_rms"]) for r in sub])
        el = np.array([float(r["err_max"]) for r in sub])
        ax.loglog(h, er, "-", marker=mk, color=col, ms=4.6, lw=1.1,
                  label="%s rms" % face)
        ax.loglog(h, el, "--", marker=mk, color=col, ms=4.6, lw=1.0,
                  mfc="none", label="%s $L^\\infty$" % face)
        pr = pair_orders(h, er); pl = pair_orders(h, el)
        print("%s %-10s rms pairs %s  Linf pairs %s"
              % (fname, face,
                 " ".join("%.3f" % v for v in pr),
                 " ".join("%.3f" % v for v in pl)))
    ax.set_xlabel("$h$"); ax.set_ylabel("error at $T=0.1$")
    ax.set_xticks(h)
    ax.set_xticklabels(["1/17","1/33","1/65","1/129","1/257"])
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.set_title(title)
    ax.legend(loc="lower right", ncol=2, fontsize=6.8)
save(fig, "e4_linf")

# ---------------------------------------------------------------- amp_theory
N = 64
j = np.arange(1, N + 1)
th = j * np.pi / (N + 1)
s2 = np.sin(th / 2.0) ** 2
Gf = lambda r: 1.0 - 4.0 * r * s2
Gc = lambda r: (1.0 - 2.0 * r * s2) / (1.0 + 2.0 * r * s2)
Gb = lambda r: 1.0 / (1.0 + 4.0 * r * s2)

fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9))
ax = axes[0]
for r, ls in ((0.40, "-"), (0.51, "--")):
    ax.plot(j, np.abs(Gf(r)), ls, color=NPG[0], lw=1.2,
            label="FTCS $r=%.2f$" % r)
ax.axhline(1.0, color=GREY, lw=0.8, ls=":")
ax.set_yscale("log"); ax.set_ylim(1e-3, 3)
ax.set_xlabel("mode $j$"); ax.set_ylabel("$|G_j|$")
ax.set_title("FTCS: top modes grow at $r=0.51$")
ax.legend(loc="lower left", fontsize=7)

ax = axes[1]
for r, ls in ((5.0, "-"), (50.0, "--")):
    ax.plot(j, Gc(r), ls, color=NPG[3], lw=1.2, label="CN $r=%g$" % r)
    ax.plot(j, Gb(r), ls, color=NPG[2], lw=1.2, label="BE $r=%g$" % r)
ax.axhline(0.0, color=GREY, lw=0.8, ls=":")
ax.set_xlabel("mode $j$"); ax.set_ylabel("$G_j$ (signed)")
ax.set_title("Large $r$: CN flips sign")
ax.legend(loc="lower left", fontsize=6.6, ncol=2)

ax = axes[2]
c = np.zeros(N); c[0] = 1.0
ax.bar(j, c, color=NPG[3], width=1.0)
ax.set_xlabel("mode $j$"); ax.set_ylabel("$|c_j|$ of $\\sin(\\pi x)$")
ax.set_title("Sine IC: only $j=1$")
ax.set_xlim(0.5, N + 0.5)
ax.text(0.5, 0.55, "all other $c_j=0$", transform=ax.transAxes, fontsize=8)
save(fig, "amp_theory")
