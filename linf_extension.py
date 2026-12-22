# -*- coding: utf-8 -*-
"""Add L-infinity error to the E0 and E1 scans (re-run of the same setups).

Outputs:
  results/e0_linf_space.csv, e0_linf_time.csv
  results/e1_linf_time.csv,  e1_linf_space.csv
  report/figures/e0_linf.png, e1_linf.png
No existing result file is modified.
"""
import os, sys, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e0_validation as e0
import e1_convergence as e1

RES = os.path.join(os.path.dirname(HERE), "data_package", "results")
OUT = os.path.join(os.path.dirname(HERE), "data_package", "figures")
FN = os.path.join(os.path.dirname(HERE), "data_package", "figures")
os.makedirs(OUT, exist_ok=True); os.makedirs(FN, exist_ok=True)

NPG = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4"]
GREY = "#666666"
SC = {"ftcs": NPG[0], "cn": NPG[3], "be": NPG[2]}
SMK = {"ftcs": "o", "cn": "^", "be": "s"}
SLB = {"ftcs": "FTCS", "cn": "CN", "be": "BE"}
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelsize": 10.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 7.4, "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 3.2, "ytick.major.size": 3.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "figure.dpi": 150, "savefig.dpi": 300,
})

def rms(e):  return float(np.sqrt(np.mean(e ** 2)))
def linf(e): return float(np.max(np.abs(e)))
def pair(x, y):
    return [float(np.log(y[i-1] / y[i]) / np.log(x[i-1] / x[i]))
            for i in range(1, len(y))]
def lsq(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])

def write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print("wrote", path)

# =====================================================================
# E0 — space scan (T=0.5, dt = 0.3 h^2)
# =====================================================================
Ns = [16, 32, 64, 128, 256]
rows = []
for name, theta in e0.SCHEMES:
    for face in e0.FACES:
        hs, er, el = [], [], []
        for N in Ns:
            h = 1.0 / (N + 1)
            res = e0.run_case(N, 0.3 * h * h, theta, face)
            d = res["u"] - e0.u_man(res["x"], e0.T_END)
            hs.append(h); er.append(rms(d)); el.append(linf(d))
        pr, pl = pair(hs, er), pair(hs, el)
        print("E0 space %-4s %-10s rms lsq=%.4f  Linf lsq=%.4f  L∞ pairs %s"
              % (name, face, lsq(hs, er), lsq(hs, el),
                 " ".join("%.3f" % v for v in pl)))
        for i, N in enumerate(Ns):
            rows.append((name, face, N, hs[i], 0.3 * hs[i] ** 2,
                         er[i], el[i], "-" if i == 0 else "%.4f" % pr[i-1],
                         "-" if i == 0 else "%.4f" % pl[i-1]))
write(os.path.join(RES, "e0_linf_space.csv"),
      ["scheme", "face", "N", "h", "dt", "rms", "linf", "order_rms", "order_linf"], rows)

# =====================================================================
# E0 — time scan (N=40, same-grid reference)
# =====================================================================
configs = [("ftcs", 0.0, [4096, 8192, 16384, 32768, 65536], 4194304),
           ("be", 1.0, [128, 256, 512, 1024, 2048], 131072),
           ("cn", 0.5, [128, 256, 512, 1024, 2048], 32768)]
rows = []
for name, theta, ladder, m_ref in configs:
    for face in e0.FACES:
        ref = e0.run_case(40, e0.T_END / m_ref, theta, face)
        dts, er, el = [], [], []
        for m in ladder:
            res = e0.run_case(40, e0.T_END / m, theta, face)
            d = res["u"] - ref["u"]
            dts.append(res["dt"]); er.append(rms(d)); el.append(linf(d))
        pr, pl = pair(dts, er), pair(dts, el)
        print("E0 time  %-4s %-10s rms lsq=%.4f  L∞ lsq=%.4f  L∞ pairs %s"
              % (name, face, lsq(dts, er), lsq(dts, el),
                 " ".join("%.3f" % v for v in pl)))
        for i, m in enumerate(ladder):
            rows.append((name, face, 40, m, dts[i], er[i], el[i],
                         "-" if i == 0 else "%.4f" % pr[i-1],
                         "-" if i == 0 else "%.4f" % pl[i-1]))
write(os.path.join(RES, "e0_linf_time.csv"),
      ["scheme", "face", "N", "m", "dt", "rms", "linf", "order_rms", "order_linf"], rows)

# =====================================================================
# E1 — time scan (N=64, same-grid reference)
# =====================================================================
h = e1.h_of(e1.N_T)
rows = []
# FTCS: r ladder, reference r/256
r_lad = [0.4, 0.2, 0.1, 0.05, 0.025]
ref = e1.solve_ibvp(e1.N_T, (0.025 / 256.0) * h * h, e1.U0, t_final=e1.T_END, theta=0.0)
dts, er, el = [], [], []
for r in r_lad:
    res = e1.solve_ibvp(e1.N_T, r * h * h, e1.U0, t_final=e1.T_END, theta=0.0)
    d = res["u"] - ref["u"]
    dts.append(res["dt"]); er.append(rms(d)); el.append(linf(d))
pr, pl = pair(dts, er), pair(dts, el)
print("E1 time  ftcs        rms lsq=%.4f  L∞ lsq=%.4f  L∞ pairs %s"
      % (lsq(dts, er), lsq(dts, el), " ".join("%.3f" % v for v in pl)))
for i in range(len(r_lad)):
    rows.append(("ftcs", "constant", e1.N_T, "-", dts[i], er[i], el[i],
                 "-" if i == 0 else "%.4f" % pr[i-1],
                 "-" if i == 0 else "%.4f" % pl[i-1]))
for name, theta, ladder, m_ref in [("be", 1.0, [16, 32, 64, 128, 256], 32768),
                                   ("cn", 0.5, [4, 8, 16, 32, 64, 128], 4096)]:
    ref = e1.solve_ibvp(e1.N_T, e1.T_END / m_ref, e1.U0, t_final=e1.T_END, theta=theta)
    dts, er, el = [], [], []
    for m in ladder:
        res = e1.solve_ibvp(e1.N_T, e1.T_END / m, e1.U0, t_final=e1.T_END, theta=theta)
        d = res["u"] - ref["u"]
        dts.append(res["dt"]); er.append(rms(d)); el.append(linf(d))
    pr, pl = pair(dts, er), pair(dts, el)
    print("E1 time  %-4s        rms lsq=%.4f  L∞ lsq=%.4f  L∞ pairs %s"
          % (name, lsq(dts, er), lsq(dts, el), " ".join("%.3f" % v for v in pl)))
    for i, m in enumerate(ladder):
        rows.append((name, "constant", e1.N_T, m, dts[i], er[i], el[i],
                     "-" if i == 0 else "%.4f" % pr[i-1],
                     "-" if i == 0 else "%.4f" % pl[i-1]))
write(os.path.join(RES, "e1_linf_time.csv"),
      ["scheme", "face", "N", "m", "dt", "rms", "linf", "order_rms", "order_linf"], rows)

# =====================================================================
# E1 — space scan
# =====================================================================
rows = []
for name, theta, Ns, dt in [("ftcs", 0.0, [8, 16, 32, 64, 128], 2e-7),
                            ("be", 1.0, [8, 16, 32, 64, 128], 2e-7),
                            ("cn", 0.5, [8, 16, 32, 64, 128, 256, 512], 1e-5)]:
    hs, er, el = [], [], []
    for N in Ns:
        res = e1.solve_ibvp(N, dt, e1.U0, t_final=e1.T_END, theta=theta)
        d = res["u"] - e1.exact(res["x"], e1.T_END)
        hs.append(res["h"]); er.append(rms(d)); el.append(linf(d))
    pr, pl = pair(hs, er), pair(hs, el)
    print("E1 space %-4s        rms lsq=%.4f  L∞ lsq=%.4f  L∞ pairs %s"
          % (name, lsq(hs, er), lsq(hs, el), " ".join("%.3f" % v for v in pl)))
    for i, N in enumerate(Ns):
        rows.append((name, "constant", N, hs[i], dt, er[i], el[i],
                     "-" if i == 0 else "%.4f" % pr[i-1],
                     "-" if i == 0 else "%.4f" % pl[i-1]))
write(os.path.join(RES, "e1_linf_space.csv"),
      ["scheme", "face", "N", "h", "dt", "rms", "linf", "order_rms", "order_linf"], rows)

# =====================================================================
# Figures
# =====================================================================
def read(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FN, name + ".svg"), format="svg", bbox_inches="tight")
    plt.close(fig); print("wrote", os.path.join(OUT, name + ".png"))

fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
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
                  color=SC[sch], ms=4, lw=1.0, mfc="none", label="%s $L^\\infty$" % SLB[sch])
    ax.set_xlabel("$h$" if xcol == "h" else "$\\Delta t$")
    ax.set_ylabel("error at $T=0.5$")
    ax.set_title(title); ax.legend(loc="lower right", ncol=2, fontsize=6.4)
save(fig, "e0_linf")

fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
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
                  color=SC[sch], ms=4, lw=1.0, mfc="none", label="%s $L^\\infty$" % SLB[sch])
    ax.set_xlabel("$\\Delta t$" if xcol == "dt" else "$h$")
    ax.set_ylabel("error at $T=0.1$")
    ax.set_title(title); ax.legend(loc="lower right", ncol=2, fontsize=6.4)
save(fig, "e1_linf")
