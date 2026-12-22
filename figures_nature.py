# -*- coding: utf-8 -*-
"""
figures_nature.py -- Nature-style (NPG palette) report figure suite for
MTH321 P3 (heat equation IBVP: FTCS vs Crank-Nicolson), mirroring the
P1/P2 templates (hh_figures_nature.py / figures_nature.py): Arial,
0.8 pt axes, ticks out, no top/right spines, no chart junk, frameless
legends, 300 dpi PNG + lossless SVG.

Data policy (honesty first, P2 tradition):
  - Every curve is read VERBATIM from the full-precision archives in
    results/*.csv and results/*.json (the e0--e5 runs of 2026-12-05).
    Nothing is re-measured; the E5 wall-clock timings are never re-run.
  - The ONLY recomputation: the E3 discrete max/min trajectories used by
    the extremum-principle figure (not archived per step). They are
    recomputed with the SAME kernels imported from src/e3_stress.py
    (run_track; deterministic, identical to the archived run).
  - The original figs/ (dpi 150 engineering diagnostics) and every file
    in results/ are untouched.

Run:   python figures_nature.py
  ->   fig_nature/*.png (300 dpi) + *.svg
       ../report/figures/*.png refreshed from fig_nature (same names
       the LaTeX report includes)
"""
import os
import sys
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import RESULTS, FIGS, RAW_LOGS

# e3_stress exposes N, X, U_SAW, U_PULSE, run_track at module level;
# importing it has no side effects (main() is __main__-guarded).
import e3_stress as e3

# ---------------------------------------------------------------------------
# Nature style sheet (verbatim from P2 figures_nature.py / P1
# hh_figures_nature.py) -- applied AFTER the src imports so it wins.
# ---------------------------------------------------------------------------
NPG = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4",
       "#91D1C2", "#DC0000", "#7E6148"]
GREY = "#666666"

# scheme palette, consistent across every figure: FTCS red, CN dark
# blue, BE teal; markers o / ^ / s
SC = {"ftcs": NPG[0], "cn": NPG[3], "be": NPG[2]}
SMK = {"ftcs": "o", "cn": "^", "be": "s"}
SLB = {"ftcs": "FTCS", "cn": "CN", "be": "BE"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.minor.size": 1.9,
    "ytick.minor.size": 1.9,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

FIG_N = FIGS
REPORT_FIGS = FIGS
os.makedirs(FIG_N, exist_ok=True)
os.makedirs(REPORT_FIGS, exist_ok=True)


def save_nature(fig, name):
    png = os.path.join(FIG_N, name + ".png")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_N, name + ".svg"), format="svg",
                bbox_inches="tight")
    plt.close(fig)
    print("    -> figures/%s.png + .svg" % name)


def grid(ax):
    """Light dotted major grid for log-scale panels (P2 convention)."""
    ax.grid(True, which="major", ls=":", lw=0.4, alpha=0.35)


# ---------------------------------------------------------------------------
# full-precision readers
# ---------------------------------------------------------------------------
def read_csv(name):
    """CSV -> dict of string columns (empty cell -> None)."""
    path = os.path.join(RESULTS, name)
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split(",")
        cols = {k: [] for k in header}
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split(",")
            for k, v in zip(header, parts):
                cols[k].append(v if v != "" else None)
    return cols


def fval(v):
    if v is None:
        return np.nan
    if isinstance(v, str):
        v = v.strip()
        if v.startswith("np.") and "(" in v:
            v = v[v.find("(") + 1:v.rfind(")")]
    return float(v)

def fcol(cols, name):
    """column -> float array (None -> nan, numpy repr strings handled)."""
    return np.array([fval(v) for v in cols[name]])


def icol(cols, name):
    return [int(v) for v in cols[name] if v is not None]


def jload(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return json.load(f)


def _rows(cols, **where):
    """indices of rows matching all key==value constraints."""
    out = []
    for i in range(len(next(iter(cols.values())))):
        if all(cols[k][i] == v for k, v in where.items()):
            out.append(i)
    return out


# ===========================================================================
# e0_convergence -- MMS verification: spatial + temporal panels, with the
# two negative controls (numbers verbatim from results/)
# ===========================================================================
def fig_e0_convergence():
    s = jload("e0_summary.json")
    space = read_csv("e0_space.csv")
    timec = read_csv("e0_time.csv")
    wrong = read_csv("e0_wrongload.csv")

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))

    # ---- panel A: combined spatial refinement (dt = 0.3 h^2) ----
    ax = axes[0]
    hs_g = es_g = None
    for scheme in ("ftcs", "be", "cn"):
        for face in ("harmonic", "arithmetic"):
            idx = _rows(space, scheme=scheme, face=face)
            hs = fcol(space, "h")[idx]
            es = fcol(space, "error")[idx]
            p = s["space"]["%s/%s" % (scheme, face)]["lsq_order"]
            ls = "-" if face == "harmonic" else "--"
            ax.loglog(hs, es, ls, color=SC[scheme], marker=SMK[scheme],
                      ms=4, lw=1.2, mew=0.9,
                      label="%s %s ($p$=%.2f)" % (SLB[scheme], face, p))
            if scheme == "cn" and face == "harmonic":
                hs_g, es_g = hs, es
    ax.loglog(hs_g, [es_g[0] * (x / hs_g[0]) ** 2 for x in hs_g], ":",
              color=GREY, lw=0.9, label="$h^2$ guide")
    w1 = _rows(wrong, variant="W1_sign_flip")
    w1_h = np.array([1.0 / (int(wrong["N"][i]) + 1) for i in w1])
    w1_e = fcol(wrong, "error")[w1]
    ax.loglog(w1_h, w1_e, "x--", color=NPG[7], ms=5, mew=1.3, lw=0.9,
              label="CN sign-flip (control)")
    ax.set_xlabel("$h$")
    ax.set_ylabel("RMS error at $T=0.5$")
    ax.set_title(r"E0-a combined refinement ($\Delta t = 0.3\,h^2$)")
    ax.legend(loc="lower right", ncol=2, fontsize=6.5)
    grid(ax)

    # ---- panel B: temporal refinement (N=40) ----
    ax = axes[1]
    be_d = be_e = cn_d = cn_e = None
    for scheme in ("ftcs", "be", "cn"):
        for face in ("harmonic", "arithmetic"):
            idx = _rows(timec, scheme=scheme, face=face)
            dts = fcol(timec, "dt")[idx]
            es = fcol(timec, "error")[idx]
            p = s["time"]["%s/%s" % (scheme, face)]["lsq_order"]
            ls = "-" if face == "harmonic" else "--"
            ax.loglog(dts, es, ls, color=SC[scheme], marker=SMK[scheme],
                      ms=4, lw=1.2, mew=0.9,
                      label="%s %s ($p$=%.2f)" % (SLB[scheme], face, p))
            if scheme == "be" and face == "harmonic":
                be_d, be_e = dts, es
            if scheme == "cn" and face == "harmonic":
                cn_d, cn_e = dts, es
    ax.loglog(be_d, [be_e[0] * (x / be_d[0]) for x in be_d], ":",
              color=GREY, lw=0.9, label=r"$\Delta t$ guide")
    ax.loglog(cn_d, [cn_e[0] * (x / cn_d[0]) ** 2 for x in cn_d], "-.",
              color=GREY, lw=0.9, label=r"$\Delta t^2$ guide")
    w2 = _rows(wrong, variant="W2_lagged_load")
    w2_d = fcol(wrong, "dt")[w2]
    w2_e = fcol(wrong, "error")[w2]
    ax.loglog(w2_d, w2_e, "x--", color=NPG[7], ms=5, mew=1.3, lw=0.9,
              label="CN lagged loads (control)")
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel("RMS error vs same-grid reference")
    ax.set_title("E0-b temporal refinement ($N=40$)")
    ax.legend(loc="lower right", ncol=2, fontsize=6.5)
    grid(ax)

    fig.tight_layout()
    save_nature(fig, "e0_convergence")


# ===========================================================================
# e1_time / e1_space -- separated order measurements, one panel per scheme
# ===========================================================================
def _e1_panel(ax, xs, es, scheme, p_fit, p_theory, xlab, ref_label):
    ax.loglog(xs, es, "-", color=SC[scheme], marker=SMK[scheme], ms=5,
              lw=1.3, mew=0.9, label="measured ($p$ = %.3f)" % p_fit)
    x0, e0 = xs[0], es[0]
    ax.loglog(xs, [e0 * (x / x0) ** p_theory for x in xs], ":", color=GREY,
              lw=0.9, label=ref_label)
    ax.set_xlabel(xlab)
    ax.set_title("%s ($\\theta=%g$)"
                 % (SLB[scheme], {"ftcs": 0, "be": 1, "cn": 0.5}[scheme]))
    ax.legend(loc="upper left", fontsize=7.5)
    grid(ax)


def fig_e1_time():
    s = jload("e1_summary.json")["time"]
    fig, axes = plt.subplots(1, 3, figsize=(9.9, 3.3))
    for ax, scheme, ttl in zip(
            axes, ("ftcs", "be", "cn"),
            ("FTCS", "backward Euler", "Crank--Nicolson")):
        d = read_csv("e1_time_%s.csv" % scheme)
        idx = _rows(d, scheme=scheme)
        _e1_panel(ax, fcol(d, "dt")[idx], fcol(d, "error")[idx], scheme,
                  s[scheme]["lsq_order"], s[scheme]["theory"],
                  r"$\Delta t$", "slope %g" % s[scheme]["theory"])
        ax.set_title("%s ($\\theta=%g$)"
                     % (ttl, {"ftcs": 0, "be": 1, "cn": 0.5}[scheme]))
    axes[0].set_ylabel("RMS error vs same-grid reference")
    fig.suptitle("E1-T temporal order ($N$=64, $T$=0.1, "
                 "reference-subtracted)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_nature(fig, "e1_time")


def fig_e1_space():
    s = jload("e1_summary.json")["space"]
    fig, axes = plt.subplots(1, 3, figsize=(9.9, 3.3))
    for ax, scheme, ttl in zip(
            axes, ("ftcs", "be", "cn"),
            ("FTCS", "backward Euler", "Crank--Nicolson")):
        d = read_csv("e1_space_%s.csv" % scheme)
        idx = _rows(d, scheme=scheme)
        _e1_panel(ax, fcol(d, "h")[idx], fcol(d, "error")[idx], scheme,
                  s[scheme]["lsq_order"], 2.0, "$h$", "slope 2")
        ax.set_title("%s ($\\theta=%g$)"
                     % (ttl, {"ftcs": 0, "be": 1, "cn": 0.5}[scheme]))
        ax.annotate(r"$\Delta t$ = %g" % s[scheme]["dt"],
                    xy=(0.05, 0.08), xycoords="axes fraction", fontsize=7.5,
                    color=GREY)
    axes[0].set_ylabel("RMS error vs exact solution")
    fig.suptitle("E1-S spatial order (fixed tiny $\\Delta t$, $T$=0.1)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_nature(fig, "e1_space")


# ===========================================================================
# e2_stability -- energy evolution + per-step ratios vs theory
# ===========================================================================
E2_CASES = [
    ("e2_ftcs_neutral.csv", "A", NPG[5],
     r"FTCS $r=r^*$ (mode $N$): neutral $|G|=1$"),
    ("e2_ftcs_growth.csv", "B", NPG[0],
     r"FTCS $r=1.01\,r^*$ (mode $N$)"),
    ("e2_ftcs_sawtooth_r051.csv", "C", NPG[4],
     r"FTCS $r=0.51$ (sawtooth)"),
    ("e2_cn_sawtooth_r051.csv", "D", NPG[3],
     r"CN $r=0.51$ (sawtooth): decays"),
    ("e2_cn_growth.csv", "E", NPG[1],
     r"CN $r=1.01\,r^*$ (mode $N$): decays"),
]


def fig_e2_stability():
    s = jload("e2_summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7))

    ax = axes[0]
    for fn, key, color, label in E2_CASES:
        d = read_csv(fn)
        n = fcol(d, "n")
        E = fcol(d, "energy")
        ax.semilogy(n, E, "-", color=color, lw=1.3, label=label)
        if key in ("B", "C"):
            th = fcol(d, "theory_energy")
            lab = (r"theory $|G_N|^{2n}$, $|G_N|$=1.02" if key == "B"
                   else r"theory spectrum $\sum c_j^2 |G_j|^{2n}$")
            ax.semilogy(n, th, ":", color=color, lw=0.9, label=lab)
    ax.axhline(1.0, color=GREY, lw=0.7, alpha=0.8)
    ax.set_xlabel("step $n$")
    ax.set_ylabel(r"energy $\|u^n\|_2^2$")
    ax.set_title("E2: stability boundary behavior "
                 "($N$=64, $r^*$=%.9f)" % s["r_star"])
    ax.legend(loc="upper left", fontsize=6.5)
    grid(ax)

    ax = axes[1]
    for fn, key, color, label in E2_CASES:
        d = read_csv(fn)
        n = fcol(d, "n")
        r = np.abs(fcol(d, "energy_ratio"))
        if key == "A":
            ax.semilogy(n[1:], r[1:], "-", color=color, lw=1.2,
                        label=r"FTCS $r=r^*$: ratio = 1 (neutral)")
        elif key == "B":
            ax.semilogy(n[1:], r[1:], "-", color=color, lw=1.2,
                        label=r"FTCS $1.01r^*$: ratio $\to |G_N|^2=1.0404$")
            g2 = float(d["g_theory"][-1]) ** 2
            ax.axhline(g2, ls=":", lw=0.9, color=color)
        elif key == "C":
            ax.semilogy(n[1:], r[1:], "-", color=color, lw=1.2,
                        label=r"FTCS $r=0.51$: ratio $\to |G_N|^2=1.0791$")
            g2 = float(d["g_theory"][-1]) ** 2
            ax.axhline(g2, ls=":", lw=0.9, color=color)
        elif key == "D":
            ax.semilogy(n[1:], r[1:], "-", color=color, lw=1.2,
                        label=r"CN $r=0.51$: ratio $< 1$")
    ax.axhline(1.0, color=GREY, lw=0.8, alpha=0.8)
    ax.set_xlabel("step $n$")
    ax.set_ylabel(r"per-step energy ratio $E^n/E^{n-1}$")
    ax.set_title("E2: measured per-step ratios vs theory (dotted)")
    ax.legend(loc="lower right", fontsize=6.5)
    grid(ax)

    fig.tight_layout()
    save_nature(fig, "e2_stability")


# ===========================================================================
# e3_ftcs_blowup -- sawtooth snapshots (FTCS vs CN) + amplitude trajectory
# ===========================================================================
SNAPS_BLOW = [0, 100, 200, 300, 400, 500]


def fig_e3_ftcs_blowup():
    s = jload("e3_summary.json")
    g_theory = s["blowup"]["g_theory"]
    snap = read_csv("e3_snapshots_blowup.csv")
    curves = read_csv("e3_blowup_curves.csv")
    cmap = plt.cm.viridis

    fig, axes = plt.subplots(1, 3, figsize=(9.9, 3.4))

    for ax, scheme, ttl, ylab, symlog in (
            (axes[0], "ftcs", r"FTCS $r=0.51$, sawtooth IC: blow-up",
             "u (symlog)", True),
            (axes[1], "cn", r"CN $r=0.51$ (same setting): stable decay",
             "u", False)):
        for k, n in enumerate(SNAPS_BLOW):
            idx = _rows(snap, scheme=scheme, n=str(n))
            xs = fcol(snap, "x")[idx]
            us = fcol(snap, "u")[idx]
            ax.plot(xs, us, color=cmap(k / (len(SNAPS_BLOW) - 1.0)),
                    lw=1.1, label="n=%d" % n)
        ax.axhline(0.0, color=GREY, lw=0.5, alpha=0.6)
        if symlog:
            ax.set_yscale("symlog", linthresh=1.0)
            grid(ax)
        ax.set_xlabel("$x$")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        ax.legend(fontsize=6, ncol=2)

    ax = axes[2]
    n = fcol(curves, "n")
    ax.semilogy(n, fcol(curves, "ftcs_maxabs"), "-", color=SC["ftcs"],
                lw=1.3, label=r"FTCS $r=0.51$")
    ax.semilogy(n, [g_theory ** int(v) for v in n], ":",
                color=SC["ftcs"], lw=0.9,
                label=r"theory $|G_N|^n$, $|G_N|$=%.4f" % g_theory)
    ax.semilogy(n, fcol(curves, "cn_maxabs"), "-", color=SC["cn"], lw=1.3,
                label=r"CN $r=0.51$")
    ax.semilogy(n, fcol(curves, "be_maxabs"), "-", color=SC["be"], lw=1.3,
                label=r"BE $r=0.51$")
    ax.axhline(1.0, color=GREY, lw=0.7, alpha=0.8)
    ax.set_xlabel("step $n$")
    ax.set_ylabel(r"max$_i\, |u_i^n|$")
    ax.set_title("amplitude trajectory ($N$=64)")
    ax.legend(fontsize=7)
    grid(ax)

    fig.tight_layout()
    save_nature(fig, "e3_ftcs_blowup")


# ===========================================================================
# e3_cn_oscillation -- sharp pulse, large r: three schemes (2x3)
# ===========================================================================
OSC_NS = [0, 1, 2, 3, 5, 10, 20]


def fig_e3_cn_oscillation():
    osc = jload("e3_summary.json")["oscillation"]
    snap = read_csv("e3_osc_snapshots.csv")
    cmap = plt.cm.viridis

    fig, axes = plt.subplots(2, 3, figsize=(9.9, 6.4))
    for row, (tag, r) in enumerate((("pulse_r5", 5.0),
                                    ("pulse_r50", 50.0))):
        o = osc[tag]
        ft_ns = [v for v in OSC_NS if v <= 3]
        for col, (scheme, ttl) in enumerate((
                ("ftcs", r"FTCS $r=%g$: diverges ($|G_N|$=%.1f)"
                 % (r, abs(o["ftcs_g_theory"]))),
                ("cn", r"CN $r=%g$: spurious oscillation ($G_N$=%.3f)"
                 % (r, o["cn_g_theory"])),
                ("be", r"BE $r=%g$: monotone, no oscillation" % r))):
            ax = axes[row, col]
            ns = ft_ns if scheme == "ftcs" else OSC_NS
            for k, nv in enumerate(ns):
                idx = _rows(snap, case=tag, scheme=scheme, n=str(nv))
                if not idx:
                    continue
                ax.plot(fcol(snap, "x")[idx], fcol(snap, "u")[idx],
                        color=cmap(k / (len(ns) - 1.0)), lw=1.1,
                        label="n=%d" % nv)
            ax.axhline(0.0, color=GREY, lw=0.5, alpha=0.6)
            if scheme == "ftcs":
                ax.set_yscale("symlog", linthresh=1.0)
            ax.set_title(ttl, fontsize=9.5)
            ax.legend(fontsize=6)
    for ax in axes.flat:
        ax.set_xlabel("$x$")
    axes[0, 0].set_ylabel("u (symlog)")
    axes[1, 0].set_ylabel("u")
    fig.suptitle("E3: sharp pulse IC, large $r$ --- three schemes "
                 "(exact solution stays smooth and non-negative)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    save_nature(fig, "e3_cn_oscillation")


# ===========================================================================
# e3_extremum -- discrete maximum-principle diagnostics
# (trajectories recomputed with the archived e3_stress kernels; the
#  first-violation step numbers are read verbatim from e3_extremum.csv)
# ===========================================================================
def fig_e3_extremum():
    ext = read_csv("e3_extremum.csv")
    # recomputation with the SAME kernels (deterministic)
    r40 = e3.run_track(0.0, 0.40, e3.U_PULSE, 400)
    r51 = e3.run_track(0.0, 0.51, e3.U_PULSE, 500)
    cnr5 = e3.run_track(0.5, 5.0, e3.U_PULSE, 20)
    ber5 = e3.run_track(1.0, 5.0, e3.U_PULSE, 20)
    recF = e3.run_track(0.0, 0.51, e3.U_SAW, 500)
    recC = e3.run_track(0.5, 0.51, e3.U_SAW, 500)
    recB = e3.run_track(1.0, 0.51, e3.U_SAW, 500)

    first_new = ext["first_n_newmax"][
        ext["case"].index("ftcs_r051_pulse")]

    fig, axes = plt.subplots(1, 3, figsize=(9.9, 3.4))

    ax = axes[0]
    ax.semilogy(r40["n"], r40["mx"], "-", color=SC["ftcs"], lw=1.3,
                label=r"FTCS $r=0.4$ max")
    ax.semilogy(r51["n"], r51["mx"], "--", color=SC["ftcs"], lw=1.3,
                label=r"FTCS $r=0.51$ max")
    ax.axhline(1.0, color=GREY, lw=0.8, alpha=0.8)
    ax.annotate("new extremum appears (n=%s)" % first_new,
                xy=(0.35, 0.15), xycoords="axes fraction", fontsize=8,
                color=SC["ftcs"])
    ax.set_xlabel("step $n$")
    ax.set_ylabel("discrete max")
    ax.set_title(r"FTCS pulse IC: $r\leq 1/2$ preserved, $r>1/2$ violated")
    ax.legend(fontsize=7)
    grid(ax)

    ax = axes[1]
    ax.plot(cnr5["n"], cnr5["mx"], "-", color=SC["cn"], lw=1.3,
            label=r"CN $r=5$ max")
    ax.plot(cnr5["n"], cnr5["mn"], "--", color=SC["cn"], lw=1.3,
            label=r"CN $r=5$ min")
    ax.plot(ber5["n"], ber5["mx"], "-", color=SC["be"], lw=1.3,
            label=r"BE $r=5$ max")
    ax.plot(ber5["n"], ber5["mn"], "--", color=SC["be"], lw=1.3,
            label=r"BE $r=5$ min")
    ax.axhline(0.0, color=GREY, lw=0.8, alpha=0.8)
    ax.axhline(1.0, color=GREY, lw=0.8, alpha=0.3)
    ax.annotate("CN min $<$ 0: violation\n(undershoot at n=1)",
                xy=(0.55, 0.12), xycoords="axes fraction", fontsize=8,
                color=SC["cn"])
    ax.set_xlabel("step $n$")
    ax.set_ylabel("discrete max / min")
    ax.set_title(r"pulse IC, $r=5$: CN violates, BE preserves")
    ax.legend(fontsize=7)

    ax = axes[2]
    ax.semilogy(recF["n"], recF["mx"], "-", color=SC["ftcs"], lw=1.3,
                label=r"FTCS $r=0.51$ max")
    ax.semilogy(recC["n"], recC["mx"], "-", color=SC["cn"], lw=1.3,
                label=r"CN $r=0.51$ max")
    ax.semilogy(recB["n"], recB["mx"], "-", color=SC["be"], lw=1.3,
                label=r"BE $r=0.51$ max")
    ax.axhline(1.0, color=GREY, lw=0.8, alpha=0.8)
    ax.set_xlabel("step $n$")
    ax.set_ylabel("discrete max")
    ax.set_title(r"sawtooth IC, $r=0.51$: FTCS exceeds 1, CN/BE stay"
                 " within")
    ax.legend(fontsize=7)
    grid(ax)

    fig.suptitle("E3: discrete maximum-principle diagnostics "
                 "($u_0$ range marked at 1 / 0)", fontsize=11,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_nature(fig, "e3_extremum")


# ===========================================================================
# e3_energy -- energy view: blow-up at r=0.51 vs persisting pattern at
# r=50 (numbers verbatim from results/)
# ===========================================================================
def fig_e3_energy():
    curves = read_csv("e3_blowup_curves.csv")
    pulse = read_csv("e3_energy_pulse_r50.csv")

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))

    ax = axes[0]
    t = fcol(curves, "t")
    for scheme, col in (("ftcs", "ftcs_energy"), ("cn", "cn_energy"),
                        ("be", "be_energy")):
        E = fcol(curves, col)
        ax.semilogy(t, E / E[0], "-", color=SC[scheme], lw=1.3,
                    label=r"%s $r=0.51$" % SLB[scheme])
    ax.axhline(1.0, color=GREY, lw=0.7, alpha=0.8)
    ax.set_xlabel("$t$")
    ax.set_ylabel("$E(t)/E(0)$")
    ax.set_title(r"sawtooth IC, $r=0.51$: FTCS energy blows up")
    ax.legend(fontsize=8)
    grid(ax)

    ax = axes[1]
    n = fcol(pulse, "n")
    for scheme in ("cn", "be"):
        E = fcol(pulse, "%s_energy" % scheme)
        M = fcol(pulse, "%s_maxabs" % scheme)
        ax.semilogy(n, E / E[0], "-", color=SC[scheme], lw=1.3,
                    label=r"%s $r=50$: $E/E_0$" % SLB[scheme])
        ax.semilogy(n, M / M[0], "--", color=SC[scheme], lw=1.3,
                    label=r"%s $r=50$: max$|u|/$max$|u_0|$" % SLB[scheme])
    ax.axhline(1.0, color=GREY, lw=0.7, alpha=0.8)
    ax.set_xlabel("step $n$")
    ax.set_title(r"pulse IC, $r=50$: CN energy decays, pattern persists")
    ax.legend(fontsize=7)
    grid(ax)

    fig.suptitle(r"E3: energy view, $E(t) = h\, \sum_i u_i^2$",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_nature(fig, "e3_energy")


# ===========================================================================
# e4_convergence -- variable coefficient: harmonic vs arithmetic faces
# ===========================================================================
def fig_e4_convergence():
    s = jload("e4_summary.json")["convergence"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    for ax, pname, ttl in zip(
            axes, ("smooth", "jump"),
            (r"smooth profile $a = 1+0.5\cos(2\pi x)$",
             r"layered profile $a = 2/0.5$ @ $x=0.5$")):
        d = read_csv("e4_%s_conv.csv" % pname)
        hs_g = es_g = None
        for face, color, mk, ls in (("harmonic", NPG[0], "o", "-"),
                                    ("arithmetic", NPG[3], "s", "--")):
            idx = _rows(d, face=face)
            hs = fcol(d, "h")[idx]
            es = fcol(d, "err_rms")[idx]
            p = s[pname][face]["lsq_order"]
            ax.loglog(hs, es, ls, color=color, marker=mk, ms=5, lw=1.3,
                      mew=0.9, label="%s ($p$ = %.3f)" % (face, p))
            if face == "harmonic":
                hs_g, es_g = hs, es
        ax.loglog(hs_g, [es_g[0] * (x / hs_g[0]) ** 2 for x in hs_g], ":",
                  color=GREY, lw=0.9, label="slope 2")
        ax.set_xlabel("$h$")
        ax.set_ylabel("RMS error vs $N$=2000 CN reference")
        ax.set_title(ttl)
        ax.legend(fontsize=7.5)
        grid(ax)
    fig.suptitle("E4: variable-coefficient convergence, harmonic vs "
                 "arithmetic face means (CN, $\\Delta t=0.1h^2$)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_nature(fig, "e4_convergence")


# ===========================================================================
# e4_degradation -- eps -> 0 degeneracy to the constant-coefficient solve
# ===========================================================================
def fig_e4_degradation():
    s = jload("e4_summary.json")["degradation"]
    d = read_csv("e4_degradation.csv")
    eps = fcol(d, "eps")
    err = fcol(d, "err_rms_vs_eps0")
    eps_arr, err_arr = eps[1:], err[1:]          # skip eps=1 (same as e4)
    anchor = s["anchor_vs_exact"]
    degen = s["degeneracy_maxdiff"]

    fig, ax = plt.subplots(figsize=(5.0, 3.9))
    ax.loglog(eps_arr, err_arr, "o-", color=NPG[0], ms=5, lw=1.3, mew=0.9,
              label=r"rms$(u_\epsilon,\, u_0)$")
    e0 = err_arr[0]
    ax.loglog(eps_arr, [e0 * x for x in eps_arr], ":", color=GREY, lw=0.9,
              label="slope 1")
    ax.axhline(anchor, color=GREY, ls="--", lw=1.0,
               label="anchor: rms$(u_0,$ exact$)$=%.2e" % anchor)
    ax.annotate(r"$\epsilon=0$: identical to constant-coefficient solve"
                "\n(max diff = %.1e, degeneracy exact)" % degen,
                xy=(0.30, 0.12), xycoords="axes fraction", fontsize=7.5,
                color=GREY)
    ax.set_xlabel(r"$\epsilon$   ($a = 1 + \epsilon \cos 2\pi x$)")
    ax.set_ylabel(r"rms$(u_\epsilon - u_{\epsilon=0})$")
    ax.set_title("E4: degradation to the constant-coefficient solution "
                 "($N$=64, lsq $p$=%.3f)" % s["lsq_order"])
    ax.legend(fontsize=7.5)
    grid(ax)
    fig.tight_layout()
    save_nature(fig, "e4_degradation")


# ===========================================================================
# e4_ftcs_scan -- variable-coefficient FTCS stability scan
# ===========================================================================
def fig_e4_ftcs_scan():
    s = jload("e4_summary.json")["ftcs_scan"]
    d = read_csv("e4_ftcs_stabscan.csv")
    colors = {"smooth": NPG[0], "jump": NPG[3]}

    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    for pname in ("smooth", "jump"):
        idx = _rows(d, profile=pname, case="scan")
        rs = fcol(d, "r_eff")[idx]
        ys = []
        for i in idx:
            ratio = float(d["energy_ratio_final"][i])
            if ratio == float("inf") or ratio > 1e8:
                ys.append(8.0)                     # clipped at 1e8, as e4
            else:
                ys.append(np.log10(max(ratio, 1e-8)))
        ax.plot(rs, ys, "-o", color=colors[pname], ms=4.5, lw=1.2,
                mew=0.9, label="%s (scan)" % pname)
        rc = s[pname]["r_eff_crit_sharp"]
        ax.axvline(rc, color=colors[pname], ls=":", lw=1.3,
                   label="%s sharp bound %.6f" % (pname, rc))
    ax.axvline(0.5, color=GREY, ls="--", lw=1.1,
               label="sufficient bound 0.5")
    ax.axhline(0.0, color=GREY, lw=0.7, alpha=0.6)
    ax.set_xlabel(r"$r_{\mathrm{eff}} = \max(a)\,\Delta t / h^2$")
    ax.set_ylabel(r"$\log_{10}\,(E_{\mathrm{final}}/E_0)$")
    ax.set_title("E4: variable-coefficient FTCS stability scan "
                 "($N$=64, sawtooth, 3000 steps, clipped at $10^8$)")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    save_nature(fig, "e4_ftcs_scan")


# ===========================================================================
# e5_cost -- matched-accuracy cost (numbers VERBATIM from the archived
# run; wall-clock timings are never re-run)
# ===========================================================================
def fig_e5_cost():
    cost = read_csv("e5_cost.csv")
    ps = read_csv("e5_perstep.csv")

    fig, axes = plt.subplots(1, 3, figsize=(9.9, 3.4))

    ax = axes[0]
    for scheme in ("ftcs", "cn", "be"):
        idx = _rows(cost, scheme=scheme, is_best="1")
        tg = fcol(cost, "target")[idx]
        wl = fcol(cost, "wall_median_s")[idx]
        ax.loglog(tg, wl, "-o", color=SC[scheme], ms=5, lw=1.3, mew=0.9,
                  label=SLB[scheme])
    ax.set_xlabel("target RMS error")
    ax.set_ylabel("wall-clock (s, median of 5)")
    ax.set_title("cost to reach common accuracy targets")
    ax.legend(fontsize=8)
    grid(ax)

    ax = axes[1]
    for scheme in ("ftcs", "cn", "be"):
        idx = _rows(cost, scheme=scheme, is_best="1")
        tg = fcol(cost, "target")[idx]
        m = fcol(cost, "m")[idx]
        ax.loglog(tg, m, "-o", color=SC[scheme], ms=5, lw=1.3, mew=0.9,
                  label=SLB[scheme])
    ax.set_xlabel("target RMS error")
    ax.set_ylabel("total steps $m$")
    ax.set_title("step count: FTCS explosion vs CN")
    ax.legend(fontsize=8)
    grid(ax)

    ax = axes[2]
    for scheme in ("ftcs", "cn", "be"):
        idx = _rows(ps, scheme=scheme)
        Ns = fcol(ps, "N")[idx]
        w = fcol(ps, "wall_per_step_s")[idx]
        ax.loglog(Ns, w, "-o", color=SC[scheme], ms=5, lw=1.3, mew=0.9,
                  label=SLB[scheme])
    ax.set_xlabel("$N$")
    ax.set_ylabel("wall-clock per step (s)")
    ax.set_title("per-step cost decomposition")
    ax.legend(fontsize=8)
    grid(ax)

    fig.suptitle("E5: cost analysis ($T$=0.1, exact $\\sin(\\pi x)$, "
                 "same $m$-ladder for all schemes)", fontsize=11,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_nature(fig, "e5_cost")


# ===========================================================================
def main():
    import time
    t0 = time.time()
    from matplotlib.font_manager import findfont
    print("figures_nature: NPG style | Arial -> %s" % findfont("Arial"))
    print("data: read from data_package/results/; "
          "E3 extremum trajectories recomputed with e3_stress kernels")
    for f in (fig_e0_convergence, fig_e1_time, fig_e1_space,
              fig_e2_stability, fig_e3_ftcs_blowup, fig_e3_cn_oscillation,
              fig_e3_extremum, fig_e3_energy, fig_e4_convergence,
              fig_e4_degradation, fig_e4_ftcs_scan, fig_e5_cost):
        print("rendering %s ..." % f.__name__)
        f()
    print("done. 12 report figures in data_package/figures/ (png 300 dpi + svg); "
          "5 auxiliary figures are drawn by make_missing_figs.py and "
          "replot_linf.py; %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
