# -*- coding: utf-8 -*-
"""e2_stability.py — E2: FTCS 谱稳定界的精确验证 + CN 无条件稳定性.

设置 (常系数 kappa=1, N=64, 齐次 Dirichlet):
    h = 1/(N+1) = 1/65,  模态角 theta_j = j*pi/(N+1),  j = 1..N.
    FTCS 放大因子:  G_j = 1 - 4 r sin^2(theta_j/2),  r = dt/h^2.
    精确谱稳定极限 (最高模态 j=N, theta_max = N*pi/(N+1)):
        r* = 1 / (2 sin^2(theta_max/2))   (N→∞ 时 → 1/2, 有限 N 略高于 1/2)
    CN 放大因子:    G_j = (1 - 2 r sin^2(theta_j/2)) / (1 + 2 r sin^2(theta_j/2)),
                    恒有 |G_j| <= 1 (无条件稳定).

实验:
    A. FTCS @ r = r*   (精确取到谱极限), 最高模态 IC:
       每步能量比应 = 1 (|G| = 1 中性稳定, 模态放大因子 = -1).
    B. FTCS @ r = 1.01 r*, 最高模态 IC: 指数增长, 斜率 log|G_N|,
       |G_N| = 4*1.01*r* sin^2 - 1 = 1.02.
    C. FTCS @ r = 0.51, 锯齿 IC u_i = (-1)^i (含最高模态分量, 坑2):
       仅最高几个模态失稳, 能量指数增长, 渐近比 = |G_N|^2.
    D. CN @ r = 0.51, 同锯齿 IC: 稳定, 能量单调不增 (逐步比 <= 1+eps),
       最高模态被强阻尼 |G_N| ~ 0.0096 —— 同一设置下 FTCS 爆、CN 灭.
    E. CN @ r = 1.01 r*, 最高模态 IC: 仍稳定 (无条件性).

理论对照: 初始投影 c_j (离散正弦变换), 精确谱能量
    E_th(n) = (N+1)/2 * sum_j c_j^2 * G_j^(2n)  逐行写入 CSV.

输出: results/e2_ftcs_neutral.csv, e2_ftcs_growth.csv,
      e2_ftcs_sawtooth_r051.csv, e2_cn_sawtooth_r051.csv,
      e2_cn_growth.csv, e2_summary.json, figs/e2_stability.png.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_utils import (RESULTS, setup_stdout, ensure_dirs, remove_old,
                          write_csv, write_json, env_report, savefig)
from solvers import solve_ibvp
import matplotlib.pyplot as plt

N = 64
KAPPA = 1.0
LOG = os.path.join(os.path.dirname(RESULTS), "raw_logs", "console_wave1.txt")

h = 1.0 / (N + 1)
j = np.arange(1, N + 1)
theta = j * np.pi / (N + 1)
lam = -4.0 * KAPPA / (h * h) * np.sin(theta / 2) ** 2   # L 的精确特征值
theta_max = theta[-1]
s2_max = np.sin(theta_max / 2) ** 2
R_STAR = 1.0 / (2.0 * s2_max)

# 模态矩阵 S[i-1, j-1] = sin(i*j*pi/(N+1))
I_IDX = np.arange(1, N + 1)
S = np.sin(np.outer(I_IDX, j) * np.pi / (N + 1))


def proj_coeffs(u0):
    """初值在模态基上的投影系数 c_j (正交归一常数 2/(N+1))."""
    return (2.0 / (N + 1)) * (S.T @ u0)


def mode_vec(k):
    """第 k 个特征模态 v_k (节点 i=1..N)."""
    return np.sin(I_IDX * k * np.pi / (N + 1))


def theory_energy(c, G, n_arr):
    """精确谱能量 E(n) = (N+1)/2 sum_j c_j^2 G_j^(2n)."""
    E = []
    for n in n_arr:
        E.append((N + 1) / 2.0 * float(np.sum((c ** 2) * (G ** 2) ** n)))
    return np.array(E)


def run_case(scheme_theta, r, u0, n_steps, tag):
    """跑一个 E2 案例, 记录逐步能量/能量比/模态放大, 返回记录数组."""
    dt = r * h * h
    rec = {"n": [], "t": [], "energy": [], "ratio": [], "theory_energy": [],
           "mode_amp": [], "mode_ratio": []}
    c = proj_coeffs(u0)
    if scheme_theta == 0.0:
        G = 1.0 + dt * lam
    else:
        G = (1.0 + dt * lam / 2.0) / (1.0 - dt * lam / 2.0)
    gN = G[-1]

    def cb(n, t, u):
        rec["n"].append(n)
        rec["t"].append(t)
        rec["energy"].append(float(np.dot(u, u)))
        amp = float(np.dot(mode_vec(N) / np.dot(mode_vec(N), mode_vec(N)), u))
        rec["mode_amp"].append(amp)

    solve_ibvp(N, dt, u0, n_steps=n_steps, theta=scheme_theta, callback=cb)
    rec["ratio"] = [None] + [rec["energy"][i] / rec["energy"][i - 1]
                             for i in range(1, len(rec["energy"]))]
    rec["mode_ratio"] = [None] + [rec["mode_amp"][i] / rec["mode_amp"][i - 1]
                                  for i in range(1, len(rec["mode_amp"]))]
    rec["theory_energy"] = theory_energy(c, G, rec["n"])
    rec["g_theory"] = float(abs(gN))
    rec["G"] = G
    rec["c"] = c
    return rec


def main():
    setup_stdout(LOG)
    ensure_dirs()
    figs = os.path.join(os.path.dirname(RESULTS), "figures")
    remove_old(*[os.path.join(RESULTS, f) for f in (
        "e2_ftcs_neutral.csv", "e2_ftcs_growth.csv", "e2_ftcs_sawtooth_r051.csv",
        "e2_cn_sawtooth_r051.csv", "e2_cn_growth.csv", "e2_summary.json")],
        os.path.join(figs, "e2_stability.png"))
    print("=" * 78)
    print("E2 谱稳定界精确验证 (kappa=1, N=%d, h=1/%d)" % (N, N + 1))
    print("env: %s" % env_report())
    print("theta_max = N*pi/(N+1) = %.15f" % theta_max)
    print("sin^2(theta_max/2) = %.15f" % s2_max)
    print("r* = 1/(2 sin^2(theta_max/2)) = %.15f  (r* - 0.5 = %.3e)"
          % (R_STAR, R_STAR - 0.5))
    print("-" * 78)

    vN = mode_vec(N)
    u_modeN = vN / np.sqrt(np.dot(vN, vN))     # 归一化最高模态 IC
    u_saw = np.array([(-1.0) ** i for i in I_IDX])  # 锯齿 IC (含最高模态)

    summary = {"env": env_report(), "N": N, "h": h, "kappa": KAPPA,
               "theta_max": float(theta_max), "sin2_theta_max_half": float(s2_max),
               "r_star": R_STAR}

    def dump_csv(rec, fname, theory_ratio_col):
        write_csv(os.path.join(RESULTS, fname),
                  ["n", "t", "energy", "energy_ratio", "theory_energy",
                   "theory_ratio", "mode_amp", "mode_ratio", "g_theory"],
                  [(n, t, e, ra, te, tr, ma, mr, rec["g_theory"])
                   for n, t, e, ra, te, tr, ma, mr in zip(
                       rec["n"], rec["t"], rec["energy"], rec["ratio"],
                       rec["theory_energy"], theory_ratio_col,
                       rec["mode_amp"], rec["mode_ratio"])])

    # ---- A: FTCS @ r* 中性稳定 ----
    recA = run_case(0.0, R_STAR, u_modeN, 500, "A")
    ratios = np.array([v for v in recA["ratio"][1:]])
    max_dev = float(np.max(np.abs(ratios - 1.0)))
    mr = np.array([v for v in recA["mode_ratio"][1:]])
    mode_dev = float(np.max(np.abs(mr - (-1.0))))
    gA = float(abs(recA["G"][-1]))
    print("[A] FTCS @ r = r* (mode-N IC, 500 步): 理论 |G_N| = %.15f" % gA)
    print("    逐步能量比 |ratio - 1| 最大 = %.3e  (中性稳定 |G|=1)" % max_dev)
    print("    模态放大因子 |G_num + 1| 最大 = %.3e  (理论 G_N = -1)" % mode_dev)
    dump_csv(recA, "e2_ftcs_neutral.csv", [1.0] * len(recA["n"]))
    summary["A_ftcs_neutral"] = {
        "r": R_STAR, "steps": 500, "g_theory": gA,
        "max_abs_ratio_minus_1": max_dev, "max_abs_modeG_plus_1": mode_dev,
        "energy_first": recA["energy"][0], "energy_last": recA["energy"][-1],
        "pass": bool(max_dev < 1e-10 and mode_dev < 1e-10)}
    print("    -> %s" % ("PASS" if summary["A_ftcs_neutral"]["pass"] else "FAIL"))

    # ---- B: FTCS @ 1.01 r* 指数增长 ----
    rB = 1.01 * R_STAR
    recB = run_case(0.0, rB, u_modeN, 1000, "B")
    gB_theory = float(abs(recB["G"][-1]))
    n_arr = np.array(recB["n"][1:])
    E_arr = np.array(recB["energy"][1:])
    tail = slice(len(n_arr) - 400, len(n_arr))
    slope = float(np.polyfit(n_arr[tail], np.log(E_arr[tail] + 1e-300), 1)[0])
    gB_fit = float(np.exp(0.5 * slope))
    ratiosB = np.array(recB["ratio"][1:])
    tail_ratio = float(np.mean(ratiosB[-100:]))
    print("[B] FTCS @ r = 1.01 r* (mode-N IC, 1000 步): 理论 |G_N| = %.12f" % gB_theory)
    print("    拟合 |G| = %.12f (末 400 步 log 能量斜率)  | 末 100 步平均能量比 = %.12f"
          % (gB_fit, tail_ratio))
    print("    能量: E0 = %.6e -> E1000 = %.6e (增长 %.3e 倍)"
          % (recB["energy"][0], recB["energy"][-1],
             recB["energy"][-1] / recB["energy"][0]))
    dump_csv(recB, "e2_ftcs_growth.csv",
             [gB_theory ** 2 if n >= 1 else None for n in recB["n"]])
    summary["B_ftcs_growth"] = {
        "r": rB, "steps": 1000, "g_theory": gB_theory, "g_fitted": gB_fit,
        "tail_mean_ratio": tail_ratio, "energy_first": recB["energy"][0],
        "energy_last": recB["energy"][-1],
        "pass": bool(abs(gB_fit / gB_theory - 1.0) < 1e-6 and
                     tail_ratio > 1.0)}
    print("    -> %s" % ("PASS" if summary["B_ftcs_growth"]["pass"] else "FAIL"))

    # ---- C: FTCS @ r=0.51, 锯齿 IC ----
    recC = run_case(0.0, 0.51, u_saw, 1000, "C")
    gC_theory = float(abs(recC["G"][-1]))
    n_arr = np.array(recC["n"][1:])
    E_arr = np.array(recC["energy"][1:])
    tail = slice(len(n_arr) - 400, len(n_arr))
    slope = float(np.polyfit(n_arr[tail], np.log(E_arr[tail] + 1e-300), 1)[0])
    gC_fit = float(np.exp(0.5 * slope))
    ratiosC = np.array(recC["ratio"][1:])
    tail_ratioC = float(np.mean(ratiosC[-100:]))
    unstable_modes = int(np.sum(np.abs(recC["G"]) > 1.0))
    print("[C] FTCS @ r = 0.51 > r* (sawtooth IC, 1000 步): 理论 |G_N| = %.12f" % gC_theory)
    print("    失稳模态数 |G_j|>1: %d / %d  (r=0.51 只激起最高几个模态, 坑2)"
          % (unstable_modes, N))
    print("    拟合 |G| = %.12f  | 末 100 步平均能量比 = %.12f (理论 |G_N|^2 = %.12f)"
          % (gC_fit, tail_ratioC, gC_theory ** 2))
    print("    能量: E0 = %.6e -> E1000 = %.6e (爆掉)" % (recC["energy"][0], recC["energy"][-1]))
    dump_csv(recC, "e2_ftcs_sawtooth_r051.csv",
             [gC_theory ** 2 if n >= 1 else None for n in recC["n"]])
    summary["C_ftcs_sawtooth_r051"] = {
        "r": 0.51, "steps": 1000, "g_theory": gC_theory, "g_fitted": gC_fit,
        "unstable_modes": unstable_modes, "tail_mean_ratio": tail_ratioC,
        "theory_tail_ratio": gC_theory ** 2,
        "energy_first": recC["energy"][0], "energy_last": recC["energy"][-1],
        "pass": bool(abs(gC_fit / gC_theory - 1.0) < 1e-4 and
                     recC["energy"][-1] > 1e6 * recC["energy"][0])}
    print("    -> %s" % ("PASS" if summary["C_ftcs_sawtooth_r051"]["pass"] else "FAIL"))

    # ---- D: CN @ r=0.51, 同锯齿 IC ----
    recD = run_case(0.5, 0.51, u_saw, 1000, "D")
    ratiosD = np.array(recD["ratio"][1:])
    max_ratioD = float(np.max(ratiosD))
    gD_theory = float(abs(recD["G"][-1]))
    print("[D] CN @ r = 0.51 (同锯齿 IC, 1000 步): 理论 |G_N| = %.12f (最高模态被强阻尼)"
          % gD_theory)
    print("    逐步能量比最大 = %.15f (<= 1 + 浮点容差 => 能量不增)"
          % max_ratioD)
    print("    能量: E0 = %.6e -> E1000 = %.6e (衰减)" % (recD["energy"][0], recD["energy"][-1]))
    dump_csv(recD, "e2_cn_sawtooth_r051.csv",
             [gD_theory ** 2 if n >= 1 else None for n in recD["n"]])
    summary["D_cn_sawtooth_r051"] = {
        "r": 0.51, "steps": 1000, "g_theory": gD_theory,
        "max_ratio": max_ratioD, "energy_first": recD["energy"][0],
        "energy_last": recD["energy"][-1],
        "pass": bool(max_ratioD <= 1.0 + 1e-10)}
    print("    -> %s" % ("PASS" if summary["D_cn_sawtooth_r051"]["pass"] else "FAIL"))

    # ---- E: CN @ 1.01 r*, mode-N IC ----
    recE = run_case(0.5, 1.01 * R_STAR, u_modeN, 1000, "E")
    ratiosE = np.array(recE["ratio"][1:])
    max_ratioE = float(np.max(ratiosE))
    gE_theory = float(abs(recE["G"][-1]))
    print("[E] CN @ r = 1.01 r* (mode-N IC, 1000 步): 理论 |G_N| = %.12f, "
          "能量比最大 = %.15f" % (gE_theory, max_ratioE))
    dump_csv(recE, "e2_cn_growth.csv",
             [gE_theory ** 2 if n >= 1 else None for n in recE["n"]])
    summary["E_cn_growth"] = {
        "r": 1.01 * R_STAR, "steps": 1000, "g_theory": gE_theory,
        "max_ratio": max_ratioE, "energy_first": recE["energy"][0],
        "energy_last": recE["energy"][-1],
        "pass": bool(max_ratioE <= 1.0 + 1e-10)}
    print("    -> %s" % ("PASS" if summary["E_cn_growth"]["pass"] else "FAIL"))

    summary["all_pass"] = bool(all(summary[k]["pass"] for k in
                                   ("A_ftcs_neutral", "B_ftcs_growth",
                                    "C_ftcs_sawtooth_r051", "D_cn_sawtooth_r051",
                                    "E_cn_growth")))
    write_json(os.path.join(RESULTS, "e2_summary.json"), summary)

    # ---- 图: 左 = 能量演化 (semilogy), 右 = 逐步能量比 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ax = axes[0]
    ax.semilogy(recA["n"], recA["energy"], "-", color="tab:purple", lw=1.4,
                label="FTCS r=r* (mode N): neutral |G|=1")
    ax.semilogy(recB["n"], recB["energy"], "-", color="tab:red", lw=1.4,
                label="FTCS r=1.01 r* (mode N)")
    ax.semilogy(recB["n"], recB["theory_energy"], ":", color="tab:red", lw=1.2,
                label="theory $|G_N|^{2n}$, |G|=1.02")
    ax.semilogy(recC["n"], recC["energy"], "-", color="tab:orange", lw=1.4,
                label="FTCS r=0.51 (sawtooth)")
    ax.semilogy(recC["n"], recC["theory_energy"], ":", color="tab:orange", lw=1.2,
                label="theory spectrum $\\sum c_j^2 |G_j|^{2n}$")
    ax.semilogy(recD["n"], recD["energy"], "-", color="tab:blue", lw=1.4,
                label="CN r=0.51 (sawtooth): decays")
    ax.semilogy(recE["n"], recE["energy"], "-", color="tab:cyan", lw=1.4,
                label="CN r=1.01 r* (mode N): decays")
    ax.axhline(1.0, color="k", lw=0.6, alpha=0.4)
    ax.set_xlabel("step n")
    ax.set_ylabel("energy $\\|u^n\\|_2^2$")
    ax.set_title("E2: stability boundary behavior (N=%d, $r^*$=%.9f)" % (N, R_STAR))
    ax.legend(loc="center left", fontsize=7)

    ax = axes[1]
    steps = recA["n"][1:]
    ax.semilogy(steps, np.abs(recA["ratio"][1:]), "-", color="tab:purple",
                lw=1.2, label="FTCS r=r*: ratio = 1 (neutral)")
    steps = recB["n"][1:]
    ax.semilogy(steps, np.abs(recB["ratio"][1:]), "-", color="tab:red", lw=1.2,
                label="FTCS 1.01r*: ratio $\\to |G_N|^2=1.0404$")
    ax.semilogy(steps, [gB_theory ** 2] * len(steps), ":", color="tab:red", lw=1.2)
    steps = recC["n"][1:]
    ax.semilogy(steps, np.abs(recC["ratio"][1:]), "-", color="tab:orange", lw=1.2,
                label="FTCS r=0.51: ratio $\\to |G_N|^2=1.0791$")
    ax.semilogy(steps, [gC_theory ** 2] * len(steps), ":", color="tab:orange", lw=1.2)
    steps = recD["n"][1:]
    ax.semilogy(steps, np.abs(recD["ratio"][1:]), "-", color="tab:blue", lw=1.2,
                label="CN r=0.51: ratio < 1")
    ax.axhline(1.0, color="k", lw=0.8, alpha=0.6)
    ax.set_xlabel("step n")
    ax.set_ylabel("per-step energy ratio $E^n/E^{n-1}$")
    ax.set_title("E2: measured per-step ratios vs theory (dotted)")
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    savefig(fig, "e2_stability.png")

    print("-" * 78)
    print("E2 验收: %s" % ("ALL PASS" if summary["all_pass"] else "存在 FAIL"))
    print("输出: results/e2_*.csv, results/e2_summary.json, figs/e2_stability.png")
    print("=" * 78)
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
