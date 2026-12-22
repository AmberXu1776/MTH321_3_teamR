# -*- coding: utf-8 -*-
"""e3_stress.py — E3: 应力测试与极值原理诊断 ("稳定 != 准确").

设置 (常系数 kappa=1, N=64, 齐次 Dirichlet, h=1/65, 复用 E2 场地):
    最高模态角 theta_max = N*pi/(N+1), s2 = sin^2(theta_max/2) = 0.999416...
    放大因子 (最高模态, r = dt/h^2):
        FTCS: G_N = 1 - 4 r s2            (r <= r* 时 |G_N| <= 1)
        CN:   G_N = (1 - 2 r s2)/(1 + 2 r s2)   (恒 |G_N| <= 1, 无条件稳定)
        BE:   G_N = 1/(1 + 4 r s2)        (恒 0 < G_N < 1, L-稳定强阻尼)
    初值:
        锯齿   u_i = (-1)^i                (E2 复用, 含最高模态分量)
        尖脉冲 exp(-((x-0.5)/(1.5h))^2)    (非光滑 IC, 激发网格尺度模态;
                                            精确解由极值原理恒 >= 0)

实验:
    1. FTCS 爆炸演示: r=0.51 + 锯齿 IC, 500 步 —— 逐步解曲线 (symlog)
       展示锯齿幅度指数放大; 同设置 CN/BE 稳定衰减; 增长率拟合 vs 谱理论
       (E2 已证 |G_N| = 1.038808870, 此处复验).
    2. CN 振荡缺陷 (报告核心素材): 尖脉冲/锯齿 IC + 大 r (r=5, r=50),
       t=0+ (第 1~2 步) 即出现空间交替锯齿纹 —— 非物理高频振荡
       (热方程非负初值 + 齐次 Dirichlet 的解恒非负, 离散解出现负值
       即违反极值原理/正性). 对照: BE 同设置单调无振荡; FTCS 同设置
       直接发散 (|G_N| = 19.0 / 198.9, 两三步内数值爆掉) —— 三格式对比.
    3. 极值原理诊断: 逐步追踪离散 max/min, 输出"新极值首次出现时刻表":
       理论预期 FTCS r<=1/2 保持 (迭代矩阵为凸组合, 非负),
       r>1/2 违反; CN 大 r 违反 (迭代矩阵非非负); BE 全程保持
       ((I - dt L)^{-1} 非负且行和为 1).
    4. 能量视角: E(t) = h * sum_i u_i^2 的时间曲线, 三格式对比:
       r=0.51 锯齿 (FTCS 增长 vs CN/BE 衰减) 与 r=50 脉冲
       (CN 能量衰减但 max|u| 长期振荡 —— 能量稳定不等于定性正确).

输出: results/e3_blowup_curves.csv, e3_snapshots_blowup.csv,
      e3_osc_snapshots.csv, e3_extremum.csv, e3_energy_pulse_r50.csv,
      e3_summary.json,
      figs/e3_ftcs_blowup.png, e3_cn_oscillation.png, e3_extremum.png,
      e3_energy.png.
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
LOG = os.path.join(os.path.dirname(RESULTS), "raw_logs", "console_wave2.txt")

h = 1.0 / (N + 1)
X = h * np.arange(1, N + 1)
THETA_MAX = N * np.pi / (N + 1)
S2_MAX = float(np.sin(THETA_MAX / 2.0) ** 2)

U_SAW = np.array([(-1.0) ** i for i in range(1, N + 1)])     # 锯齿 IC
SIGMA_H = 1.0                                                 # 脉冲宽度 (单位 h)
U_PULSE = np.exp(-((X - 0.5) / (SIGMA_H * h)) ** 2)          # 尖脉冲 IC

NAME = {0.0: "ftcs", 0.5: "cn", 1.0: "be"}
LABEL = {0.0: "FTCS", 0.5: "CN", 1.0: "BE"}
COLOR = {0.0: "tab:red", 0.5: "tab:blue", 1.0: "tab:green"}


def amp_ftcs(r):
    return 1.0 - 4.0 * r * S2_MAX


def amp_cn(r):
    return (1.0 - 2.0 * r * S2_MAX) / (1.0 + 2.0 * r * S2_MAX)


def amp_be(r):
    return 1.0 / (1.0 + 4.0 * r * S2_MAX)


def run_track(theta, r, u0, n_steps, snap_at=None):
    """跑一个案例并逐步记录 max/min/能量 (E = h*sum u^2), 指定步存快照."""
    dt = r * h * h
    rec = {"theta": theta, "r": r, "dt": dt, "n": [], "t": [],
           "mx": [], "mn": [], "E": [], "snaps": {}}
    want = set(int(v) for v in (snap_at or []))

    def cb(n, t, u):
        rec["n"].append(n)
        rec["t"].append(t)
        rec["mx"].append(float(np.max(u)))
        rec["mn"].append(float(np.min(u)))
        rec["E"].append(float(h * np.dot(u, u)))
        if n in want:
            rec["snaps"][n] = np.array(u, copy=True)

    solve_ibvp(N, dt, u0, n_steps=int(n_steps), theta=theta, callback=cb)
    rec["maxabs"] = [max(abs(a), abs(b)) for a, b in zip(rec["mx"], rec["mn"])]
    return rec


def extremum_report(rec, u0):
    """新极值首次出现诊断: max(u^n) > max(u0)+tol 或 min(u^n) < min(u0)-tol."""
    tol = 1e-12 * max(1.0, float(np.max(np.abs(u0))))
    m0, n0 = float(np.max(u0)), float(np.min(u0))
    fmax = fmin = tmax = tmin = None
    for n, t, mx, mn in zip(rec["n"], rec["t"], rec["mx"], rec["mn"]):
        if fmax is None and mx > m0 + tol:
            fmax, tmax = n, t
        if fmin is None and mn < n0 - tol:
            fmin, tmin = n, t
    return dict(u0_max=m0, u0_min=n0, run_max=float(max(rec["mx"])),
                run_min=float(min(rec["mn"])), first_n_newmax=fmax,
                first_t_newmax=tmax, first_n_newmin=fmin,
                first_t_newmin=tmin,
                preserved=bool(fmax is None and fmin is None))


def alt_jump(u):
    """空间交替锯齿纹强度: max_i |u_{i+1} - u_i| (网格尺度振荡的量化)."""
    d = np.abs(np.diff(u))
    return float(np.max(d))


def main():
    setup_stdout(LOG)
    ensure_dirs()
    figs = os.path.join(os.path.dirname(RESULTS), "figures")
    remove_old(*[os.path.join(RESULTS, f) for f in (
        "e3_blowup_curves.csv", "e3_snapshots_blowup.csv",
        "e3_osc_snapshots.csv", "e3_extremum.csv",
        "e3_energy_pulse_r50.csv", "e3_summary.json")],
        *[os.path.join(figs, f) for f in (
            "e3_ftcs_blowup.png", "e3_cn_oscillation.png",
            "e3_extremum.png", "e3_energy.png")])
    print("=" * 78)
    print("E3 应力测试与极值原理诊断 (kappa=1, N=%d, h=1/%d)" % (N, N + 1))
    print("env: %s" % env_report())
    print("sin^2(theta_max/2) = %.16f" % S2_MAX)
    print("IC: 锯齿 (-1)^i;  尖脉冲 exp(-((x-0.5)/(%gh))^2)" % SIGMA_H)
    print("脉冲初始节点 max = %.6f; 精确解恒非负 (热方程正性)" % float(np.max(U_PULSE)))
    print("-" * 78)

    summary = {"env": env_report(), "N": N, "h": h, "s2_max": S2_MAX,
               "sigma_h": SIGMA_H, "checks": {}}
    checks = summary["checks"]

    # ================= 1. FTCS 爆炸 vs CN/BE 同设置 (r=0.51, 锯齿) =================
    print("[1] FTCS 爆炸演示: r=0.51, 锯齿 IC, 500 步 (E2 设置复用)")
    r_blow = 0.51
    snaps_blow = [0, 100, 200, 300, 400, 500]
    recF = run_track(0.0, r_blow, U_SAW, 500, snaps_blow)
    recC = run_track(0.5, r_blow, U_SAW, 500, snaps_blow)
    recB = run_track(1.0, r_blow, U_SAW, 500, snaps_blow)
    g_theory = abs(amp_ftcs(r_blow))
    n_arr = np.array(recF["n"][1:])
    E_arr = np.array(recF["E"][1:])
    tail = slice(len(n_arr) - 300, None)
    slope = float(np.polyfit(n_arr[tail], np.log10(E_arr[tail]), 1)[0])
    g_fit = float(10.0 ** (slope / 2.0))
    print("    理论 |G_N| = %.12f (E2: 1.038808870)" % g_theory)
    print("    拟合 |G|   = %.12f (末 300 步 log10 能量斜率/2)" % g_fit)
    print("    FTCS 能量: %.6e -> %.6e (放大 %.3e 倍); max|u|: 1 -> %.3e"
          % (recF["E"][0], recF["E"][-1], recF["E"][-1] / recF["E"][0],
             recF["maxabs"][-1]))
    ratiosC = [recC["E"][i] / recC["E"][i - 1] for i in range(1, len(recC["E"]))]
    max_ratioC = max(ratiosC)
    print("    CN   同设置: 能量 %.6e -> %.6e, 逐步能量比最大 %.15f (稳定)"
          % (recC["E"][0], recC["E"][-1], max_ratioC))
    print("    BE   同设置: 能量 %.6e -> %.6e (稳定)"
          % (recB["E"][0], recB["E"][-1]))
    checks["blowup_growth"] = bool(recF["E"][-1] / recF["E"][0] > 1e10)
    checks["blowup_rate_match"] = bool(abs(g_fit / g_theory - 1.0) < 1e-3)
    checks["cn_stable_same_setting"] = bool(max_ratioC <= 1.0 + 1e-12
                                            and recC["E"][-1] < recC["E"][0])
    checks["be_stable_same_setting"] = bool(recB["E"][-1] < recB["E"][0])
    print("    -> 爆炸/增长率/同设置稳定: %s / %s / %s"
          % tuple("PASS" if checks[k] else "FAIL" for k in
                  ("blowup_growth", "blowup_rate_match", "cn_stable_same_setting")))
    summary["blowup"] = {
        "r": r_blow, "steps": 500, "g_theory": g_theory, "g_fit": g_fit,
        "ftcs": {"E0": recF["E"][0], "E_final": recF["E"][-1],
                 "maxabs_final": recF["maxabs"][-1]},
        "cn": {"E0": recC["E"][0], "E_final": recC["E"][-1],
               "max_step_ratio": max_ratioC,
               "g_theory": abs(amp_cn(r_blow))},
        "be": {"E0": recB["E"][0], "E_final": recB["E"][-1],
               "g_theory": amp_be(r_blow)}}

    # 曲线 CSV (每 5 步)
    rows = []
    for i in range(0, len(recF["n"]), 5):
        rows.append((recF["n"][i], recF["t"][i], recF["maxabs"][i], recF["E"][i],
                     recC["maxabs"][i], recC["E"][i], recB["maxabs"][i],
                     recB["E"][i]))
    write_csv(os.path.join(RESULTS, "e3_blowup_curves.csv"),
              ["n", "t", "ftcs_maxabs", "ftcs_energy", "cn_maxabs",
               "cn_energy", "be_maxabs", "be_energy"], rows)
    # 快照 CSV
    rows = []
    for theta, rec in ((0.0, recF), (0.5, recC), (1.0, recB)):
        for n in snaps_blow:
            u = rec["snaps"][n]
            for xi, ui in zip(X, u):
                rows.append((NAME[theta], n, xi, ui))
    write_csv(os.path.join(RESULTS, "e3_snapshots_blowup.csv"),
              ["scheme", "n", "x", "u"], rows)

    # ================= 2. CN 振荡缺陷 (大 r) =================
    print("[2] CN 振荡缺陷: 尖脉冲 IC + 大 r; 对照 BE / FTCS (三格式)")
    osc_specs = [
        ("pulse_r5", 5.0, U_PULSE, "pulse", [0, 1, 2, 3, 5, 10, 20]),
        ("pulse_r50", 50.0, U_PULSE, "pulse", [0, 1, 2, 3, 5, 10, 20]),
        ("saw_r50", 50.0, U_SAW, "sawtooth", [0, 1, 2, 3, 5, 10, 20]),
    ]
    osc = {}
    snap_rows = []
    for tag, r, u0, icname, ns in osc_specs:
        recCN = run_track(0.5, r, u0, ns[-1], ns)
        recBE = run_track(1.0, r, u0, ns[-1], ns)
        recFT = run_track(0.0, r, u0, 3, [n for n in ns if n <= 3])
        u1_cn = recCN["snaps"][1]
        u1_be = recBE["snaps"][1]
        ft_div = recFT["maxabs"][2] / recFT["maxabs"][0]
        gF, gC, gB = amp_ftcs(r), amp_cn(r), amp_be(r)
        osc[tag] = dict(r=r, ic=icname, dt=r * h * h,
                        cn_min_u1=float(np.min(u1_cn)),
                        cn_max_u1=float(np.max(u1_cn)),
                        cn_altjump=alt_jump(u1_cn),
                        be_min_u1=float(np.min(u1_be)),
                        be_altjump=alt_jump(u1_be),
                        ftcs_g_theory=float(gF), ftcs_div_factor_2step=ft_div,
                        cn_g_theory=float(gC), be_g_theory=float(gB))
        print("    %s (dt=%.4e): FTCS |G_N|=%8.3f (2 步放大 %.1f 倍 -> 发散)"
              % (tag, r * h * h, abs(gF), ft_div))
        print("        CN  min(u^1)=%+.4e  交替锯齿纹 max|du|=%.4e"
              "  (理论 G_N=%.4f)"
              % (osc[tag]["cn_min_u1"], osc[tag]["cn_altjump"], gC))
        print("        BE  min(u^1)=%+.4e  交替锯齿纹 max|du|=%.4e"
              "  (理论 G_N=%.6f)"
              % (osc[tag]["be_min_u1"], osc[tag]["be_altjump"], gB))
        for theta, rec in ((0.0, recFT), (0.5, recCN), (1.0, recBE)):
            for n in ns:
                if n in rec["snaps"]:
                    u = rec["snaps"][n]
                    for xi, ui in zip(X, u):
                        snap_rows.append((tag, NAME[theta], n, xi, ui))
    write_csv(os.path.join(RESULTS, "e3_osc_snapshots.csv"),
              ["case", "scheme", "n", "x", "u"], snap_rows)
    checks["cn_osc_r5"] = bool(osc["pulse_r5"]["cn_min_u1"] < 0.0
                               and osc["pulse_r5"]["be_min_u1"] >= 0.0)
    checks["cn_osc_r50"] = bool(osc["pulse_r50"]["cn_min_u1"] < 0.0
                                and osc["pulse_r50"]["be_min_u1"] >= 0.0)
    checks["ftcs_diverges_r5_r50"] = bool(
        osc["pulse_r5"]["ftcs_div_factor_2step"] > 10.0
        and osc["pulse_r50"]["ftcs_div_factor_2step"] > 10.0)
    print("    -> CN 负值(r=5/r=50) & BE 非负 & FTCS 发散: %s / %s / %s"
          % tuple("PASS" if checks[k] else "FAIL" for k in
                  ("cn_osc_r5", "cn_osc_r50", "ftcs_diverges_r5_r50")))
    summary["oscillation"] = osc

    # ================= 3. 极值原理诊断 =================
    print("[3] 极值原理诊断: 逐步追踪离散 max/min, 新极值首次出现时刻表")
    ext_cases = [
        ("ftcs_r040_pulse", 0.0, 0.40, "pulse", U_PULSE, 400),
        ("ftcs_r051_pulse", 0.0, 0.51, "pulse", U_PULSE, 500),
        ("ftcs_r051_saw", 0.0, 0.51, "sawtooth", U_SAW, 500),
        ("cn_r051_saw", 0.5, 0.51, "sawtooth", U_SAW, 500),
        ("cn_r5_pulse", 0.5, 5.0, "pulse", U_PULSE, 20),
        ("cn_r5_saw", 0.5, 5.0, "sawtooth", U_SAW, 20),
        ("cn_r50_pulse", 0.5, 50.0, "pulse", U_PULSE, 20),
        ("cn_r50_saw", 0.5, 50.0, "sawtooth", U_SAW, 20),
        ("be_r051_saw", 1.0, 0.51, "sawtooth", U_SAW, 500),
        ("be_r5_pulse", 1.0, 5.0, "pulse", U_PULSE, 20),
        ("be_r5_saw", 1.0, 5.0, "sawtooth", U_SAW, 20),
        ("be_r50_pulse", 1.0, 50.0, "pulse", U_PULSE, 20),
    ]
    ext_recs = {}
    ext_rows = []
    for tag, theta, r, icname, u0, nsteps in ext_cases:
        rec = run_track(theta, r, u0, nsteps)
        ext_recs[tag] = rec
        rep = extremum_report(rec, u0)
        key = tag
        summary_key = key
        ext_rows.append((tag, NAME[theta], theta, r, icname, nsteps, rec["dt"],
                         rep["u0_max"], rep["u0_min"], rep["run_max"],
                         rep["run_min"], rep["first_n_newmax"],
                         rep["first_t_newmax"], rep["first_n_newmin"],
                         rep["first_t_newmin"],
                         "preserved" if rep["preserved"] else "VIOLATED"))
        print("    %-16s r=%-5g %-8s %4d 步: 新 max @n=%-4s 新 min @n=%-4s -> %s"
              % (tag, r, icname, nsteps,
                 "-" if rep["first_n_newmax"] is None else rep["first_n_newmax"],
                 "-" if rep["first_n_newmin"] is None else rep["first_n_newmin"],
                 "保持" if rep["preserved"] else "违反"))
    write_csv(os.path.join(RESULTS, "e3_extremum.csv"),
              ["case", "scheme", "theta", "r", "ic", "n_steps", "dt",
               "u0_max", "u0_min", "run_max", "run_min", "first_n_newmax",
               "first_t_newmax", "first_n_newmin", "first_t_newmin", "verdict"],
              ext_rows)
    summary["extremum"] = [dict(zip(
        ["case", "scheme", "theta", "r", "ic", "n_steps", "dt", "u0_max",
         "u0_min", "run_max", "run_min", "first_n_newmax", "first_t_newmax",
         "first_n_newmin", "first_t_newmin", "verdict"], row))
        for row in ext_rows]
    verdicts = {row[0]: row[-1] for row in ext_rows}
    checks["ftcs_r040_preserved"] = verdicts["ftcs_r040_pulse"] == "preserved"
    checks["ftcs_r051_violated"] = (verdicts["ftcs_r051_pulse"] == "VIOLATED"
                                    and verdicts["ftcs_r051_saw"] == "VIOLATED")
    checks["be_all_preserved"] = all(
        verdicts[k] == "preserved" for k in
        ("be_r051_saw", "be_r5_pulse", "be_r50_pulse"))
    print("    -> FTCS r<=1/2 保持 / r>1/2 违反 / BE 全程保持: %s / %s / %s"
          % tuple("PASS" if checks[k] else "FAIL" for k in
                  ("ftcs_r040_preserved", "ftcs_r051_violated",
                   "be_all_preserved")))

    # ================= 4. 能量视角 =================
    print("[4] 能量视角: E(t) = h * sum u_i^2")
    e0f, e0c = recF["E"][0], recC["E"][0]
    print("    r=0.51 锯齿:  FTCS %.6e -> %.6e (爆);  CN %.6e -> %.6e;  BE %.6e -> %.6e"
          % (recF["E"][0], recF["E"][-1], recC["E"][0], recC["E"][-1],
             recB["E"][0], recB["E"][-1]))
    recCN50 = ext_recs["cn_r50_pulse"]
    recBE50 = ext_recs["be_r50_pulse"]
    print("    r=50 脉冲:   CN 能量 %.6e -> %.6e, max|u| %.4f -> %.4f"
          " (高频模态 |G_N|=0.98: 20 步后仍剩 %.0f%%)"
          % (recCN50["E"][0], recCN50["E"][-1], recCN50["maxabs"][0],
             recCN50["maxabs"][-1],
             100.0 * recCN50["maxabs"][-1] / recCN50["maxabs"][0]))
    print("                BE 能量 %.6e -> %.6e, max|u| %.4f -> %.4f"
          " (高频模态 |G_N|=0.005: 立即阻尼)"
          % (recBE50["E"][0], recBE50["E"][-1], recBE50["maxabs"][0],
             recBE50["maxabs"][-1]))
    rows = [(n, t, e, ma, None, None, None, None)
            for n, t, e, ma in zip(recCN50["n"], recCN50["t"], recCN50["E"],
                                    recCN50["maxabs"])]
    rows = [(n, t, ec, mac, eb, mab) for (n, t, ec, mac, _, _, _, _), eb, mab
            in zip(rows, recBE50["E"], recBE50["maxabs"])]
    write_csv(os.path.join(RESULTS, "e3_energy_pulse_r50.csv"),
              ["n", "t", "cn_energy", "cn_maxabs", "be_energy", "be_maxabs"],
              rows)
    summary["energy"] = {
        "saw_r051": {"ftcs": [recF["E"][0], recF["E"][-1]],
                     "cn": [recC["E"][0], recC["E"][-1]],
                     "be": [recB["E"][0], recB["E"][-1]]},
        "pulse_r50": {"cn": {"E0": recCN50["E"][0], "E_final": recCN50["E"][-1],
                             "maxabs0": recCN50["maxabs"][0],
                             "maxabs_final": recCN50["maxabs"][-1]},
                      "be": {"E0": recBE50["E"][0], "E_final": recBE50["E"][-1],
                             "maxabs0": recBE50["maxabs"][0],
                             "maxabs_final": recBE50["maxabs"][-1]}}}

    # ================= 图 =================
    # ---- 图 1: FTCS 爆炸 vs CN ----
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2))
    cmap = plt.cm.viridis
    ax = axes[0]
    for k, n in enumerate(snaps_blow):
        ax.plot(X, recF["snaps"][n], color=cmap(k / (len(snaps_blow) - 1.0)),
                lw=1.0, label="n=%d" % n)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.axhline(0.0, color="k", lw=0.5, alpha=0.4)
    ax.set_xlabel("x")
    ax.set_ylabel("u (symlog)")
    ax.set_title("FTCS r=0.51, sawtooth IC: blow-up")
    ax.legend(fontsize=6, ncol=2)
    ax = axes[1]
    for k, n in enumerate(snaps_blow):
        ax.plot(X, recC["snaps"][n], color=cmap(k / (len(snaps_blow) - 1.0)),
                lw=1.0, label="n=%d" % n)
    ax.axhline(0.0, color="k", lw=0.5, alpha=0.4)
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    ax.set_title("CN r=0.51 (same setting): stable decay")
    ax.legend(fontsize=6, ncol=2)
    ax = axes[2]
    ax.semilogy(recF["n"], recF["maxabs"], "-", color=COLOR[0.0], lw=1.3,
                label="FTCS r=0.51")
    ax.semilogy(recF["n"], [g_theory ** n for n in recF["n"]], ":",
                color=COLOR[0.0], lw=1.2, label=r"theory $|G_N|^n$, |G|=1.0388")
    ax.semilogy(recC["n"], recC["maxabs"], "-", color=COLOR[0.5], lw=1.3,
                label="CN r=0.51")
    ax.semilogy(recB["n"], recB["maxabs"], "-", color=COLOR[1.0], lw=1.3,
                label="BE r=0.51")
    ax.axhline(1.0, color="k", lw=0.7, alpha=0.5)
    ax.set_xlabel("step n")
    ax.set_ylabel(r"max$_i$ |u$_i^n$|")
    ax.set_title("amplitude trajectory (N=64)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "e3_ftcs_blowup.png")

    # ---- 图 2: CN 振荡缺陷, 三格式对比 (脉冲 IC, r=5 / r=50) ----
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.2))
    for row, (tag, r) in enumerate((("pulse_r5", 5.0), ("pulse_r50", 50.0))):
        ns = [0, 1, 2, 3, 5, 10, 20]
        # FTCS (只跑得动前 3 步)
        ax = axes[row, 0]
        rec_ft = run_track(0.0, r, U_PULSE, 3, [0, 1, 2, 3])
        for k, n in enumerate([0, 1, 2, 3]):
            ax.plot(X, rec_ft["snaps"][n], color=cmap(k / 3.0), lw=1.0,
                    label="n=%d" % n)
        ax.set_yscale("symlog", linthresh=1.0)
        ax.axhline(0.0, color="k", lw=0.5, alpha=0.4)
        ax.set_title("FTCS r=%g: diverges ($|G_N|$=%.1f)" % (r, abs(amp_ftcs(r))))
        ax.legend(fontsize=6)
        # CN
        ax = axes[row, 1]
        rec_cn = run_track(0.5, r, U_PULSE, 20, ns)
        for k, n in enumerate(ns):
            ax.plot(X, rec_cn["snaps"][n], color=cmap(k / (len(ns) - 1.0)),
                    lw=1.0, label="n=%d" % n)
        ax.axhline(0.0, color="k", lw=0.5, alpha=0.4)
        ax.set_title("CN r=%g: spurious oscillation ($G_N$=%.3f)"
                     % (r, amp_cn(r)))
        ax.legend(fontsize=6)
        # BE
        ax = axes[row, 2]
        rec_be = run_track(1.0, r, U_PULSE, 20, ns)
        for k, n in enumerate(ns):
            ax.plot(X, rec_be["snaps"][n], color=cmap(k / (len(ns) - 1.0)),
                    lw=1.0, label="n=%d" % n)
        ax.axhline(0.0, color="k", lw=0.5, alpha=0.4)
        ax.set_title("BE r=%g: monotone, no oscillation" % r)
        ax.legend(fontsize=6)
    for ax in axes.flat:
        ax.set_xlabel("x")
    axes[0, 0].set_ylabel("u (symlog)")
    axes[1, 0].set_ylabel("u")
    fig.suptitle("E3: sharp pulse IC, large r — three schemes "
                 "(exact solution stays smooth and non-negative)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    savefig(fig, "e3_cn_oscillation.png")

    # ---- 图 3: 极值原理诊断 ----
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2))
    ax = axes[0]
    r40 = ext_recs["ftcs_r040_pulse"]
    r51 = ext_recs["ftcs_r051_pulse"]
    rep51 = extremum_report(r51, U_PULSE)
    ax.semilogy(r40["n"], r40["mx"], "-", color=COLOR[0.0], lw=1.3,
                label="FTCS r=0.4 max")
    ax.semilogy(r51["n"], r51["mx"], "--", color=COLOR[0.0], lw=1.3,
                label="FTCS r=0.51 max")
    ax.axhline(1.0, color="k", lw=0.8, alpha=0.6)
    ax.annotate("new extremum appears (n=%s)"
                % ("-" if rep51["first_n_newmax"] is None
                   else rep51["first_n_newmax"]),
                xy=(0.35, 0.15), xycoords="axes fraction", fontsize=8,
                color=COLOR[0.0])
    ax.set_xlabel("step n")
    ax.set_ylabel("discrete max")
    ax.set_title("FTCS pulse IC: r<=1/2 preserved, r>1/2 violated")
    ax.legend(fontsize=7)
    ax = axes[1]
    cnr5 = ext_recs["cn_r5_pulse"]
    ber5 = ext_recs["be_r5_pulse"]
    ax.plot(cnr5["n"], cnr5["mx"], "-", color=COLOR[0.5], lw=1.3,
            label="CN r=5 max")
    ax.plot(cnr5["n"], cnr5["mn"], "--", color=COLOR[0.5], lw=1.3,
            label="CN r=5 min")
    ax.plot(ber5["n"], ber5["mx"], "-", color=COLOR[1.0], lw=1.3,
            label="BE r=5 max")
    ax.plot(ber5["n"], ber5["mn"], "--", color=COLOR[1.0], lw=1.3,
            label="BE r=5 min")
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.6)
    ax.axhline(1.0, color="k", lw=0.8, alpha=0.3)
    ax.annotate("CN min < 0: violation\n(undershoot at n=1)",
                xy=(0.55, 0.12), xycoords="axes fraction", fontsize=8,
                color=COLOR[0.5])
    ax.set_xlabel("step n")
    ax.set_ylabel("discrete max / min")
    ax.set_title("pulse IC, r=5: CN violates, BE preserves")
    ax.legend(fontsize=7)
    ax = axes[2]
    ax.semilogy(recF["n"], recF["mx"], "-", color=COLOR[0.0], lw=1.3,
                label="FTCS r=0.51 max")
    ax.semilogy(recC["n"], recC["mx"], "-", color=COLOR[0.5], lw=1.3,
                label="CN r=0.51 max")
    ax.semilogy(recB["n"], recB["mx"], "-", color=COLOR[1.0], lw=1.3,
                label="BE r=0.51 max")
    ax.axhline(1.0, color="k", lw=0.8, alpha=0.6)
    ax.set_xlabel("step n")
    ax.set_ylabel("discrete max")
    ax.set_title("sawtooth IC, r=0.51: FTCS exceeds 1, CN/BE stay within")
    ax.legend(fontsize=7)
    fig.suptitle("E3: discrete maximum-principle diagnostics "
                 "(u0 range marked at 1 / 0)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    savefig(fig, "e3_extremum.png")

    # ---- 图 4: 能量视角 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    ax = axes[0]
    ax.semilogy(recF["t"], np.array(recF["E"]) / recF["E"][0], "-",
                color=COLOR[0.0], lw=1.4, label="FTCS r=0.51")
    ax.semilogy(recC["t"], np.array(recC["E"]) / recC["E"][0], "-",
                color=COLOR[0.5], lw=1.4, label="CN r=0.51")
    ax.semilogy(recB["t"], np.array(recB["E"]) / recB["E"][0], "-",
                color=COLOR[1.0], lw=1.4, label="BE r=0.51")
    ax.axhline(1.0, color="k", lw=0.7, alpha=0.5)
    ax.set_xlabel("t")
    ax.set_ylabel("E(t)/E(0)")
    ax.set_title("sawtooth IC, r=0.51: FTCS energy blows up")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.semilogy(recCN50["n"], np.array(recCN50["E"]) / recCN50["E"][0], "-",
                color=COLOR[0.5], lw=1.4, label="CN r=50: E/E0")
    ax.semilogy(recCN50["n"], np.array(recCN50["maxabs"]) / recCN50["maxabs"][0],
                "--", color=COLOR[0.5], lw=1.4, label="CN r=50: max|u|/max|u0|")
    ax.semilogy(recBE50["n"], np.array(recBE50["E"]) / recBE50["E"][0], "-",
                color=COLOR[1.0], lw=1.4, label="BE r=50: E/E0")
    ax.semilogy(recBE50["n"], np.array(recBE50["maxabs"]) / recBE50["maxabs"][0],
                "--", color=COLOR[1.0], lw=1.4, label="BE r=50: max|u|/max|u0|")
    ax.axhline(1.0, color="k", lw=0.7, alpha=0.5)
    ax.set_xlabel("step n")
    ax.set_title("pulse IC, r=50: CN energy decays, pattern persists")
    ax.legend(fontsize=7)
    fig.suptitle("E3: energy view, E(t) = h $\\sum_i u_i^2$", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    savefig(fig, "e3_energy.png")

    # ================= 收尾 =================
    all_pass = all(bool(v) for v in checks.values())
    summary["all_pass"] = bool(all_pass)
    write_json(os.path.join(RESULTS, "e3_summary.json"), summary)
    print("-" * 78)
    print("E3 验收: %s" % ("ALL PASS" if all_pass else "存在 FAIL"))
    for k, v in checks.items():
        print("    %-28s %s" % (k, "PASS" if v else "FAIL"))
    print("输出: results/e3_*.csv, results/e3_summary.json, "
          "figs/e3_ftcs_blowup.png, e3_cn_oscillation.png, "
          "e3_extremum.png, e3_energy.png")
    print("=" * 78)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
