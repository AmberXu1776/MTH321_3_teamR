# -*- coding: utf-8 -*-
"""e4_varcoef.py — E4: 变系数实验 (a(x) 传播算子 + 面平均 + 稳定界).

问题: u_t = d/dx( a(x) u_x ), 齐次 Dirichlet, T=0.1.
    主剖面 (平滑):  a(x) = 1 + 0.5 cos(2 pi x)   (a ∈ [0.5, 1.5])
    分层剖面:       a(x) = 2.0 (x<0.5), 0.5 (x>=0.5)  (系数间断, 比例 4:1)
    IC: 平滑剖面 sin(pi x); 分层剖面 sin(pi x) + 0.5 sin(2 pi x)
        (在间断处 x=0.5 取值 1 且梯度 -pi ≠ 0, 界面通量自 t=0 起活跃).
    网格对齐: 粗网格 N 全部取偶数 => 间断 x=0.5 恰落在节点 N/2 与 N/2+1
    之间的正中, 该面两节点值 (2.0, 0.5) 的调和平均 2*2*0.5/2.5 = 0.8
    恰为该胞的精确串联扩散系数; 算术平均 1.25 则偏差 56%.

无解析解 => CN 细网格参考解 (harmonic 面, N_ref = 2000,
    dt_ref = 8 h_ref^2, 时间误差 ~1e-9, 空间误差 ~1e-7 量级):
    - 参考解自身网格无关性: N ∈ {500, 1000, 2000} 两两比较
      (CubicSpline 插值到粗节点; 样条对 C^1 界面解的污染 ~1e-9, 见报告).
    - 粗网格 (N ∈ {16,32,64,128,256}, CN, dt = 0.1 h^2) vs 参考:
      harmonic vs arithmetic 面平均误差对比.
      预期: 平滑剖面两者均 O(h^2) 仅常数差;
            分层剖面 harmonic 显著优于 arithmetic (P2 椭圆框架结论复验).

退化校验 (锚点): a_eps(x) = 1 + eps cos(2 pi x), eps 阶梯 → 0:
    u_eps 应收敛到常系数 (kappa=1) 解, 收敛率 ~ O(eps);
    eps=0 时与 a=None 的常系数求解逐位一致 (退化恒等式).

变系数 FTCS 稳定界实测 (N=64, 锯齿 IC, 3000 步, 能量早停):
    扫描 r_eff = max(a) * dt / h^2, 定位实测临界值;
    理论对照: 充分条件 r_eff <= 1/2 (对角占优 => 极值原理),
    锐界 r_eff_crit = 2 max(a) / (|lambda_max| h^2) (稠密特征值精确计算);
    中性点探针: IC = lambda_max 特征向量, dt = 2/|lambda_max| 精确取
    到锐界 => 逐步能量比 = 1 (机器精度, E2-A 的变系数版).

输出: results/e4_ref_check.csv, e4_smooth_conv.csv, e4_jump_conv.csv,
      e4_degradation.csv, e4_ftcs_stabscan.csv, e4_summary.json,
      figs/e4_convergence.png, e4_degradation.png, e4_ftcs_scan.png.
"""
import os
import sys
import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_utils import (RESULTS, setup_stdout, ensure_dirs, remove_old,
                          write_csv, write_json, pair_orders, lsq_order,
                          order_gate, env_report, savefig)
from solvers import solve_ibvp, face_coefficients
import matplotlib.pyplot as plt

T = 0.1
R_REF_UNIT = 8.0        # 参考解 dt = 8 h^2 (r_eff w.r.t. a=1)
COARSE_NS = [16, 32, 64, 128, 256]
COARSE_DT_FAC = 0.1     # 粗网格 dt = 0.1 h^2
LOG = os.path.join(os.path.dirname(RESULTS), "raw_logs", "console_wave2.txt")


def a_smooth(x):
    return 1.0 + 0.5 * np.cos(2 * np.pi * np.asarray(x, dtype=float))


def a_jump(x):
    return np.where(np.asarray(x, dtype=float) < 0.5, 2.0, 0.5)


def u0_smooth(x):
    return np.sin(np.pi * x)


def u0_jump(x):
    return np.sin(np.pi * x) + 0.5 * np.sin(2 * np.pi * x)


PROFILES = {
    "smooth": dict(a=a_smooth, u0=u0_smooth, a_max=1.5),
    "jump": dict(a=a_jump, u0=u0_jump, a_max=2.0),
}


def rms(e):
    return float(np.sqrt(np.mean(e ** 2)))


def solve_ref(a_func, u0, N):
    h = 1.0 / (N + 1)
    dt = R_REF_UNIT * h * h
    return solve_ibvp(N, dt, u0, t_final=T, a_func=a_func,
                      face="harmonic", theta=0.5)


def ref_eval(res, xq):
    """把参考解 (含齐次 Dirichlet 边界节点) 三次样条插值到查询点."""
    xs = np.concatenate(([0.0], res["x"], [1.0]))
    us = np.concatenate(([0.0], res["u"], [0.0]))
    return CubicSpline(xs, us)(xq)


def coarse_run(a_func, u0, N, face):
    h = 1.0 / (N + 1)
    dt = COARSE_DT_FAC * h * h
    res = solve_ibvp(N, dt, u0, t_final=T, a_func=a_func, face=face,
                     theta=0.5)
    return res


class _Diverged(Exception):
    """FTCS 扫描能量早停 (E > 1e8 E0)."""


def dense_L(a_func, N):
    """面平均 (harmonic) 离散算子的稠密矩阵 (仅 N=64 诊断用)."""
    h = 1.0 / (N + 1)
    af = face_coefficients(a_func, N, kind="harmonic")
    L = np.zeros((N, N))
    for i in range(N):
        L[i, i] = -(af[i + 1] + af[i]) / (h * h)
        if i + 1 < N:
            L[i, i + 1] = af[i + 1] / (h * h)
            L[i + 1, i] = af[i + 1] / (h * h)
    return L, af


def main():
    setup_stdout(LOG)
    ensure_dirs()
    figs = os.path.join(os.path.dirname(RESULTS), "figures")
    remove_old(*[os.path.join(RESULTS, f) for f in (
        "e4_ref_check.csv", "e4_smooth_conv.csv", "e4_jump_conv.csv",
        "e4_degradation.csv", "e4_ftcs_stabscan.csv", "e4_summary.json")],
        *[os.path.join(figs, f) for f in (
            "e4_convergence.png", "e4_degradation.png", "e4_ftcs_scan.png")])
    print("=" * 78)
    print("E4 变系数实验 (u_t = (a u_x)_x, 齐次 Dirichlet, T=%g)" % T)
    print("env: %s" % env_report())
    print("剖面: smooth a=1+0.5cos(2pi x);  jump a=2.0/0.5 @x=0.5")
    print("粗网格 N=%s (偶数 => 间断位于两节点正中, 调和面系数精确)"
          % COARSE_NS)
    print("-" * 78)
    summary = {"env": env_report(), "T": T, "coarse_dt_fac": COARSE_DT_FAC,
               "ref": {"N": 2000, "dt_rule": "dt = 8 h^2"}, "checks": {}}
    checks = summary["checks"]

    # ================= 参考解 + 网格无关性 =================
    print("[0] CN 细网格参考解 (harmonic): N ∈ {500, 1000, 2000}")
    refs = {}
    ref_rows = []
    for pname, prof in PROFILES.items():
        for N in (500, 1000, 2000):
            refs[(pname, N)] = solve_ref(prof["a"], prof["u0"], N)
        for Nf, Nc in ((1000, 500), (2000, 1000)):
            rf, rc = refs[(pname, Nf)], refs[(pname, Nc)]
            e = ref_eval(rf, rc["x"]) - rc["u"]
            row = (pname, Nf, Nc, rms(e), float(np.max(np.abs(e))))
            ref_rows.append(row)
            print("    %-6s N=%4d vs N=%4d: rms=%9.3e  max=%9.3e" % row)
    write_csv(os.path.join(RESULTS, "e4_ref_check.csv"),
              ["profile", "N_fine", "N_coarse", "rms_diff", "max_diff"],
              ref_rows)
    summary["ref_check"] = [dict(zip(
        ["profile", "N_fine", "N_coarse", "rms_diff", "max_diff"], r))
        for r in ref_rows]

    # ================= 粗网格收敛 (harmonic vs arithmetic) =================
    conv_out = {}
    for pname in ("smooth", "jump"):
        prof = PROFILES[pname]
        ref = refs[(pname, 2000)]
        rows = []
        conv_out[pname] = {}
        for face in ("harmonic", "arithmetic"):
            hs, errs, errs_max, nss = [], [], [], []
            for N in COARSE_NS:
                res = coarse_run(prof["a"], prof["u0"], N, face)
                e = res["u"] - ref_eval(ref, res["x"])
                hs.append(res["h"])
                errs.append(rms(e))
                errs_max.append(float(np.max(np.abs(e))))
                nss.append(res["n_steps"])
                rows.append((face, N, res["h"], res["dt"], res["n_steps"],
                             errs[-1], errs_max[-1]))
            ps = pair_orders(hs, errs)
            lsq = lsq_order(hs, errs)
            conv_out[pname][face] = dict(N=COARSE_NS, h=hs, err=errs,
                                         err_max=errs_max, n_steps=nss,
                                         order_pair=ps, lsq_order=lsq)
            print("    %-6s %-10s: lsq=%.4f  pairs=%s"
                  % (pname, face, lsq,
                     " ".join("-" if v is None else "%.3f" % v for v in ps)))
        write_csv(os.path.join(RESULTS, "e4_%s_conv.csv" % pname),
                  ["face", "N", "h", "dt", "n_steps", "err_rms", "err_max"],
                  rows)
        # 面平均对比
        eh = conv_out[pname]["harmonic"]["err"]
        ea = conv_out[pname]["arithmetic"]["err"]
        ratios = [a / b for a, b in zip(ea, eh)]
        conv_out[pname]["err_ratio_arith_over_harm"] = ratios
        print("    %-6s err(arith)/err(harm) @ N=16..256: %s"
              % (pname, " ".join("%.2f" % v for v in ratios)))

    gate_smooth = order_gate(conv_out["smooth"]["harmonic"]["order_pair"],
                             conv_out["smooth"]["harmonic"]["lsq_order"], 2.0) \
        and order_gate(conv_out["smooth"]["arithmetic"]["order_pair"],
                       conv_out["smooth"]["arithmetic"]["lsq_order"], 2.0)
    gate_jump_h = order_gate(conv_out["jump"]["harmonic"]["order_pair"],
                             conv_out["jump"]["harmonic"]["lsq_order"], 2.0)
    gate_jump_better = all(r > 1.0 for r in
                           conv_out["jump"]["err_ratio_arith_over_harm"])
    checks["smooth_both_Oh2"] = bool(gate_smooth)
    checks["jump_harmonic_Oh2"] = bool(gate_jump_h)
    checks["jump_harmonic_better"] = bool(gate_jump_better)
    print("    -> 平滑双 O(h^2) / 分层 harmonic O(h^2) / harmonic 显著优: "
          "%s / %s / %s"
          % tuple("PASS" if checks[k] else "FAIL" for k in
                  ("smooth_both_Oh2", "jump_harmonic_Oh2",
                   "jump_harmonic_better")))
    summary["convergence"] = conv_out

    # 参考解自检: 二阶收敛族 u_N = u* + C h^2 =>
    #   diff(2000,1000) = 0.75 C h_1000^2, err(2000) ≈ diff/3 (Richardson)
    ref_gate = {}
    summary["ref_selfcheck"] = {}
    for pname in ("smooth", "jump"):
        d = [r for r in ref_rows if r[0] == pname and r[1] == 2000][0]
        e256 = min(conv_out[pname][f]["err"][-1] for f in
                   ("harmonic", "arithmetic"))
        est_ref = d[3] / 3.0
        ref_gate[pname] = bool(est_ref < 0.05 * e256)
        summary["ref_selfcheck"][pname] = dict(
            diff_2000_1000=d[3], est_ref_err=est_ref, coarse_err_N256=e256,
            ratio=est_ref / e256, pass_=bool(ref_gate[pname]))
        print("    %s 参考解自检: diff(2000,1000)=%9.3e, 估计 err(2000)≈diff/3"
              "=%9.3e = %.1f%% of N=256 粗误差 %9.3e => %s"
              % (pname, d[3], est_ref, 100.0 * est_ref / e256, e256,
                 "PASS" if ref_gate[pname] else "FAIL"))
    checks["ref_grid_independent"] = bool(ref_gate["smooth"]
                                          and ref_gate["jump"])

    # ================= 退化校验 =================
    print("[1] 退化校验: a_eps = 1 + eps cos(2 pi x) -> 常系数 (N=64, CN)")
    N_deg = 64
    h_deg = 1.0 / (N_deg + 1)
    dt_deg = COARSE_DT_FAC * h_deg * h_deg
    eps_list = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625,
                0.0078125, 0.0]
    u_deg = {}
    for eps in eps_list:
        if eps == 0.0:
            a_eps = None
        else:
            def a_eps(xx, e=eps):
                return 1.0 + e * np.cos(2 * np.pi * np.asarray(xx, dtype=float))
        u_deg[eps] = solve_ibvp(N_deg, dt_deg, u0_smooth, t_final=T,
                                a_func=a_eps, face="harmonic",
                                theta=0.5)["u"]
    u_none = solve_ibvp(N_deg, dt_deg, u0_smooth, t_final=T,
                        theta=0.5)["u"]
    exact = np.exp(-np.pi ** 2 * T) * np.sin(np.pi * np.arange(1, N_deg + 1)
                                             * h_deg)
    deg_rows = []
    errs_eps = []
    for eps in eps_list:
        e = rms(u_deg[eps] - u_deg[0.0])
        errs_eps.append(e)
        deg_rows.append((eps, e))
    ps = pair_orders(eps_list[:-1], errs_eps[:-1])
    lsq_eps = lsq_order(eps_list[:-1], errs_eps[:-1])
    tail_n = 4
    eps_tail = eps_list[:-1][-tail_n:]
    lsq_eps_tail = lsq_order(eps_tail, errs_eps[:-1][-tail_n:])
    anchor = rms(u_deg[0.0] - exact)
    degeneracy_bitwise = float(np.max(np.abs(u_deg[0.0] - u_none)))
    write_csv(os.path.join(RESULTS, "e4_degradation.csv"),
              ["eps", "err_rms_vs_eps0"], deg_rows)
    print("    eps 阶梯 -> 0: err(u_eps, u_0) = %s"
          % " ".join("%.3e" % v for v in errs_eps))
    print("    收敛率 (log-log lsq, eps>0 全阶梯) = %.4f; 渐近率 (最小 %d 级, "
          "eps<=%g) = %.4f (理论 1; 大 eps 处扰动非线性使全阶梯偏低)"
          % (lsq_eps, tail_n, eps_tail[0], lsq_eps_tail))
    print("    锚点: rms(u_0, 精确解 e^{-pi^2 t}sin(pi x)) = %.6e "
          "(E1 的 N=64 空间误差水平)" % anchor)
    print("    退化恒等式: max|u_{eps=0} - u_{a=None}| = %.3e (逐位一致)"
          % degeneracy_bitwise)
    checks["degradation_order1"] = bool(abs(lsq_eps_tail - 1.0) < 0.05)
    checks["degeneracy_exact"] = bool(degeneracy_bitwise == 0.0)
    print("    -> 渐近退化率 O(eps) / 恒等式: %s / %s"
          % tuple("PASS" if checks[k] else "FAIL" for k in
                  ("degradation_order1", "degeneracy_exact")))
    summary["degradation"] = dict(eps=eps_list, err_vs_eps0=errs_eps,
                                  order_pair=ps, lsq_order=lsq_eps,
                                  lsq_order_tail=lsq_eps_tail,
                                  tail_points=eps_tail,
                                  anchor_vs_exact=anchor,
                                  degeneracy_maxdiff=degeneracy_bitwise)

    # ================= 变系数 FTCS 稳定界扫描 =================
    print("[2] 变系数 FTCS 稳定界: N=64, 锯齿 IC, 3000 步 (能量早停)")
    N_sc = 64
    h_sc = 1.0 / (N_sc + 1)
    u_saw = np.array([(-1.0) ** i for i in range(1, N_sc + 1)])
    ladder = [0.45, 0.48, 0.49, 0.495, 0.498, 0.50, 0.502, 0.505, 0.51,
              0.515, 0.52, 0.55, 0.60]
    scan_out = {}
    scan_rows = []
    for pname in ("smooth", "jump"):
        prof = PROFILES[pname]
        L, af = dense_L(prof["a"], N_sc)
        w, v = np.linalg.eigh(L)
        lam_max = float(w[0])                    # 最负特征值
        v_worst = v[:, 0]
        a_max = prof["a_max"]
        r_crit = 2.0 * a_max / (abs(lam_max) * h_sc * h_sc)
        E0 = h_sc * np.dot(u_saw, u_saw)
        print("    %-6s: a_max=%g, |lambda_max|h^2=%.9f, "
              "锐界 r_eff_crit=%.9f (充分条件 0.5 保守 %+.2f%%)"
              % (pname, a_max, abs(lam_max) * h_sc * h_sc, r_crit,
                 100.0 * (r_crit - 0.5) / 0.5))
        # 扫描阶梯 = 均匀阶梯 + 谱界邻域细化点 (定位实测临界 vs 锐界)
        lad = sorted(set(ladder + [round(r_crit - 0.0015, 9),
                                   round(r_crit - 0.0007, 9),
                                   round(r_crit + 0.0007, 9),
                                   round(r_crit + 0.0015, 9)]))
        rows_p = []
        results = {}
        for r_eff in lad:
            dt = r_eff * h_sc * h_sc / a_max
            state = {"E": None}

            def cb(n, t, u, E0=E0, state=state):
                state["E"] = h_sc * np.dot(u, u)
                if state["E"] > 1e8 * E0:
                    raise _Diverged()

            verdict = "stable"
            steps_run = 3000
            try:
                solve_ibvp(N_sc, dt, u_saw, n_steps=3000, theta=0.0,
                           a_func=prof["a"], face="harmonic", callback=cb)
                ratio = state["E"] / E0
                if ratio > 1.0:
                    verdict = "unstable"
            except _Diverged:
                ratio = float("inf")
                verdict = "unstable"
                steps_run = None
            results[r_eff] = (verdict, ratio)
            rows_p.append((pname, "scan", r_eff, dt, steps_run, ratio,
                           verdict))
            scan_rows.append(rows_p[-1])
        # 中性点探针: dt = 2/|lambda_max| 精确, IC = 最危险特征向量
        vw = v_worst / np.sqrt(np.dot(v_worst, v_worst))
        dt_neu = 2.0 / abs(lam_max)
        ratios_neu = []
        E_neu0 = [None]

        def cbn(n, t, u):
            if n == 0:
                E_neu0[0] = h_sc * np.dot(u, u)
            else:
                ratios_neu.append(h_sc * np.dot(u, u) / E_neu0[0])

        solve_ibvp(N_sc, dt_neu, vw, n_steps=500, theta=0.0,
                   a_func=prof["a"], face="harmonic", callback=cbn)
        dev = float(np.max(np.abs(np.array(ratios_neu) - 1.0)))
        r_neu = a_max * dt_neu / (h_sc * h_sc)
        rows_p.append((pname, "neutral", r_neu, dt_neu, 500, 1.0,
                       "neutral"))
        scan_rows.append(rows_p[-1])
        # bracket
        stable_rs = [r for r in lad if results[r][0] == "stable"]
        unstable_rs = [r for r in lad if results[r][0] == "unstable"]
        br = (max(stable_rs) if stable_rs else None,
              min(unstable_rs) if unstable_rs else None)
        scan_out[pname] = dict(a_max=a_max, lam_max=lam_max,
                               lam_max_h2=abs(lam_max) * h_sc * h_sc,
                               r_eff_crit_sharp=r_crit, ladder_used=lad,
                               verdicts={str(k): v[0] for k, v in
                                         results.items()},
                               ratios={str(k): v[1] for k, v in
                                       results.items()},
                               bracket=br,
                               bracket_width=(br[1] - br[0])
                               if br[0] is not None and br[1] is not None
                               else None,
                               conservatism_gap=r_crit - 0.5,
                               neutral_probe=dict(
                                   r_eff=r_neu, steps=500,
                                   max_abs_ratio_minus_1=dev))
        print("    %-6s 实测临界区间: (%s, %s) [宽 %.4f, 含锐界 %s]  "
              "中性点 |ratio-1| = %.3e"
              % (pname,
                 "-" if br[0] is None else "%.4f" % br[0],
                 "-" if br[1] is None else "%.4f" % br[1],
                 br[1] - br[0] if br[0] is not None else float("nan"),
                 "是" if (br[0] is not None and br[1] is not None
                          and br[0] <= r_crit <= br[1]) else "否", dev))
        # gate: 实测区间含精确谱界 (宽度 <= 0.005), 且 0.5 附近及以下稳定
        # (充分条件 0.5 是保守界: smooth 剖面谱界 0.531 高出 6%)
        ok_br = (br[0] is not None and br[1] is not None
                 and br[0] <= r_crit <= br[1]
                 and (br[1] - br[0]) <= 0.005
                 and br[0] >= 0.495)
        checks["scan_bracket_%s" % pname] = bool(ok_br)
        checks["neutral_%s" % pname] = bool(dev < 1e-10)
        print("    -> 区间含锐界(宽<=0.005) / 中性点机器精度: %s / %s"
              % ("PASS" if checks["scan_bracket_%s" % pname] else "FAIL",
                 "PASS" if checks["neutral_%s" % pname] else "FAIL"))
    write_csv(os.path.join(RESULTS, "e4_ftcs_stabscan.csv"),
              ["profile", "case", "r_eff", "dt", "steps_run",
               "energy_ratio_final", "verdict"], scan_rows)
    summary["ftcs_scan"] = scan_out

    # ================= 图 =================
    # ---- 收敛图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, pname, ttl in zip(axes, ("smooth", "jump"),
                              ("smooth profile a=1+0.5cos(2$\\pi$x)",
                               "layered profile a=2/0.5 @ x=0.5")):
        for face, color, mk in (("harmonic", "tab:blue", "o"),
                                ("arithmetic", "tab:orange", "s")):
            v = conv_out[pname][face]
            ax.loglog(v["h"], v["err"], "-o" if mk == "o" else "-s",
                      color=color, ms=5, lw=1.3,
                      label="%s (lsq p=%.3f)" % (face, v["lsq_order"]))
        h0, e0 = conv_out[pname]["harmonic"]["h"][0], \
            conv_out[pname]["harmonic"]["err"][0]
        ax.loglog(conv_out[pname]["harmonic"]["h"],
                  [e0 * (x / h0) ** 2 for x in v["h"]], "k:", lw=1.2,
                  label="slope 2")
        ax.set_xlabel("h")
        ax.set_ylabel("RMS error vs N=2000 CN reference")
        ax.set_title(ttl)
        ax.legend(fontsize=8)
    fig.suptitle("E4: variable-coefficient convergence, harmonic vs "
                 "arithmetic face means (CN, dt=0.1$h^2$)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    savefig(fig, "e4_convergence.png")

    # ---- 退化图 ----
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    eps_arr = np.array(eps_list[1:])
    err_arr = np.array(errs_eps[1:])
    ax.loglog(eps_arr, err_arr, "o-", color="tab:purple", ms=5, lw=1.3,
              label="rms(u$_\\epsilon$, u$_0$)")
    e0v = err_arr[0]
    ax.loglog(eps_arr, [e0v * x for x in eps_arr], "k:", lw=1.2,
              label="slope 1")
    ax.axhline(anchor, color="tab:gray", ls="--", lw=1.0,
               label="anchor: rms(u$_0$, exact)=%.2e" % anchor)
    ax.annotate("eps=0: identical to constant-coefficient solve\n"
                "(max diff = %.1e, degeneracy exact)"
                % degeneracy_bitwise, xy=(0.30, 0.12),
                xycoords="axes fraction", fontsize=8)
    ax.set_xlabel("eps  (a = 1 + $\\epsilon$ cos 2$\\pi$x)")
    ax.set_ylabel("rms(u$_\\epsilon$ - u$_{\\epsilon=0}$)")
    ax.set_title("E4: degradation to the constant-coefficient solution "
                 "(N=64, lsq p=%.3f)" % lsq_eps)
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "e4_degradation.png")

    # ---- FTCS 扫描图 ----
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    colors = {"smooth": "tab:red", "jump": "tab:purple"}
    for pname in ("smooth", "jump"):
        v = scan_out[pname]
        rs = list(v["ladder_used"])
        ys = []
        for r in rs:
            ratio = v["ratios"][str(r)]
            if ratio == float("inf") or ratio > 1e8:
                ys.append(8.0)   # 画在 1e8 顶部, 截断
            else:
                ys.append(np.log10(max(ratio, 1e-8)))
        ys = np.array(ys)
        ax.plot(rs, ys, "-o", color=colors[pname], ms=5, lw=1.3,
                label="%s (scan)" % pname)
        ax.axvline(v["r_eff_crit_sharp"], color=colors[pname], ls=":",
                   lw=1.4, label="%s sharp bound %.6f"
                   % (pname, v["r_eff_crit_sharp"]))
    ax.axvline(0.5, color="k", ls="--", lw=1.4,
               label="sufficient bound 0.5")
    ax.axhline(0.0, color="k", lw=0.7, alpha=0.5)
    ax.set_xlabel(r"$r_{\rm eff}$ = $\max(a)\,\Delta t / h^2$")
    ax.set_ylabel("log10 ( E_final / E_0 )")
    ax.set_title("E4: variable-coefficient FTCS stability scan "
                 "(N=64, sawtooth, 3000 steps, clipped at 1e8)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "e4_ftcs_scan.png")

    # ================= 收尾 =================
    all_pass = all(bool(v) for v in checks.values())
    summary["all_pass"] = bool(all_pass)
    write_json(os.path.join(RESULTS, "e4_summary.json"), summary)
    print("-" * 78)
    print("E4 验收: %s" % ("ALL PASS" if all_pass else "存在 FAIL"))
    for k, v in checks.items():
        print("    %-28s %s" % (k, "PASS" if v else "FAIL"))
    print("输出: results/e4_*.csv, results/e4_summary.json, "
          "figs/e4_convergence.png, e4_degradation.png, e4_ftcs_scan.png")
    print("=" * 78)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
