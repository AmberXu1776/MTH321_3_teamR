# -*- coding: utf-8 -*-
"""e1_convergence.py — E1: 时空误差分离 (常系数 kappa=1).

问题: u_t = u_xx, 0<x<1, 齐次 Dirichlet, u(x,0)=sin(pi x)
      精确解: u(x,t) = e^{-pi^2 t} sin(pi x).
IC 恰为离散特征模态 v_1, 因此数值解全程保持单模态 —— 误差即
衰减因子的误差, 无高频污染, 是干净的阶数测量场.

E1-T 时间阶 (固定网格 N=64, 同网格小 Δt 参考解扣空间误差, 坑1 绕法):
  * FTCS: r 阶梯 [0.4, 0.2, 0.1, 0.05, 0.025] (全部 < 1/2 稳定), 参考
    r_ref = 0.025/256. 大 N 受 r<=1/2 限制只能取小 Δt, 故用 N=64 中等网格.
  * BE: m 阶梯 [16, 32, 64, 128, 256], 参考 m=32768.
  * CN: m 阶梯 [4, 8, 16, 32, 64, 128], 参考 m=4096.
  预期: FTCS O(Δt), BE O(Δt), CN O(Δt^2).

E1-S 空间阶 (固定极小 Δt, 误差对精确解, 预期各格式 O(h^2)):
  * CN:   N in {8,...,512}, Δt = 1e-5 (CN 时间误差 O(Δt^2) 微不足道)
  * BE:   N in {8,...,128}, Δt = 2e-7 (一阶时间项需压到空间误差以下)
  * FTCS: N in {8,...,128}, Δt = 2e-7 (同上, 且远低于稳定上限)
  Δt 的选取保证最细一级上时间误差 ~ 空间误差的 2% (量级核算见报告).

验收: 实测阶 (LSQ 斜率与逐对比值) 与理论偏差 < 0.05.

输出: results/e1_time_{ftcs,be,cn}.csv, results/e1_space_{ftcs,be,cn}.csv,
      results/e1_summary.json, figs/e1_time.png, figs/e1_space.png.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_utils import (RESULTS, setup_stdout, ensure_dirs, remove_old,
                          write_csv, write_json, pair_orders, lsq_order,
                          order_gate, env_report, savefig)
from solvers import solve_ibvp
import matplotlib.pyplot as plt

T_END = 0.1
N_T = 64  # 时间阶测试网格 (中等, FTCS 稳定允许的 Δt 范围够用)
LOG = os.path.join(os.path.dirname(RESULTS), "raw_logs", "console_wave1.txt")

U0 = lambda x: np.sin(np.pi * x)


def exact(x, t):
    return np.exp(-np.pi ** 2 * t) * np.sin(np.pi * x)


def rms(e):
    return float(np.sqrt(np.mean(e ** 2)))


def h_of(N):
    return 1.0 / (N + 1)


# ---------------------------------------------------------------- E1-T
def run_time_orders():
    print("[E1-T] 时间阶: N=%d 固定, 同网格小 dt 参考解扣空间误差" % N_T)
    h = h_of(N_T)
    out = {}
    # ---- FTCS: r 阶梯, 参考 r/256 ----
    r_ladder = [0.4, 0.2, 0.1, 0.05, 0.025]
    r_ref = 0.025 / 256.0
    print("  FTCS: r 阶梯 %s (均 < 1/2), 参考解 r_ref = r_min/256 (约 %.3e 步)"
          % (r_ladder, T_END / (r_ref * h * h)))
    ref = solve_ibvp(N_T, r_ref * h * h, U0, t_final=T_END, theta=0.0)
    dts, errs, nss, rs = [], [], [], []
    for r in r_ladder:
        res = solve_ibvp(N_T, r * h * h, U0, t_final=T_END, theta=0.0)
        dts.append(res["dt"])
        errs.append(rms(res["u"] - ref["u"]))
        nss.append(res["n_steps"])
        rs.append(res["dt"] / (h * h))
    ps = pair_orders(dts, errs)
    lsq = lsq_order(dts, errs)
    gate = order_gate(ps, lsq, 1.0)
    out["ftcs"] = dict(dt=dts, n_steps=nss, r_used=rs, errors=errs,
                       order_pair=ps, lsq_order=lsq, theory=1.0,
                       m_ref=ref["n_steps"], ref_r=r_ref, pass_=bool(gate))
    print("  FTCS: lsq=%.4f  pairs=%s  (theory 1)  %s"
          % (lsq, " ".join("-" if v is None else "%.3f" % v for v in ps),
             "PASS" if gate else "FAIL"))

    # ---- BE / CN: m 阶梯 ----
    for name, theta, ladder, m_ref, theory in [
            ("be", 1.0, [16, 32, 64, 128, 256], 32768, 1.0),
            ("cn", 0.5, [4, 8, 16, 32, 64, 128], 4096, 2.0)]:
        print("  %s: m 阶梯 %s, 参考解 m=%d" % (name.upper(), ladder, m_ref))
        ref = solve_ibvp(N_T, T_END / m_ref, U0, t_final=T_END, theta=theta)
        dts, errs, nss = [], [], []
        for m in ladder:
            res = solve_ibvp(N_T, T_END / m, U0, t_final=T_END, theta=theta)
            dts.append(res["dt"])
            errs.append(rms(res["u"] - ref["u"]))
            nss.append(res["n_steps"])
        ps = pair_orders(dts, errs)
        lsq = lsq_order(dts, errs)
        gate = order_gate(ps, lsq, theory)
        out[name] = dict(dt=dts, n_steps=nss, errors=errs, order_pair=ps,
                         lsq_order=lsq, theory=theory, m_ref=m_ref,
                         pass_=bool(gate))
        print("  %s: lsq=%.4f  pairs=%s  (theory %g)  %s"
              % (name.upper(), lsq,
                 " ".join("-" if v is None else "%.3f" % v for v in ps),
                 theory, "PASS" if gate else "FAIL"))
    return out


# ---------------------------------------------------------------- E1-S
def run_space_orders():
    print("[E1-S] 空间阶: 固定极小 dt, 误差对精确解, 预期各格式 O(h^2)")
    out = {}
    for name, theta, Ns, dt in [
            ("ftcs", 0.0, [8, 16, 32, 64, 128], 2e-7),
            ("be", 1.0, [8, 16, 32, 64, 128], 2e-7),
            ("cn", 0.5, [8, 16, 32, 64, 128, 256, 512], 1e-5)]:
        hs, errs, nss = [], [], []
        for N in Ns:
            res = solve_ibvp(N, dt, U0, t_final=T_END, theta=theta)
            hs.append(res["h"])
            errs.append(rms(res["u"] - exact(res["x"], T_END)))
            nss.append(res["n_steps"])
        ps = pair_orders(hs, errs)
        lsq = lsq_order(hs, errs)
        gate = order_gate(ps, lsq, 2.0)
        out[name] = dict(N=Ns, h=hs, dt=dt, n_steps=nss, errors=errs,
                         order_pair=ps, lsq_order=lsq, theory=2.0,
                         pass_=bool(gate))
        print("  %-4s (dt=%g): lsq=%.4f  pairs=%s  (theory 2)  %s"
              % (name.upper(), dt, lsq,
                 " ".join("-" if v is None else "%.3f" % v for v in ps),
                 "PASS" if gate else "FAIL"))
    return out


def main():
    setup_stdout(LOG)
    ensure_dirs()
    figs = os.path.join(os.path.dirname(RESULTS), "figures")
    remove_old(*[os.path.join(RESULTS, "e1_time_%s.csv" % s) for s in ("ftcs", "be", "cn")],
               *[os.path.join(RESULTS, "e1_space_%s.csv" % s) for s in ("ftcs", "be", "cn")],
               os.path.join(RESULTS, "e1_summary.json"),
               os.path.join(figs, "e1_time.png"), os.path.join(figs, "e1_space.png"))
    print("=" * 78)
    print("E1 时空误差分离 (kappa=1, IC=sin(pi x), 精确解 e^{-pi^2 t} sin(pi x))")
    print("env: %s | T = %s" % (env_report(), T_END))
    print("-" * 78)
    time_res = run_time_orders()
    print("-" * 78)
    space_res = run_space_orders()

    all_pass = all(v["pass_"] for v in time_res.values()) and \
        all(v["pass_"] for v in space_res.values())

    # ---- CSV ----
    for name in ("ftcs", "be", "cn"):
        v = time_res[name]
        write_csv(os.path.join(RESULTS, "e1_time_%s.csv" % name),
                  ["scheme", "theta", "N", "h", "dt", "n_steps", "r_used",
                   "error", "order_pair", "m_ref"],
                  [(name, 0.0 if name == "ftcs" else (1.0 if name == "be" else 0.5),
                    N_T, v and 1.0 / (N_T + 1), d, n,
                    (r if name == "ftcs" else None), e, p, v["m_ref"])
                   for d, n, r, e, p in zip(v["dt"], v["n_steps"],
                                            v.get("r_used", [None] * len(v["dt"])),
                                            v["errors"], v["order_pair"])])
        w = space_res[name]
        write_csv(os.path.join(RESULTS, "e1_space_%s.csv" % name),
                  ["scheme", "theta", "N", "h", "dt", "n_steps", "error",
                   "order_pair"],
                  [(name, 0.0 if name == "ftcs" else (1.0 if name == "be" else 0.5),
                    N, hh, w["dt"], n, e, p)
                   for N, hh, n, e, p in zip(w["N"], w["h"], w["n_steps"],
                                             w["errors"], w["order_pair"])])

    summary = {"env": env_report(), "T": T_END, "N_time_grid": N_T,
               "time": {k: {kk: vv for kk, vv in v.items() if kk != "pass_"}
                        for k, v in time_res.items()},
               "space": {k: {kk: vv for kk, vv in v.items() if kk != "pass_"}
                         for k, v in space_res.items()},
               "time_pass": {k: v["pass_"] for k, v in time_res.items()},
               "space_pass": {k: v["pass_"] for k, v in space_res.items()},
               "all_pass": bool(all_pass)}
    write_json(os.path.join(RESULTS, "e1_summary.json"), summary)

    # ---- 图 ----
    style = {"ftcs": dict(color="tab:red", marker="o"),
             "be": dict(color="tab:green", marker="s"),
             "cn": dict(color="tab:blue", marker="^")}
    names = ["ftcs", "be", "cn"]
    titles = ["FTCS (theta=0)", "backward Euler (theta=1)", "Crank-Nicolson (theta=0.5)"]

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), sharey=False)
    for ax, name, ttl in zip(axes, names, titles):
        v = time_res[name]
        ax.loglog(v["dt"], v["errors"], "-",
                  color=style[name]["color"], marker=style[name]["marker"], ms=5)
        pth = v["theory"]
        d0, e0 = v["dt"][0], v["errors"][0]
        ax.loglog(v["dt"], [e0 * (x / d0) ** pth for x in v["dt"]], "k:", lw=1.2,
                  label="slope %g" % pth)
        ax.annotate("p_fit = %.3f (theory %g)" % (v["lsq_order"], pth),
                    xy=(0.05, 0.08), xycoords="axes fraction", fontsize=8)
        ax.set_xlabel("dt")
        ax.set_title(ttl)
        ax.legend(loc="upper left")
    axes[0].set_ylabel("RMS error vs same-grid reference")
    fig.suptitle("E1-T temporal order (N=%d, T=%g, reference-subtracted)" % (N_T, T_END))
    fig.tight_layout()
    savefig(fig, "e1_time.png")

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), sharey=False)
    for ax, name, ttl in zip(axes, names, titles):
        v = space_res[name]
        ax.loglog(v["h"], v["errors"], "-",
                  color=style[name]["color"], marker=style[name]["marker"], ms=5)
        h0, e0 = v["h"][0], v["errors"][0]
        ax.loglog(v["h"], [e0 * (x / h0) ** 2 for x in v["h"]], "k:", lw=1.2,
                  label="slope 2")
        ax.annotate("p_fit = %.3f (dt = %g)" % (v["lsq_order"], v["dt"]),
                    xy=(0.05, 0.08), xycoords="axes fraction", fontsize=8)
        ax.set_xlabel("h")
        ax.set_title(ttl)
        ax.legend(loc="upper left")
    axes[0].set_ylabel("RMS error vs exact solution")
    fig.suptitle("E1-S spatial order (fixed tiny dt, T=%g)" % T_END)
    fig.tight_layout()
    savefig(fig, "e1_space.png")

    print("-" * 78)
    print("E1 验收 (|实测阶 - 理论| < 0.05): %s"
          % ("ALL PASS" if all_pass else "存在 FAIL, 需检查"))
    print("输出: results/e1_time_*.csv, results/e1_space_*.csv, "
          "results/e1_summary.json, figs/e1_time.png, figs/e1_space.png")
    print("=" * 78)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
