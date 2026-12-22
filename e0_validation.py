# -*- coding: utf-8 -*-
"""e0_validation.py — E0: 制造解验证 (MMS, 变系数 + 非零时变 Dirichlet 边界).

目的: 在进入收敛/稳定实验之前, 证明求解器框架的每一处装配都正确:
  * 变系数 a(x) 句柄 + harmonic / arithmetic 两种面平均
  * 非零时变边界按 θ 加权 (线性插值) 进右端
  * 源项装配 (θ 加权)
  * FTCS / BE / CN 三格式

制造解 (多项式):
    a(x)    = 1 + 0.5 cos(2πx)                     (光滑正系数, Wave 2 同款句柄)
    u(x,t)  = Q(t)·φ(x) + (1-x)·p(t) + x·q(t)
    φ(x)    = x²(1-x)²,  Q(t) = 1 + 0.5t + 0.25t²
    p(t)    = 0.2 + 0.4t - 0.15t²   (= u(0,t), 非零时变左边界)
    q(t)    = -0.1 + 0.35t + 0.2t²  (= u(1,t), 非零时变右边界)
    s(x,t)  = u_t - (a u_x)_x        (闭式解析, 代入右端)
    T       = 0.5

两个扫描:
  E0-a (空间/联合): N = 8..128, Δt = 0.3h² (FTCS 稳定约束内的联合加密),
        预期三格式 × 两面平均全部二阶 (FTCS: O(Δt)+O(h²) 且 Δt∝h²;
        BE: O(Δt)+O(h²); CN: O(Δt²)+O(h²)).
  E0-b (时间): 固定 N = 40, 各格式 Δt 阶梯; 用同网格小 Δt 参考解扣除
        空间误差 (与 E1 同法, 坑1/坑3 的绕法), 预期 FTCS O(Δt),
        BE O(Δt), CN O(Δt²). FTCS 阶梯受 r ≤ 1/2 限制只能取小 Δt.

负对照 (证明测试能抓错):
  W1 符号翻转源项 (CN): E0-a 设置下误差应 O(1) 不收敛.
  W2 荷载滞后 (CN, load_time_policy='lagged': 边界+源全部取 t^n):
        E0-b 设置下 CN 时间阶应从 2 塌到 ~1.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_utils import (RESULTS, setup_stdout, ensure_dirs, remove_old,
                          write_csv, write_json, pair_orders, lsq_order,
                          order_gate, env_report, savefig)
from solvers import solve_ibvp, selftest
import matplotlib.pyplot as plt

T_END = 0.5
SCHEMES = [("ftcs", 0.0), ("be", 1.0), ("cn", 0.5)]
FACES = ("harmonic", "arithmetic")

LOG = os.path.join(os.path.dirname(RESULTS), "raw_logs", "console_wave1.txt")
CSV_SPACE = os.path.join(RESULTS, "e0_space.csv")
CSV_TIME = os.path.join(RESULTS, "e0_time.csv")
CSV_WRONG = os.path.join(RESULTS, "e0_wrongload.csv")
JSON_SUM = os.path.join(RESULTS, "e0_summary.json")
FIG = os.path.join(RESULTS, "..", "figures", "e0_convergence.png")

# ---- MMS 定义 ----


def a_func(x):
    return 1.0 + 0.5 * np.cos(2 * np.pi * x)


def phi(x):
    return x ** 2 * (1 - x) ** 2


def phi1(x):
    return 2 * x - 6 * x ** 2 + 4 * x ** 3


def phi2(x):
    return 2 - 12 * x + 12 * x ** 2


def Q(t):
    return 1.0 + 0.5 * t + 0.25 * t * t


def Qp(t):
    return 0.5 + 0.5 * t


def p(t):
    return 0.2 + 0.4 * t - 0.15 * t * t


def pp(t):
    return 0.4 - 0.3 * t


def q(t):
    return -0.1 + 0.35 * t + 0.2 * t * t


def qp(t):
    return 0.35 + 0.4 * t


def u_man(x, t):
    return Q(t) * phi(x) + (1 - x) * p(t) + x * q(t)


def source(x, t):
    Qv, pv, qv = Q(t), p(t), q(t)
    ux = Qv * phi1(x) - pv + qv          # u_x
    ut = Qp(t) * phi(x) + (1 - x) * pp(t) + x * qp(t)  # u_t
    return ut - a_func(x) * Qv * phi2(x) + np.pi * np.sin(2 * np.pi * x) * ux


def gL(t):
    return p(t)


def gR(t):
    return q(t)


def u0(x):
    return u_man(x, 0.0)


def rms(e):
    return float(np.sqrt(np.mean(e ** 2)))


def run_case(N, dt, theta, face, **extra):
    return solve_ibvp(N, dt, u0, t_final=T_END, gL=gL, gR=gR,
                      a_func=a_func, source=source, theta=theta,
                      face=face, **extra)


def main():
    setup_stdout(LOG)
    ensure_dirs()
    remove_old(CSV_SPACE, CSV_TIME, CSV_WRONG, JSON_SUM,
               os.path.join(os.path.dirname(RESULTS), "figures", "e0_convergence.png"))
    print("=" * 78)
    print("E0 制造解验证 (MMS) — MTH321 P3 Wave 1")
    print("env: %s" % env_report())
    print("MMS: a(x)=1+0.5cos(2pi x); u=Q(t)x^2(1-x)^2+(1-x)p(t)+xq(t); T=%s" % T_END)
    print("     gL(t)=p(t)=%.3f+%.2ft-%.2ft^2, gR(t)=q(t)=%.2f+%.2ft+%.2ft^2"
          % (p(0), 0.4, 0.15, q(0), 0.35, 0.2))
    print("-" * 78)
    print("求解器自检:")
    ok_self = selftest()
    print("selftest: %s" % ("PASS" if ok_self else "FAIL"))
    print("-" * 78)

    summary = {"env": env_report(), "T": T_END,
               "mms": {"a": "1+0.5cos(2*pi*x)", "phi": "x^2(1-x)^2",
                       "Q": "1+0.5t+0.25t^2", "p": "0.2+0.4t-0.15t^2",
                       "q": "-0.1+0.35t+0.2t^2"}}
    all_pass = ok_self

    # ================= E0-a: 联合加密 (Δt = 0.3 h^2), 预期二阶 =================
    print("[E0-a] 空间扫描: N in {16,32,64,128,256}, dt = 0.3 h^2, "
          "预期全部 O(h^2) (FTCS/BE 联合二阶, CN 空间二阶). "
          "注: N=8 (h=1/9) 对 4 次多项式 MMS 为前渐近区 (O(h^4) 修正把首对"
          "阶抬高到 ~2.07), 故从 N=16 起测阶.")
    Ns = [16, 32, 64, 128, 256]
    rows_space = []
    space_data = {}
    for name, theta in SCHEMES:
        for face in FACES:
            errs, hs, dts = [], [], []
            for N in Ns:
                h = 1.0 / (N + 1)
                res = run_case(N, 0.3 * h * h, theta, face)
                e = rms(res["u"] - u_man(res["x"], T_END))
                errs.append(e)
                hs.append(res["h"])
                dts.append(res["dt"])
            ps = pair_orders(hs, errs)
            lsq = lsq_order(hs, errs)
            gate = order_gate(ps, lsq, 2.0)
            key = "%s/%s" % (name, face)
            space_data[key] = (hs, errs)
            summary.setdefault("space", {})[key] = {
                "Ns": Ns, "h": hs, "dt": dts, "errors": errs,
                "order_pair": ps, "lsq_order": lsq, "theory": 2.0,
                "pass": bool(gate)}
            all_pass = all_pass and gate
            for i, N in enumerate(Ns):
                rows_space.append(("space", name, theta, face, N, hs[i],
                                   dts[i], None, errs[i], ps[i]))
            print("  %-16s lsq=%.4f  pairs=%s  %s"
                  % (key, lsq,
                     " ".join("-" if v is None else "%.3f" % v for v in ps),
                     "PASS" if gate else "FAIL"))

    # ---- W1: 符号翻转源项 (CN, harmonic) — 负对照 ----
    print("[E0-a/W1] 负对照: CN 源项符号翻转 (wrong load) — 应显著不通过")
    src_flip = lambda x, t: -source(x, t)
    w1_errs, w1_rows = [], []
    for N in Ns:
        h = 1.0 / (N + 1)
        res = solve_ibvp(N, 0.3 * h * h, u0, t_final=T_END, gL=gL, gR=gR,
                         a_func=a_func, source=src_flip, theta=0.5,
                         face="harmonic")
        e = rms(res["u"] - u_man(res["x"], T_END))
        w1_errs.append(e)
        w1_rows.append(("W1_sign_flip", "cn", "harmonic", N, res["dt"],
                        res["n_steps"], e, None))
    w1_ratio = w1_errs[0] / max(w1_errs[-1], 1e-300)
    w1_fail = not (0.25 < w1_ratio < 4.0) or w1_errs[-1] > 1e-2
    summary["wrongload_W1_sign_flip"] = {
        "errors": w1_errs, "error_ratio_coarse_over_fine": w1_ratio,
        "expected": "O(1) 不收敛", "fail_as_designed": bool(w1_fail)}
    print("  errors: %s" % ["%.3e" % v for v in w1_errs])
    print("  误差不随加密下降 ( coarse/fine = %.3f ), 末级误差 %.3e — %s"
          % (w1_ratio, w1_errs[-1],
             "FAIL (负对照按预期触发)" if w1_fail else "意外通过(负对照失效!)"))

    # ================= E0-b: 时间阶 (N=40, 同网格小 Δt 参考) =================
    print("[E0-b] 时间扫描: N=40 固定, 同网格小 dt 参考解扣空间误差, "
          "预期 FTCS O(dt), BE O(dt), CN O(dt^2)")
    N_T = 40
    configs = [
        ("ftcs", 0.0, [4096, 8192, 16384, 32768, 65536], 4194304, 1.0),
        ("be", 1.0, [128, 256, 512, 1024, 2048], 131072, 1.0),
        ("cn", 0.5, [128, 256, 512, 1024, 2048], 32768, 2.0),
    ]
    rows_time = []
    time_data = {}
    for name, theta, ladder, m_ref, theory in configs:
        for face in FACES:
            ref = run_case(N_T, T_END / m_ref, theta, face)
            errs, dts = [], []
            for m in ladder:
                res = run_case(N_T, T_END / m, theta, face)
                e = rms(res["u"] - ref["u"])
                errs.append(e)
                dts.append(res["dt"])
            ps = pair_orders(dts, errs)
            lsq = lsq_order(dts, errs)
            gate = order_gate(ps, lsq, theory)
            key = "%s/%s" % (name, face)
            time_data[key] = (dts, errs, theory)
            summary.setdefault("time", {})[key] = {
                "N": N_T, "m_ladder": ladder, "m_ref": m_ref, "dt": dts,
                "errors": errs, "order_pair": ps, "lsq_order": lsq,
                "theory": theory, "pass": bool(gate)}
            all_pass = all_pass and gate
            for i, m in enumerate(ladder):
                rows_time.append(("time", name, theta, face, N_T, m, dts[i],
                                  ladder[i] and None or None, errs[i], ps[i]))
            print("  %-16s lsq=%.4f  pairs=%s  (theory %g)  %s"
                  % (key, lsq,
                     " ".join("-" if v is None else "%.3f" % v for v in ps),
                     theory, "PASS" if gate else "FAIL"))

    # ---- W2: 荷载滞后 (CN, harmonic) — 负对照 ----
    print("[E0-b/W2] 负对照: CN 荷载滞后 (边界+源取 t^n, wrong load) — 时间阶应塌到 ~1")
    ref_cn = run_case(N_T, T_END / 32768, 0.5, "harmonic")
    w2_errs, w2_dts, w2_rows = [], [], []
    for m in [128, 256, 512, 1024, 2048]:
        res = solve_ibvp(N_T, T_END / m, u0, t_final=T_END, gL=gL, gR=gR,
                         a_func=a_func, source=source, theta=0.5,
                         face="harmonic", load_time_policy="lagged")
        w2_errs.append(rms(res["u"] - ref_cn["u"]))
        w2_dts.append(res["dt"])
    w2_ps = pair_orders(w2_dts, w2_errs)
    w2_lsq = lsq_order(w2_dts, w2_errs)
    w2_collapsed = w2_lsq < 1.5  # 预期 ~1, 显著低于理论 2
    summary["wrongload_W2_lagged"] = {
        "dt": w2_dts, "errors": w2_errs, "order_pair": w2_ps,
        "lsq_order": w2_lsq, "theory": 2.0,
        "fail_as_designed": bool(w2_collapsed)}
    for i, m in enumerate([128, 256, 512, 1024, 2048]):
        w2_rows.append(("W2_lagged_load", "cn", "harmonic", N_T,
                        w2_dts[i], m, w2_errs[i], w2_ps[i]))
    print("  lsq=%.4f  pairs=%s (理论 2) — %s"
          % (w2_lsq,
             " ".join("-" if v is None else "%.3f" % v for v in w2_ps),
             "FAIL (负对照按预期触发: 阶塌到 ~1)" if w2_collapsed
             else "意外保持二阶(负对照失效!)"))

    # ---- 输出 CSV / JSON ----
    # n_steps = round(T/dt) 重放补齐
    def _nsteps(dt):
        return int(round(T_END / dt))
    write_csv(CSV_SPACE,
              ["scan", "scheme", "theta", "face", "N", "h", "dt",
               "n_steps", "error", "order_pair"],
              [("space", r[1], r[2], r[3], r[4], r[5], r[6], _nsteps(r[6]),
                r[8], r[9]) for r in rows_space])
    write_csv(CSV_TIME,
              ["scan", "scheme", "theta", "face", "N", "m", "dt",
               "n_steps", "error", "order_pair"],
              [("time", r[1], r[2], r[3], r[4], r[5], r[6], r[5],
                r[8], r[9]) for r in rows_time])
    write_csv(CSV_WRONG,
              ["variant", "scheme", "face", "N", "dt", "m", "error",
               "order_pair"],
              [r[:2] + (r[2], r[3], r[4], r[5], r[6], r[7]) for r in w1_rows] +
              w2_rows)
    summary["all_pass"] = bool(all_pass and w1_fail and w2_collapsed)
    write_json(JSON_SUM, summary)

    # ---- 图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    style = {"ftcs": dict(color="tab:red", marker="o"),
             "be": dict(color="tab:green", marker="s"),
             "cn": dict(color="tab:blue", marker="^")}
    ax = axes[0]
    for key, (hs, errs) in sorted(space_data.items()):
        name, face = key.split("/")
        ls = "-" if face == "harmonic" else "--"
        ax.loglog(hs, errs, ls, label=key,
                  color=style[name]["color"], marker=style[name]["marker"],
                  ms=4, lw=1.2)
    h0, e0 = space_data["cn/harmonic"][0][0], space_data["cn/harmonic"][1][0]
    ax.loglog(hs, [e0 * (v / h0) ** 2 for v in hs], "k:", lw=1.2,
              label="O(h^2) guide")
    ax.loglog(Ns and [1.0 / (n + 1) for n in Ns], w1_errs, "x-", color="purple",
              lw=1.2, label="CN wrong-load sign (FAIL)")
    ax.set_xlabel("h")
    ax.set_ylabel("RMS error at T=0.5")
    ax.set_title("E0-a combined refinement (dt = 0.3 h^2)")
    ax.legend(loc="lower right", ncol=2)

    ax = axes[1]
    for key, (dts, errs, theory) in sorted(time_data.items()):
        name, face = key.split("/")
        ls = "-" if face == "harmonic" else "--"
        ax.loglog(dts, errs, ls, label=key,
                  color=style[name]["color"], marker=style[name]["marker"],
                  ms=4, lw=1.2)
    dts, errs = time_data["be/harmonic"][0], time_data["be/harmonic"][1]
    ax.loglog(dts, [errs[0] * v / dts[0] for v in dts], "k:", lw=1.2,
              label="O(dt) guide")
    dts, errs = time_data["cn/harmonic"][0], time_data["cn/harmonic"][1]
    ax.loglog(dts, [errs[0] * (v / dts[0]) ** 2 for v in dts], "k-.", lw=1.2,
              label="O(dt^2) guide")
    ax.loglog(w2_dts, w2_errs, "x-", color="purple", lw=1.2,
              label="CN lagged load (FAIL)")
    ax.set_xlabel("dt")
    ax.set_ylabel("RMS error vs same-grid reference")
    ax.set_title("E0-b temporal refinement (N=40)")
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    savefig(fig, "e0_convergence.png")

    print("-" * 78)
    print("E0 结论: %s" % ("全部按理论阶收敛, 负对照均按预期失效 (测试有效)"
                           if summary["all_pass"] else "存在未达标的组合, 需检查!"))
    print("输出: %s | %s | %s | %s | %s"
          % (CSV_SPACE, CSV_TIME, CSV_WRONG, JSON_SUM,
             os.path.join(os.path.dirname(RESULTS), "figures", "e0_convergence.png")))
    print("=" * 78)
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
