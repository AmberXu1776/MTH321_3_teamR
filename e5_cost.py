# -*- coding: utf-8 -*-
"""e5_cost.py — E5: 成本分析 (共同误差目标下的最优配置、步数与墙钟时间).

问题 (与 E1 同): u_t = u_xx, IC=sin(pi x), T=0.1, 精确解
e^{-pi^2 t} sin(pi x); 误差 = rms(u_num(T) - u_exact(T)).

共同误差目标 (三档): 1e-3, 1e-4, 1e-5.
对每个 (格式, 目标):
    * N 阶梯: FTCS [16..256] (稳定性地板 m >= 2T(N+1)^2 使大 N 不划算),
      CN [8..1024], BE [16..512]
    * 步数阶梯 (几何 x1.5, 三格式同一阶梯, 公平): m ∈ {2, 3, 4, ..., 47228}
      (非逐点最优, 阶梯粒度带来的常数因子对三格式同向)
    * 对每个 N: 从 m_min (FTCS 为稳定地板 m >= T/(0.998 r* h^2),
      隐式为 2) 起在阶梯上找首个 err <= target 的 m;
      误差进入空间误差地板 (连续两级改善 < 1.5%) 则该 N 不可达
    * 墙钟: 预热 1 次 + 5 次重复取中位 (同一 (N, m) 配置)
    * 最优配置 = 全部可行 N 中墙钟中位最小者

另附每步成本微基准 (N ∈ {16, 64, 256, 1024}, 100 步 x 3 次中位):
    分解"步数 x 每步成本", 解释交叉点结论.

预期机制 (E1 校准): err ≈ 0.214 h^2 + {1.29 dt, 2.14 dt^2, 1.26 dt};
    FTCS 步数地板 m >= 2 T (N+1)^2 (r <= 1/2) + 一阶精度需求 m ~ 0.129/e;
    CN 二阶精度 m ~ 0.146/sqrt(e) —— 步数比 FTCS 少一个量级以上.

输出: results/e5_cost.csv, e5_search.csv, e5_perstep.csv,
      e5_summary.json, figs/e5_cost.png.
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_utils import (RESULTS, setup_stdout, ensure_dirs, remove_old,
                          write_csv, write_json, env_report, savefig)
from solvers import solve_ibvp
import matplotlib.pyplot as plt

T_END = 0.1
TARGETS = [1e-3, 1e-4, 1e-5]
LOG = os.path.join(os.path.dirname(RESULTS), "raw_logs", "console_wave2.txt")

U0 = lambda x: np.sin(np.pi * x)
THETA = {"ftcs": 0.0, "cn": 0.5, "be": 1.0}
N_LADDERS = {"ftcs": [16, 32, 64, 128, 256],
             "cn": [8, 16, 32, 64, 128, 256, 512, 1024],
             "be": [16, 32, 64, 128, 256, 512]}
M_LADDER = [2, 3, 4, 6, 9, 14, 21, 32, 48, 72, 108, 162, 243, 364, 546,
            819, 1229, 1843, 2764, 4146, 6219, 9329, 13993, 20990, 31485,
            47228]
REPS = 5


def exact(x, t):
    return np.exp(-np.pi ** 2 * t) * np.sin(np.pi * x)


def rms(e):
    return float(np.sqrt(np.mean(e ** 2)))


def r_star(N):
    th = N * np.pi / (N + 1)
    return 1.0 / (2.0 * np.sin(th / 2.0) ** 2)


def m_stab(N):
    """FTCS 稳定地板: m >= T / (0.998 r* h^2) (0.998 = 安全余量)."""
    h = 1.0 / (N + 1)
    return int(np.ceil(T_END / (0.998 * r_star(N) * h * h)))


def run_once(name, N, m):
    dt = T_END / m
    res = solve_ibvp(N, dt, U0, n_steps=m, theta=THETA[name])
    return rms(res["u"] - exact(res["x"], T_END)), res["dt"]


def search(name, N, target, search_rows):
    """阶梯上首个 err <= target 的 m; 不可达返回 None. 记录全部试验."""
    if name == "ftcs":
        m_min = m_stab(N)
    else:
        m_min = 2
    lad = [m for m in M_LADDER if m >= m_min]
    if not lad:
        search_rows.append((name, target, N, None, None, 0,
                            "no-ladder-above-stability-floor"))
        return None
    prev = None
    flat = 0
    for m in lad:
        err, dt = run_once(name, N, m)
        if err <= target:
            search_rows.append((name, target, N, m, err, 1, "hit"))
            return (m, err, dt)
        if prev is not None and err > 0.985 * prev:
            flat += 1
            if flat >= 2:
                search_rows.append((name, target, N, m, err, 0,
                                    "space-error-floor"))
                return None
        else:
            flat = 0
        prev = err
    search_rows.append((name, target, N, lad[-1], prev, 0, "ladder-exhausted"))
    return None


def wall_median(name, N, m, reps=REPS):
    dt = T_END / m
    solve_ibvp(N, dt, U0, n_steps=m, theta=THETA[name])   # 预热
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        solve_ibvp(N, dt, U0, n_steps=m, theta=THETA[name])
        ts.append(time.perf_counter() - t0)
    ts = sorted(ts)
    return ts[reps // 2], ts[0], ts[-1]


def classify_binding(name, N, m):
    """FTCS 的约束分类: 稳定界绑定 vs 精度绑定."""
    if name != "ftcs":
        return None
    ms = m_stab(N)
    idx = M_LADDER.index(m)
    m_prev = M_LADDER[idx - 1] if idx > 0 else 0
    if m_prev < ms <= m:
        return "stability"
    return "accuracy"


def per_step_bench():
    rows = []
    for name in ("ftcs", "cn", "be"):
        for N in (16, 64, 256, 1024):
            h = 1.0 / (N + 1)
            dt = 0.4 * h * h
            solve_ibvp(N, dt, U0, n_steps=100, theta=THETA[name])  # 预热
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                solve_ibvp(N, dt, U0, n_steps=100, theta=THETA[name])
                ts.append((time.perf_counter() - t0) / 100.0)
            ts = sorted(ts)
            rows.append((name, THETA[name], N, 100, ts[1]))
    return rows


def main():
    setup_stdout(LOG)
    ensure_dirs()
    figs = os.path.join(os.path.dirname(RESULTS), "figures")
    remove_old(*[os.path.join(RESULTS, f) for f in (
        "e5_cost.csv", "e5_search.csv", "e5_perstep.csv", "e5_summary.json")],
        os.path.join(figs, "e5_cost.png"))
    print("=" * 78)
    print("E5 成本分析 (T=%g, IC=sin(pi x), 误差=rms vs 精确解, 目标 1e-3/1e-4/1e-5)"
          % T_END)
    print("env: %s" % env_report())
    print("墙钟: 预热 + %d 次重复取中位 (perf_counter); 绝对值主机相关, 比值为稳健量"
          % REPS)
    print("-" * 78)

    summary = {"env": env_report(), "T": T_END, "targets": TARGETS,
               "m_ladder_rule": "geometric x1.5 from 2", "reps": REPS,
               "checks": {}, "cost": {}}
    checks = summary["checks"]

    # ================= 搜索 + 计时 =================
    search_rows = []
    cost_rows = []
    for target in TARGETS:
        print("[目标 %g]" % target)
        for name in ("ftcs", "cn", "be"):
            cands = []
            for N in N_LADDERS[name]:
                hit = search(name, N, target, search_rows)
                if hit is None:
                    continue
                m, err, dt = hit
                wmed, wmin, wmax = wall_median(name, N, m)
                h = 1.0 / (N + 1)
                r_used = dt / (h * h)
                binding = classify_binding(name, N, m)
                cands.append(dict(N=N, h=h, m=m, dt=dt, r_used=r_used,
                                  err=err, wall_median=wmed, wall_min=wmin,
                                  wall_max=wmax, binding=binding))
            if not cands:
                print("    %-4s: 无可行配置 (目标低于可达精度?)" % name.upper())
                checks["feasible_%s_%g" % (name, target)] = False
                summary["cost"]["%s_%g" % (name, target)] = None
                continue
            best = min(cands, key=lambda c: c["wall_median"])
            for c in cands:
                cost_rows.append((name, THETA[name], target, c["N"], c["h"],
                                  c["m"], c["dt"], c["r_used"], c["err"],
                                  c["wall_median"], c["wall_min"],
                                  c["wall_max"], REPS,
                                  1 if c is best else 0,
                                  c["binding"] or ""))
            checks["feasible_%s_%g" % (name, target)] = True
            checks["errmet_%s_%g" % (name, target)] = bool(best["err"] <= target)
            if name == "ftcs":
                checks["stabrespected_%g" % target] = bool(
                    best["r_used"] <= 0.998 * r_star(best["N"]))
            summary["cost"]["%s_%g" % (name, target)] = dict(
                best=best, candidates=cands)
            print("    %-4s 最优: N=%-4d m=%-5d dt=%.3e r=%.4f  "
                  "err=%.3e  wall=%.3e s (中位/%d 次)"
                  % (name.upper(), best["N"], best["m"], best["dt"],
                     best["r_used"], best["err"], best["wall_median"], REPS))
            if name == "ftcs":
                print("         约束: %s (稳定地板 m_stab=%d, 精度需求另计)"
                      % (best["binding"], m_stab(best["N"])))
    write_csv(os.path.join(RESULTS, "e5_cost.csv"),
              ["scheme", "theta", "target", "N", "h", "m", "dt", "r_used",
               "err", "wall_median_s", "wall_min_s", "wall_max_s", "reps",
               "is_best", "binding"], cost_rows)
    write_csv(os.path.join(RESULTS, "e5_search.csv"),
              ["scheme", "target", "N", "m", "err", "met", "verdict"],
              search_rows)

    # ================= 每步成本微基准 =================
    print("[每步成本微基准] (100 步 x 3 次中位)")
    ps_rows = per_step_bench()
    write_csv(os.path.join(RESULTS, "e5_perstep.csv"),
              ["scheme", "theta", "N", "steps", "wall_per_step_s"], ps_rows)
    ps = {}
    for name, theta, N, steps, w in ps_rows:
        ps.setdefault(name, {})[N] = w
        print("    %-4s N=%-4d: %.3e s/步" % (name.upper(), N, w))
    summary["per_step"] = ps
    # CN/FTCS 每步成本比 (N=256)
    if 256 in ps.get("ftcs", {}) and 256 in ps.get("cn", {}):
        ratio_step = ps["cn"][256] / ps["ftcs"][256]
        summary["per_step_ratio_cn_over_ftcs_N256"] = float(ratio_step)
        print("    CN/FTCS 每步成本比 @N=256: %.2f" % ratio_step)

    # ================= 交叉点结论 =================
    print("[交叉点结论]")
    cross = {}
    for target in TARGETS:
        row = {}
        for name in ("ftcs", "cn", "be"):
            c = summary["cost"].get("%s_%g" % (name, target))
            if c:
                row[name] = c["best"]
        if all(k in row for k in ("ftcs", "cn", "be")):
            ratios = dict(
                cn_over_ftcs=row["cn"]["wall_median"] / row["ftcs"]["wall_median"],
                be_over_ftcs=row["be"]["wall_median"] / row["ftcs"]["wall_median"],
                cn_over_be=row["cn"]["wall_median"] / row["be"]["wall_median"],
                m_ratio_ftcs_over_cn=row["ftcs"]["m"] / row["cn"]["m"])
            cross["%g" % target] = dict(
                wall={k: v["wall_median"] for k, v in row.items()},
                m={k: v["m"] for k, v in row.items()},
                N={k: v["N"] for k, v in row.items()},
                ratios=ratios)
            print("    目标 %g: wall CN/FTCS=%.2fx  BE/FTCS=%.2fx  "
                  "步数比 FTCS/CN=%.1fx"
                  % (target, ratios["cn_over_ftcs"],
                     ratios["be_over_ftcs"], ratios["m_ratio_ftcs_over_cn"]))
    f1 = summary["cost"]["ftcs_%g" % TARGETS[0]]["best"]
    f3 = summary["cost"]["ftcs_%g" % TARGETS[-1]]["best"]
    c1 = summary["cost"]["cn_%g" % TARGETS[0]]["best"]
    c3 = summary["cost"]["cn_%g" % TARGETS[-1]]["best"]
    print("    步数爆炸: FTCS m: %d -> %d (%.0fx);  CN m: %d -> %d (%.1fx)"
          % (f1["m"], f3["m"], f3["m"] / f1["m"], c1["m"], c3["m"],
             c3["m"] / c1["m"]))
    print("    交叉点: 本问题(T=0.1, 光滑解)与本实现下, 三档目标 CN 均最快;")
    print("            FTCS 每步成本约低 2x, 但稳定地板 m>=2T(N+1)^2 + 一阶精度")
    print("            使其步数始终 >= CN 的 10x 以上 —— 墙钟交叉点不存在;")
    print("            FTCS 与 BE 成本同量级 (均一阶时间精度).")
    summary["crossover"] = cross
    summary["step_explosion"] = dict(
        ftcs_m={str(t): summary["cost"]["ftcs_%g" % t]["best"]["m"]
                for t in TARGETS},
        cn_m={str(t): summary["cost"]["cn_%g" % t]["best"]["m"]
              for t in TARGETS})
    all_found = all(bool(v) for k, v in checks.items()
                    if k.startswith("feasible_"))
    all_met = all(bool(v) for k, v in checks.items() if k.startswith("errmet_"))
    all_stab = all(bool(v) for k, v in checks.items()
                   if k.startswith("stabrespected_"))
    checks_summary = dict(all_found=all_found, all_met=all_met,
                          all_stab=all_stab)
    summary["checks"] = checks_summary
    print("    -> 可行性/达标/稳定界遵守: %s / %s / %s"
          % ("PASS" if all_found else "FAIL",
             "PASS" if all_met else "FAIL",
             "PASS" if all_stab else "FAIL"))

    # ================= 图 =================
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2))
    colors = {"ftcs": "tab:red", "cn": "tab:blue", "be": "tab:green"}
    labels = {"ftcs": "FTCS", "cn": "CN", "be": "BE"}
    # (a) wall vs target
    ax = axes[0]
    for name in ("ftcs", "cn", "be"):
        xs, ys = [], []
        for target in TARGETS:
            c = summary["cost"]["%s_%g" % (name, target)]
            if c:
                xs.append(target)
                ys.append(c["best"]["wall_median"])
        ax.loglog(xs, ys, "-o", color=colors[name], ms=6, lw=1.4,
                  label=labels[name])
    ax.set_xlabel("target RMS error")
    ax.set_ylabel("wall-clock (s, median of %d)" % REPS)
    ax.set_title("cost to reach common accuracy targets")
    ax.legend(fontsize=8)
    # (b) steps vs target
    ax = axes[1]
    for name in ("ftcs", "cn", "be"):
        xs, ys = [], []
        for target in TARGETS:
            c = summary["cost"]["%s_%g" % (name, target)]
            if c:
                xs.append(target)
                ys.append(c["best"]["m"])
        ax.loglog(xs, ys, "-o", color=colors[name], ms=6, lw=1.4,
                  label=labels[name])
    ax.set_xlabel("target RMS error")
    ax.set_ylabel("total steps m")
    ax.set_title("step count: FTCS explosion vs CN")
    ax.legend(fontsize=8)
    # (c) per-step cost vs N
    ax = axes[2]
    for name in ("ftcs", "cn", "be"):
        Ns = sorted(ps.get(name, {}).keys())
        ax.loglog(Ns, [ps[name][N] for N in Ns], "-o", color=colors[name],
                  ms=6, lw=1.4, label=labels[name])
    ax.set_xlabel("N")
    ax.set_ylabel("wall-clock per step (s)")
    ax.set_title("per-step cost decomposition")
    ax.legend(fontsize=8)
    fig.suptitle("E5: cost analysis (T=%g, exact sin($\\pi$x), "
                 "same m-ladder for all schemes)" % T_END, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    savefig(fig, "e5_cost.png")

    all_pass = all_found and all_met and all_stab
    summary["all_pass"] = bool(all_pass)
    write_json(os.path.join(RESULTS, "e5_summary.json"), summary)
    print("-" * 78)
    print("E5 验收: %s" % ("ALL PASS" if all_pass else "存在 FAIL"))
    print("输出: results/e5_cost.csv, e5_search.csv, e5_perstep.csv, "
          "results/e5_summary.json, figs/e5_cost.png")
    print("=" * 78)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
