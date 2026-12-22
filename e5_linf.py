# -*- coding: utf-8 -*-
"""E5 audit: L-infinity error at the rms-optimal configurations.

Reads results/e5_cost.csv (is_best=1 rows), re-runs the nine selected
configurations, and writes results/e5_linf.csv.
"""
import os
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_utils import RESULTS, write_csv
from solvers import solve_ibvp

T_END = 0.1
U0 = lambda x: np.sin(np.pi * x)
THETA = {"ftcs": 0.0, "cn": 0.5, "be": 1.0}


def exact(x, t):
    return np.exp(-np.pi ** 2 * t) * np.sin(np.pi * x)


def main():
    path = os.path.join(RESULTS, "e5_cost.csv")
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    best = [r for r in rows if r["is_best"] == "1"]
    out = []
    for r in best:
        N = int(r["N"]); m = int(r["m"]); theta = THETA[r["scheme"]]
        res = solve_ibvp(N, T_END / m, U0, n_steps=m, theta=theta)
        e = res["u"] - exact(res["x"], T_END)
        out.append((r["scheme"], r["target"], N, m,
                    float(np.sqrt(np.mean(e ** 2))),
                    float(np.max(np.abs(e))),
                    float(r["wall_median_s"])))
    write_csv(os.path.join(RESULTS, "e5_linf.csv"),
              ["scheme", "target", "N", "m", "rms", "linf", "wall_median_s"],
              out)
    for row in out:
        print("  %-4s %-6s N=%-4d m=%-5d rms=%.3e  L∞=%.3e"
              % (row[0], row[1], row[2], row[3], row[4], row[5]))


if __name__ == "__main__":
    main()
