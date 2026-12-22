# -*- coding: utf-8 -*-
"""run_all.py -- one-command reproduction for the MTH321 P3 report.

Runs E0--E5, the L-infinity extension, then all report-figure scripts. All
outputs are created under data_package/ (the package itself is code-only).

Usage:
    python code/run_all.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data_package")

SCRIPTS = [
    "e0_validation.py",
    "e1_convergence.py",
    "e2_stability.py",
    "e3_stress.py",
    "e4_varcoef.py",
    "e5_cost.py",
    "e5_linf.py",
    "linf_extension.py",
]
FIGURE_SCRIPTS = [
    "make_missing_figs.py",
    "replot_linf.py",
    "figures_nature.py",
]


def run_script(name, failures):
    path = os.path.join(HERE, name)
    if not os.path.isfile(path):
        failures.append((name, "missing"))
        return
    print("=== %s ===" % name, flush=True)
    rc = subprocess.call([sys.executable, path])
    if rc != 0:
        failures.append((name, "exit %d" % rc))


def main():
    for sub in ("results", "figures", "raw_logs"):
        os.makedirs(os.path.join(DATA, sub), exist_ok=True)

    failures = []
    for name in SCRIPTS:
        run_script(name, failures)
    for name in FIGURE_SCRIPTS:
        run_script(name, failures)

    if failures:
        for name, why in failures:
            print("FAILED: %s (%s)" % (name, why))
        sys.exit(1)

    print("run_all: ALL DONE")


if __name__ == "__main__":
    main()
