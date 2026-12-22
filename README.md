Project 3 (Parabolic IBVP) - Team R
FTCS vs Crank-Nicolson for the One-Dimensional Heat Equation:
Verification, Stability, Physical Fidelity, and Cost

This repository contains the source code, verification controls, and data
generation pipeline for the Project 3 report. It is a code-only submission:
data_package/ is created when the code runs.

================================================================================

QUICK START (HOW TO RUN)
================================================================================

Run the command from the ROOT directory (the folder that contains code/ and
this readme.md), not from inside code/.

    python code/run_all.py

run_all.py runs E0-E5, the L-infinity extension, then rebuilds all 17 report
figures. Outputs are written to data_package/:

    data_package/results/     full-precision CSV/JSON outputs
    data_package/figures/     17 report figures (PNG, 300 dpi) + SVGs
    data_package/raw_logs/    console archives

The independent reference implementation is a separate check:

    python code/heat_equation_reference.py

================================================================================

1. ENVIRONMENT AND DEPENDENCIES
   ================================================================================

OS: Windows / macOS / Linux
Python: 3.7+ (tested on Python 3.7 and Python 3.13)
Libraries: numpy, scipy, matplotlib, Pillow

Install dependencies:

    pip install numpy scipy matplotlib Pillow

================================================================================

2. FOLDER STRUCTURE (SUBMITTED PACKAGE)
   ================================================================================

    readme.md                       <-- this file
    code/                           <-- all Python source code (flat)
      config.py                     <-- path management (code/, data_package/)
      common_utils.py               <-- CSV/JSON output, norms, order estimation
      solvers.py                    <-- FTCS and the theta-family, flux-form operator
      e0_validation.py              <-- E0 manufactured solutions + W1/W2 controls
      e1_convergence.py             <-- E1 separated space/time refinement
      e2_stability.py               <-- E2 FTCS spectral stability boundary
      e3_stress.py                  <-- E3 stress tests and extremum tracking
      e4_varcoef.py                 <-- E4 variable coefficients
      e5_cost.py                    <-- E5 matched-accuracy cost
      e5_linf.py                    <-- E5 L-infinity companion table
      linf_extension.py             <-- L-infinity E0/E1 companion CSVs and figures
      figures_nature.py             <-- 12 report figures (PNG + SVG, 300 dpi)
      make_missing_figs.py          <-- e4_linf, e5_landscape, amp_theory
      replot_linf.py                <-- e0_linf, e1_linf
      heat_equation_reference.py    <-- independent sparse reference + self-tests
      run_all.py                    <-- one-command reproduction

The submitted archive does not contain data_package/. After the first run the
code creates:

    data_package/
      results/
      figures/
      raw_logs/

================================================================================

3. CODE VERIFICATION AND DESIGN PRINCIPLES
   ================================================================================

- Team-owned logic: the theta-family update, flux-form face coefficients
  (harmonic/arithmetic), the boundary-load assembly, and all diagnostics are
  written by the team. Mesh geometry and PDE physics are kept separate.
- Trusted library interfaces: scipy.linalg.solve_banded is used for the
  tridiagonal direct solve in the implicit steps. The direct solve has no
  iterative tolerance; this is a property of the algorithm, not a missing
  convergence study.
- Independent check: heat_equation_reference.py solves the same problem with a
  separate sparse implementation and provides the spatial/temporal order checks.
- Negative controls: W1 (sign-flipped source) and W2 (lagged boundary loads)
  are supposed to fail. Their failure is part of the verification evidence.

================================================================================

4. REPRODUCIBILITY NOTES
   ================================================================================

- Full-precision numbers are written to data_package/results/*.csv and *.json;
  the report tables display rounded values only.
- All 17 report figures are rebuilt by run_all.py: figures_nature.py draws 12;
  make_missing_figs.py and replot_linf.py draw the other 5.
- E5 wall-clock constants are machine-dependent and are re-measured on every
  normal run. The report quotes the archived medians; the step-count ratios are
  the algorithmic quantities. Consequently, a code-only run can produce
  different `e5_cost.png` and `e5_landscape.png` from the
  report/PPT versions, whose wall-clock values come from the archived run.
  The optimal N/m, errors, step counts, and step-count ratios are unchanged.
- Expect several minutes for a full run: E0/E1 dominate, and linf_extension.py
  repeats those setups to build the L-infinity companions.
- The figures in data_package/figures/ include the 17 report figures (300 dpi
  PNG) and per-experiment diagnostic panels; the files are regenerated on each run.
