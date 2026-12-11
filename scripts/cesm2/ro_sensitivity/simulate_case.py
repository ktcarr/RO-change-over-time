"""
Fit and simulate the RO for one case of the sensitivity tests, and save
everything the diagnostics need, so they can change without rerunning the
simulations. The cases, the steps and the output files are described in
src/ro_cases.py (CASES, run_case). Always runs the case, replacing its saved
results; to run it only if needed, call src.ro_cases.ensure_case.

Usage (from scripts/cesm2, with DATA_FP, SAVE_FP and CACHE_FP set):
    python ro_sensitivity/simulate_case.py <tag>
"""

import sys

import src.ro_cases

if __name__ == "__main__":

    ## this job's case, from the command line
    src.ro_cases.run_case(sys.argv[1])
