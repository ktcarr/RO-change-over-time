#!/bin/bash
## Draw all the figures of the Dec 2026 paper outline
## (dec-2026_paper-outline.tex in the ch3 Overleaf project), for one or more RO
## cases (#21).
##
## Usage (from any folder, on a Casper compute node):
##     bash make_figures.sh [--to-ch3] [case ...]
##   case: keys of CASES in src/ro_cases.py; ac1_alphaTc (the default case) if none are given
##   --to-ch3: also copy the PDFs to figs/dec2026/ in ch3 (~/ch3, or CH3_FP if
##       set). Commits nothing there. The outline's \rocase macro picks the case
##
## Outputs, in SAVE_FP/outline/:
##     shared/: figures without RO settings (cesm2-meanstate, variance-changes)
##     <case>/: ro-experiments, ro-seasonal, ro-other-terms, alpha-cloud,
##         alpha-cloud-all and sw-post2010 (PDF and PNG), and tables of their
##         numbers (.txt)
##
## Time: ~30 s for the shared figures and ~3 minutes per case, plus ~15 minutes
## for a case whose fits and simulations aren't saved yet.

## stop at the first error (also for unset variables), so that the figures copied
## to ch3 always come from a complete run
set -euo pipefail

## the figure scripts: shared ones (in fig_scripts/), and per case (in outline_figs/)
SHARED_FIGS=(cesm2-meanstate variance-changes)
CASE_FIGS=(ro-experiments ro-seasonal ro-other-terms alpha-cloud sw-post2010)

## split the arguments into the option and the cases
to_ch3=false
cases=()
for arg in "$@"; do
    case "$arg" in
        --to-ch3) to_ch3=true ;;
        -*) echo "unknown option: $arg" >&2; exit 1 ;;
        *) cases+=("$arg") ;;
    esac
done

## default case: the reference settings (#1)
if [ ${#cases[@]} -eq 0 ]; then
    cases=(ac1_alphaTc)
fi

## the figure scripts run from scripts/cesm2, one folder up from this file
cd "$(dirname "${BASH_SOURCE[0]}")/.."
repo=$(cd ../.. && pwd)
python="$repo/envs/bin/python"

## paths of data, results and caches: keep those already set (by the conda
## environment), and otherwise use the same values
export DATA_FP="${DATA_FP:-/glade/work/kcarr/ro_data}"
export SAVE_FP="${SAVE_FP:-$repo/results}"
export CACHE_FP="${CACHE_FP:-/glade/derecho/scratch/$USER/cache/RO-change-over-time}"

## draw without a display
export MPLBACKEND=Agg

## check the case names before drawing anything
"$python" - "${cases[@]}" <<'PYTHON'
import sys
import src.ro_cases

## names that aren't in the case table
unknown = set(sys.argv[1:]) - set(src.ro_cases.CASES)
if unknown:
    sys.exit(f"unknown cases: {sorted(unknown)}; known: {list(src.ro_cases.CASES)}")
PYTHON

## shared figures: these scripts save to SAVE_FP/figures (paper figures), so copy
## them from there
mkdir -p "$SAVE_FP/outline/shared"
for fig in "${SHARED_FIGS[@]}"; do
    echo "== shared: $fig"
    "$python" "fig_scripts/$fig.py"
    cp "$SAVE_FP/figures/$fig.pdf" "$SAVE_FP/outline/shared/"
done

## figures of each case; the first one creates the case if it isn't saved
for tag in "${cases[@]}"; do
    for fig in "${CASE_FIGS[@]}"; do
        echo "== $tag: $fig"
        "$python" "outline_figs/$fig.py" --case "$tag"
    done
done

## copy the PDFs to ch3, keeping the folders' names
if $to_ch3; then
    ch3_figs="${CH3_FP:-$HOME/ch3}/figs/dec2026"
    for folder in shared "${cases[@]}"; do
        mkdir -p "$ch3_figs/$folder"
        cp "$SAVE_FP/outline/$folder/"*.pdf "$ch3_figs/$folder/"
    done
    echo "== copied to $ch3_figs: shared ${cases[*]}"
fi
