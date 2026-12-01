#!/bin/bash
# Rebuild the write-up figures, the PDF and the Overleaf upload (rbs.zip).
#   ./build_docs.sh [python]
# python: an interpreter that has numpy, scipy and matplotlib, e.g. the one
# DataSpell / your conda env uses (`which python` inside that env). Default: the
# first of python3 / python that can import matplotlib.
# Run ../rbs_analysis.py first: the example plots are copied from ../Plots.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON="$1"
if [ -z "$PYTHON" ]; then
    for p in python3 python; do
        if command -v "$p" > /dev/null && "$p" -c "import matplotlib, scipy" 2> /dev/null; then
            PYTHON="$p"; break
        fi
    done
fi
if [ -z "$PYTHON" ]; then
    echo "No python with matplotlib and scipy found. Pass one: ./build_docs.sh /path/to/python" >&2
    exit 1
fi

FIGS="fig_cliff_function.png fig_target_types.png fig_au_comparison.png fig_run_1.png fig_run_1_fitted.png fig_run008_fitted.png fig_energy_calibration.png"

"$PYTHON" make_method_figure.py
cp ../Plots/Experiment_1/run_1.png         fig_run_1.png
cp ../Plots/Experiment_1/run_1_fitted.png  fig_run_1_fitted.png
cp ../Plots/Experiment_2/run008_fitted.png fig_run008_fitted.png
cp ../Plots/Experiment_1/energy_calibration.png fig_energy_calibration.png

if command -v pdflatex > /dev/null; then
    pdflatex -interaction=nonstopmode RBS_cliff_fit_method.tex > /dev/null
    pdflatex -interaction=nonstopmode RBS_cliff_fit_method.tex | grep "Output written"
    rm -f RBS_cliff_fit_method.{aux,log,out}
else
    echo "pdflatex not found: PDF not rebuilt (compile on Overleaf instead)"
fi

# rbs.zip with an rbs/ folder inside, made without creating that folder on disk.
rm -f rbs.zip
"$PYTHON" -c "
import sys, zipfile
with zipfile.ZipFile('rbs.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sys.argv[1:]:
        z.write(f, 'rbs/' + f)
print('wrote rbs.zip')
" RBS_cliff_fit_method.tex $FIGS
