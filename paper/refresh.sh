#!/bin/bash
# Rebuild every generated table, number and product figure for one
# calibration + product.  Usage: [CORES=60] [PY=python] ./refresh.sh global_v6 synth_v6
# Reads the pipeline outputs ($TESS_FP_OUTPUT_ROOT, default ../final_pipeline/outputs)
# and writes numbers.tex, tab_*.tex and figures/ here.  If synth_paper.tex is
# placed alongside, it is compiled as well.
set -eu
cd "$(dirname "$0")"
CAL=${1:?calibration tag}; PROD=${2:?product name}
O=${TESS_FP_OUTPUT_ROOT:-../final_pipeline/outputs}
PY=${PY:-python}
SEC=$(grep -oE "resynth done in [0-9]+ s" $O/resynth_${PROD#synth_}.log | grep -oE "[0-9]+" || true)
SEC=${SEC:-$(grep -oE "done in [0-9.]+ ?s" $O/resynth_${PROD#synth_}.log | tail -1 | grep -oE "[0-9.]+")}
export OMP_NUM_THREADS=1 PAPER_CAL_TAG=$CAL PAPER_PRODUCT=$PROD
$PY make_tables.py --synth $O/${PROD}_summary.parquet --tag $CAL --seconds $SEC \
    --verify $O/verify_${PROD#synth_}.log --cores ${CORES:-60} \
    --uniform $O/verify_uniform_${PROD#synth_}.log
$PY make_figures.py frontier verify examples donor transfer buildup
[ -f synth_paper.tex ] || exit 0
pdflatex -interaction=nonstopmode synth_paper.tex > /dev/null
pdflatex -interaction=nonstopmode synth_paper.tex > build.log
grep -E "Overfull" build.log || true
grep -o "Output written.*" build.log
# LaTeX exits 0 even on errors, so gate on the error lines themselves.  "^!"
# catches "! Undefined control sequence." as well as missing files.
if grep -q "^!" build.log; then
    echo "LaTeX ERRORS:"; grep -A2 "^!" build.log; exit 1
fi
grep -c "??" synth_paper.log >/dev/null 2>&1 && \
    grep -E "Reference .* undefined|Citation .* undefined" build.log || true
