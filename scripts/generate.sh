#!/bin/bash
# Paint a synthetic set of any size from the released data record, then run the
# acceptance test on it:
#
#   scripts/generate.sh N [name]
#
# N curves per class (eleven classes), written to $TESS_FP_OUTPUT_ROOT/<name>.h5
# (default name: synth_n<N>), next to donors.h5 so that SynthSet(product=<name>)
# reads it. N=15000 rebuilds the published synth_v6.h5 array for array.
#
# Environment:
#   TESS_FP_OUTPUT_ROOT  folder holding the data record     (required)
#   PY                   python interpreter                  (default: python)
#   CORES                worker processes                    (default: 60)
#   GPU                  1 = run theta/recovery on the GPU   (default: 1; needs nvcc)
#   CLASSES              comma-separated subset, e.g. EW,EA  (default: all eleven)
#
# The acceptance thresholds were set on the full set; below about 4000 curves per
# class a FAIL line can be sampling noise rather than a defect.
set -eu
cd "$(dirname "$0")/.."
N=${1:?usage: scripts/generate.sh N [name]}
NAME=${2:-synth_n$N}
O=${TESS_FP_OUTPUT_ROOT:?set TESS_FP_OUTPUT_ROOT to the data record folder}
PY=${PY:-python}
J=${CORES:-60}
G=$([ "${GPU:-1}" = 1 ] && echo --gpu || true)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
[ -e "$O/$NAME.h5" ] && { echo "$O/$NAME.h5 exists; pick another name"; exit 1; }
[ -f "$O/char_table.parquet" ] || cp "$O/char_table.global_v6.parquet" "$O/char_table.parquet"
$PY -u -m final_pipeline.stages.s5_resynth --per-class "$N" --n-jobs $J $G \
    ${CLASSES:+--classes "$CLASSES"} --out "$O/$NAME.h5"
$PY -u -m final_pipeline.bench.verify_synth --synth "$O/$NAME.h5" \
    --report "$O/calibration_report_global_v6.parquet" | tail -4 || true
echo "wrote $O/$NAME.h5; read it with SynthSet(product=\"$NAME\")"
