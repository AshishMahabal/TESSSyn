#!/bin/bash
# Build the released synthetic set (synth_v6, calibration tag global_v6) from the
# TESS light-curve bank, end to end:
#
#   S0b hygiene -> S1 refine -> S4 hold-out -> S3 templates -> S4 donors
#   -> S2 characterize -> S5 calibrate -> S5 resynthesize -> verify
#
# then the uniform-donor control and the design numbers the paper quotes.
#
# Environment (all optional):
#   PY                   python interpreter                  (default: python)
#   CORES                worker processes                    (default: 60)
#   GPU                  1 = run theta/recovery on the GPU   (default: 1; needs nvcc)
#   TESS_FP_BANK         input bank                          (default: data/tess_combined.h5)
#   TESS_FP_OUTPUT_ROOT  output directory                    (default: final_pipeline/outputs)
#   FROM                 first stage to run: s0b s1 holdout s3 donors s2 cal resynth verify extras
#
# Results do not depend on CORES: every random draw is seeded per class or per
# curve, never per worker.
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-python}
J=${CORES:-60}
G=$([ "${GPU:-1}" = 1 ] && echo --gpu || true)
export TESS_FP_OUTPUT_ROOT=${TESS_FP_OUTPUT_ROOT:-$PWD/final_pipeline/outputs}
export TESS_HYGIENE=v2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
O=$TESS_FP_OUTPUT_ROOT
mkdir -p "$O"

STAGES="s0b s1 holdout s3 donors s2 cal resynth verify extras"
FROM=${FROM:-s0b}
run=0
step() {   # step <name> <log> <command...>
    local name=$1 log=$2; shift 2
    [ "$name" = "$FROM" ] && run=1
    [ $run = 1 ] || return 0
    echo "[$(date +%T)] $name"
    "$@" > "$O/$log" 2>&1 || { echo "$name failed; see $O/$log"; exit 1; }
}
case " $STAGES " in *" $FROM "*) ;; *) echo "FROM must be one of: $STAGES"; exit 2;; esac

step s0b     hygiene.log        $PY -u -m final_pipeline.stages.s0b_hygiene_full --n-jobs $J --block 16
step s1      s1_refine.log      $PY -u -m final_pipeline.stages.s1_refine --n-jobs $J --block 16
step holdout holdout.log        $PY -u -m final_pipeline.stages.s4_holdout
step s3      s3_templates.log   $PY -u -m final_pipeline.stages.s3_templates --n-jobs $J
step donors  s4_donors.log      $PY -u -m final_pipeline.stages.s4_donors --n-jobs $J
step s2      char_v6.log        $PY -u -m final_pipeline.stages.s2_characterize --n-jobs $J
step cal     cal_global_v6.log  $PY -u -m final_pipeline.stages.s5_calibrate --protocol joint \
    --n-cal 800 --n-real 1200 --n-donor 62542 --n-jobs $J --donor-match noise --outliers \
    --template-gate depth --confirm 4000 --confirm-k 24 $G --write-char --tag global_v6
[ $run = 1 ] && cp "$O/char_table.parquet" "$O/char_table.global_v6.parquet"

t0=$(date +%s)
step resynth resynth_v6.log     $PY -u -m final_pipeline.stages.s5_resynth --per-class 15000 \
    --n-jobs $J $G --out "$O/synth_v6.h5"
[ $run = 1 ] && echo "resynth done in $(( $(date +%s) - t0 )) s" >> "$O/resynth_v6.log"
step verify  verify_v6.log      $PY -u -m final_pipeline.bench.verify_synth --synth "$O/synth_v6.h5" \
    --report "$O/calibration_report_global_v6.parquet"

# Paper controls: the same knobs with donors drawn uniformly, and the design numbers.
step extras  resynth_uniform_v6.log $PY -u -m final_pipeline.stages.s5_resynth --per-class 4000 \
    --n-jobs $J $G --donor-match uniform --out "$O/synth_uniform_v6.h5"
# The uniform control is expected to FAIL the floors (that is the point of it),
# so its verify exit code is not an error here.
$PY -u -m final_pipeline.bench.verify_synth --synth "$O/synth_uniform_v6.h5" \
    --report "$O/calibration_report_global_v6.parquet" > "$O/verify_uniform_v6.log" 2>&1 || true
$PY -u -m final_pipeline.bench.design_numbers --tag global_v6 --product synth_v6 \
    > "$O/design_numbers_v6.log" 2>&1
echo "[$(date +%T)] done; product: $O/synth_v6.h5"
