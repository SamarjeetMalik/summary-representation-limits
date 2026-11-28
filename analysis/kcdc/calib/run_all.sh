#!/bin/bash
# three streams, one per interaction model; each runs the four samples in turn
cd "$(dirname "$0")/../../.."
for gen in "" epos sibyll; do
  ( for dec in "" 14-15 15-16 16-17; do
      KCDC_GEN=$gen KCDC_DECADE=$dec OMP_NUM_THREADS=3 .venv/bin/python analysis/kcdc/run_kcdc_floor_calib.py \
        > "analysis/kcdc/calib/log_${gen:-qgs4}_${dec:-stations}.txt" 2>&1 || echo "FAILED ${gen:-qgs4} ${dec:-stations}"
    done ) &
done
wait
.venv/bin/python analysis/kcdc/calib_pool.py
