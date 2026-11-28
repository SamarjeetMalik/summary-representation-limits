#!/bin/bash
# run on debayanlab from /scratch/samarjeet_malik/grapes3_tmlr/analysis/kcdc/b2
for enc in small resnet settx gnn; do for gen in "" epos sibyll; do for win in "" 6-7; do
  sbatch -J "b2_${enc}_${gen:-qgs4}_${win:-5-6}" --export=ALL,ENCODER=$enc,KCDC_GEN=$gen,KCDC_LGE=$win b2_job.sbatch
done; done; done
