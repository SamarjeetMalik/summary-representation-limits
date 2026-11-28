#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=b3_%x_%j.out
# B3 of PREREG_v3.md. run_kcdc_cnn_b3.py is run_kcdc_cnn.py at the B3 pre-registration commit,
# copied under another name so the queued B2 jobs keep their own script file.
cd /scratch/samarjeet_malik/grapes3_tmlr
export OUTTAG=b3 ENCODER=gnnall KCDC_LGE=5-6 MODES=residual TORCH_THREADS=8
if [ "$SHUFFLE" = 1 ]; then export SEEDS=42; else export SEEDS=42,43,44; fi
~/.local/share/mamba/envs/ml/bin/python analysis/kcdc/run_kcdc_cnn_b3.py
