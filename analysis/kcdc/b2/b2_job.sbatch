#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --output=b2_%x_%j.out
# usage: sbatch -J b2_<enc>_<gen>_<win> --export=ALL,ENCODER=..,KCDC_GEN=..,KCDC_LGE=.. b2_job.sbatch
cd /scratch/samarjeet_malik/grapes3_tmlr
export OUTTAG=b2 SEEDS=42,43,44,45,46 TORCH_THREADS=8
~/.local/share/mamba/envs/ml/bin/python analysis/kcdc/run_kcdc_cnn.py
