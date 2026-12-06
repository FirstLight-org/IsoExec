#!/bin/bash
# Hold DeltaAI GH200 nodes so every case of one GPU count runs inside one allocation.
#
#   sbatch --nodes=2 --time=HH:MM:SS deltaai/hold.sh    # 8-GPU cases (two nodes)
#   sbatch --nodes=1 --time=HH:MM:SS deltaai/hold.sh    # 4/2/1-GPU cases
#
# --time is the user's choice (ghx4 maximum 48 h; ghx4-interactive maximum 2 h). Compare
# `sbatch --test-only` on both partitions first and submit where it starts sooner. Release with
# scancel as soon as the phase finishes: an idle held node bills all four GPUs.
#SBATCH --job-name=pm-hold
#SBATCH --account=bitj-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --constraint=projects
#SBATCH --ntasks-per-node=1 --gpus-per-node=4 --cpus-per-task=64 --mem=400G
#SBATCH --no-requeue
#SBATCH --output=/projects/bitj/hchen61/parallelism-matrix/logs/%x-%j.out
set -euo pipefail
: "${SLURM_JOB_ID:?submit with sbatch}"
echo "[hold] job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST start=$(date -Is)"
sleep infinity
