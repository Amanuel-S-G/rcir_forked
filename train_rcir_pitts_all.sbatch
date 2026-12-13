#!/usr/bin/env bash
#SBATCH --job-name=rcir_pitts
#SBATCH --account=naiss2025-22-1460-gpu
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-6%2
#SBATCH --output=cluster_outputs/%x_%A_%a.out
#SBATCH --error=cluster_outputs/%x_%A_%a.err

set -euo pipefail

RCIR_REPO="/nobackup/proj/disk/naiss2025-22-1460/personal/amanuels/mycodes/rcir_forked"
RCIR_SIF="/nobackup/proj/disk/naiss2025-22-1460/personal/amanuels/containers/rcir/rcir_arrhenius.sif"

# Task 0: BTL; task 1: MCD; tasks 2-6: five members of the Deep Ensemble.
METHODS=(btl mcd triplet triplet triplet triplet triplet)
SEEDS=(1234 1234 1234 2345 3456 4567 5678)
LABELS=(btl mcd ensemble_1 ensemble_2 ensemble_3 ensemble_4 ensemble_5)

TASK_ID="${SLURM_ARRAY_TASK_ID}"
METHOD="${METHODS[$TASK_ID]}"
SEED="${SEEDS[$TASK_ID]}"
LABEL="${LABELS[$TASK_ID]}"
RUN_DIR="${RCIR_REPO}/logs_training/pitts/${LABEL}_seed${SEED}_job${SLURM_ARRAY_JOB_ID}_task${TASK_ID}"

cd "$RCIR_REPO"
mkdir -p "$RUN_DIR"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_PYTHONUNBUFFERED=1
export APPTAINERENV_WANDB_MODE=disabled
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "Started: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
echo "Git commit: $(git rev-parse HEAD)"
echo "Array job/task: ${SLURM_ARRAY_JOB_ID}/${TASK_ID}"
echo "Method: ${METHOD}"
echo "Label: ${LABEL}"
echo "Seed: ${SEED}"
echo "Run directory: ${RUN_DIR}"
nvidia-smi

apptainer exec \
  --cleanenv \
  --nv \
  --bind /nobackup:/nobackup \
  --pwd "$RCIR_REPO" \
  "$RCIR_SIF" \
  python -u run.py \
    train="$METHOD" \
    dataset=pitts \
    train.seed="$SEED" \
    'train.devices=[0]' \
    train.logger_wandb=false \
    train.logger_csv=true \
    dataset.threads="${SLURM_CPUS_PER_TASK}" \
    hydra.run.dir="$RUN_DIR"

echo "Finished: $(date --iso-8601=seconds)"
