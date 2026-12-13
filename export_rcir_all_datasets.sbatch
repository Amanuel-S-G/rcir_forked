#!/usr/bin/env bash
#SBATCH --job-name=rcir_export
#SBATCH --account=naiss2025-22-1460-gpu
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-2%2
#SBATCH --output=cluster_outputs/%x_%A_%a.out
#SBATCH --error=cluster_outputs/%x_%A_%a.err

set -euo pipefail

RCIR_REPO="/nobackup/proj/disk/naiss2025-22-1460/personal/amanuels/mycodes/rcir_forked"
RCIR_SIF="/nobackup/proj/disk/naiss2025-22-1460/personal/amanuels/containers/rcir/rcir_arrhenius.sif"
DATASETS_ROOT="/nobackup/proj/disk/naiss2025-22-1460/personal/amanuels/datasets"
OUTPUT_ROOT="${DATASETS_ROOT}/precomputed_rcir"

DATASETS=(nordland)
METHODS=(btl mcd ensemble)

TASK_ID="${SLURM_ARRAY_TASK_ID}"
DATASET_INDEX=$((TASK_ID / 3))
METHOD_INDEX=$((TASK_ID % 3))
DATASET="${DATASETS[$DATASET_INDEX]}"
METHOD="${METHODS[$METHOD_INDEX]}"

BTL_CKPT="logs_training/pitts/btl_seed1234_job2028628_task0/train_csv/0904_190429/checkpoints/best.ckpt"
MCD_CKPT="logs_training/pitts/mcd_seed1234_job2028628_task1/train_csv/0904_194717/checkpoints/best.ckpt"
ENSEMBLE_CKPTS=(
  "logs_training/pitts/ensemble_1_seed1234_job2028628_task2/train_csv/0904_211728/checkpoints/best.ckpt"
  "logs_training/pitts/ensemble_2_seed2345_job2028628_task3/train_csv/0904_214241/checkpoints/best.ckpt"
  "logs_training/pitts/ensemble_3_seed3456_job2028628_task4/train_csv/0904_220912/checkpoints/best.ckpt"
  "logs_training/pitts/ensemble_4_seed4567_job2028628_task5/train_csv/0904_223156/checkpoints/best.ckpt"
  "logs_training/pitts/ensemble_5_seed5678_job2028628_task6/train_csv/0904_225703/checkpoints/best.ckpt"
)

case "$METHOD" in
  btl) CHECKPOINTS=("$BTL_CKPT") ;;
  mcd) CHECKPOINTS=("$MCD_CKPT") ;;
  ensemble) CHECKPOINTS=("${ENSEMBLE_CKPTS[@]}") ;;
  *) echo "Unsupported method: $METHOD" >&2; exit 2 ;;
esac

cd "$RCIR_REPO"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_PYTHONUNBUFFERED=1
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

echo "Started: $(date --iso-8601=seconds)"
echo "Host: $(hostname)"
echo "Git commit: $(git rev-parse HEAD)"
echo "Array job/task: ${SLURM_ARRAY_JOB_ID}/${TASK_ID}"
echo "Dataset: ${DATASET}"
echo "Method: ${METHOD}"
echo "Output root: ${OUTPUT_ROOT}"
nvidia-smi

apptainer exec \
  --cleanenv \
  --nv \
  --bind /nobackup:/nobackup \
  --pwd "$RCIR_REPO" \
  "$RCIR_SIF" \
  python -u export_rcir_external.py \
    --method "$METHOD" \
    --dataset-root "${DATASETS_ROOT}/${DATASET}" \
    --output-root "$OUTPUT_ROOT" \
    --checkpoints "${CHECKPOINTS[@]}" \
    --batch-size 64 \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --mcd-passes 20 \
    --num-neighbors 27592 \
    --query-chunk-size 512 \
    --retrieval-device cpu \
    --skip-existing

echo "Finished: $(date --iso-8601=seconds)"