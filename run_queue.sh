#!/bin/bash
# One GPU slice running several queue workers at once: the runs are bound by per-batch overhead (kernel launches,
# Python), not by the slice's compute, so k runs per slice give close to k times the throughput while CPUs last
# (benchmark 2026-12-14: 2 per slice 2.0x, 3 per slice 2.7x). Submit from the repo root:
#   sbatch -J <queue> run_queue.sh <queue> <runs-per-gpu>

#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=28G
#SBATCH --partition=ug-gpu-small
#SBATCH --qos=short
#SBATCH --gres=gpu:1g.10gb:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

source ~/python_3.11_env/bin/activate
cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME, GPU $CUDA_VISIBLE_DEVICES, $2 workers, $(date)"
for w in $(seq 1 "$2"); do
  bash queue_worker.sh "$1" "slurm${SLURM_JOB_ID}_w$w" &
done
wait
echo "Job finished at: $(date)"
