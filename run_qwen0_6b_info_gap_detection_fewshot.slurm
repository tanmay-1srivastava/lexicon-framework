#!/bin/bash
#SBATCH --job-name=qwen06b-infogap-fs
#SBATCH --partition=b40x4,h200x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --output=/lustre/nvwulf/scratch/%u/logs/%x_%j.out
#SBATCH --error=/lustre/nvwulf/scratch/%u/logs/%x_%j.err

# Qwen 0.6B info gap detection, FEW-SHOT, parallel.
# Thinking mode:
#   use the THINK value set in the .py file:  sbatch run_qwen0_6b_info_gap_detection_fewshot.slurm
#   force thinking ON:                         sbatch --export=ALL,THINK=1 run_qwen0_6b_info_gap_detection_fewshot.slurm
#   force thinking OFF:                        sbatch --export=ALL,THINK=0 run_qwen0_6b_info_gap_detection_fewshot.slurm

set -euo pipefail

SCRATCH=/lustre/nvwulf/scratch/$USER
OLLAMA_DIR=$SCRATCH/ollama
CODE_DIR=$SCRATCH/lexicon-framework
SCRIPT=qwen_0_6B_info_gap_detection_fewshot_parallel.py

echo "Script: $SCRIPT | THINK from SLURM: ${THINK:-not set (using value in .py)} | job $SLURM_JOB_ID on $(hostname)"

# --- Python env ---
module load miniconda/3
source activate infogap

# --- Ollama: own port per job, so jobs never clash on a node ---
PORT=$((20000 + SLURM_JOB_ID % 20000))
export OLLAMA_HOST=127.0.0.1:$PORT
export OLLAMA_MODELS=$OLLAMA_DIR/models
export OLLAMA_KEEP_ALIVE=30m
export OLLAMA_NUM_PARALLEL=4          # must match NUM_WORKERS in the .py
export PATH=$OLLAMA_DIR/bin:$PATH

if [ ! -x "$OLLAMA_DIR/bin/ollama" ]; then
    echo "ERROR: ollama not found at $OLLAMA_DIR/bin/ollama"; exit 1
fi
if [ ! -f "$CODE_DIR/$SCRIPT" ]; then
    echo "ERROR: $CODE_DIR/$SCRIPT not found"; exit 1
fi

nvidia-smi

ollama serve > $SCRATCH/logs/ollama_${SLURM_JOB_ID}.log 2>&1 &
OLLAMA_PID=$!
trap 'kill $OLLAMA_PID 2>/dev/null || true' EXIT

for i in $(seq 1 60); do
    curl -s http://$OLLAMA_HOST/api/tags > /dev/null && break
    sleep 2
done
ollama list

# --- Run ---
cd $CODE_DIR
python -u $SCRIPT
