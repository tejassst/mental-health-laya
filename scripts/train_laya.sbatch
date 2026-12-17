#!/bin/bash
# Fine-tune LAYA once per infusion mode (array index -> mode), then score seed + test.
# Inputs come from scripts/build_laya_data.py. Run from the repo root on chip:
#     sbatch scripts/train_laya.sbatch            # all three modes
#     sbatch --array=1 scripts/train_laya.sbatch  # criteria only
#SBATCH --job-name=laya-ft
#SBATCH --cluster=chip-gpu
#SBATCH --account=cmsc491-691fa26
#SBATCH --gres=gpu:1
#SBATCH --mem=32000
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out

source ~/.bashrc
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate kil
set -euo pipefail

MODES=(none criteria full)
MODE=${MODES[$SLURM_ARRAY_TASK_ID]}
CKPT=$WORK/kg-laya-mh/ckpt/$MODE
echo "mode=$MODE host=$(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

mkdir -p results/finetuned/test
{ date -u +"run started %Y-%m-%dT%H:%M:%SZ mode=$MODE"
  sha256sum data/processed/laya/train_$MODE.jsonl kg/*.py scripts/run_zeroshot.py src/cbt_data.py
} >> results/finetuned/test/MANIFEST.txt

python -m laya.train_cli \
    --data data/processed/laya/train_$MODE.jsonl \
    --eval data/processed/laya/seed_$MODE.jsonl \
    --out "$CKPT" --seed 0

for split in seed test; do
    python scripts/run_zeroshot.py --split $split --model "$CKPT" --modes $MODE --name finetuned
    python scripts/run_zeroshot.py --split $split --model "$CKPT" --modes $MODE --name finetuned --parents
done
