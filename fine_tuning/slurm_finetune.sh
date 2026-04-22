#!/bin/bash
#SBATCH --job-name=chase_sql_finetune
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/finetune_%j.out
#SBATCH --error=logs/finetune_%j.err

module load anaconda3
conda activate chase_sql

python fine_tuning/train_selector_qwen.py --config configs/finetune_config.yaml
