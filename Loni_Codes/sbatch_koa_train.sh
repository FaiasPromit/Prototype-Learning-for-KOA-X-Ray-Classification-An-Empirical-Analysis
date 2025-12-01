#!/bin/bash
#SBATCH -A loni_bpas1
#SBATCH -J KOA_Proto
#SBATCH -p gpu4
#SBATCH -N 1
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=16
#SBATCH -t 24:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

module purge
module load cuda/12.2.1
source ~/miniconda3/etc/profile.d/conda.sh

conda activate /ddnB/work/faias/envs/koa_prototype

export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE

cd $SLURM_SUBMIT_DIR

python train_prototype_koa.py \
    --data_root /ddnB/work/faias/KOA_Prototype_Learning/KOA_Final \
    --epochs 20 \
    --batch_size 32
