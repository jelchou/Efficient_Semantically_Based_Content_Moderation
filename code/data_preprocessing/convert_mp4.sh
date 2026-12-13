#!/bin/bash
#SBATCH -c # Number of Cores per Task
#SBATCH --mem # Requested Memory
#SBATCH -p # Partition
#SBATCH -G # Number of GPUs
#SBATCH -t # Job time limit
#SBATCH -o split_data_slurm%j.out  # %j = job ID

source your/path/to/conda.sh  # Adjust this to your conda installation path
conda activate your_env_name  # Adjust this to your conda environment name

dir="your/data/directory/path"  # Adjust this to your data directory path containing the video files

python convert_mp4.py \
    --dir "${dir}" \