#!/bin/bash
#SBATCH -c # Number of Cores per Task
#SBATCH --mem  # Requested Memory
#SBATCH -p # Partition
#SBATCH -G # Number of GPUs
#SBATCH -t # Job time limit
#SBATCH -o split_data_slurm%j.out  # %j = job ID

source your/path/to/conda.sh  # Adjust this to your conda installation path
conda activate your_env_name  # Adjust this to your conda environment name

input_file="your/input/dataset/path"  # Adjust this to your input dataset path
output_dir="your/output/directory/path"  # Adjust this to your desired output directory
to_group_by="your_grouping_column"  # Adjust this to the column you want to group by
train_ratio=0.7  # Adjust this to your desired training set ratio
val_ratio=0.1  # Adjust this to your desired validation set ratio
test_ratio=0.2  # Adjust this to your desired test set ratio

python split_data.py \
    --input_file "${input_file}" \
    --output_dir "${output_dir}" \
    --to_group_by "${to_group_by}" \
    --train_ratio ${train_ratio} \
    --val_ratio ${val_ratio} \
    --test_ratio ${test_ratio}