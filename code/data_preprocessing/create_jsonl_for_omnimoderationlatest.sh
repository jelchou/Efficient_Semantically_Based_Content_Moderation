#!/bin/bash
#SBATCH -c # Number of Cores per Task
#SBATCH --mem # Requested Memory
#SBATCH -p # Partition
#SBATCH -G # Number of GPUs
#SBATCH -t # Job time limit
#SBATCH -o create_jsonl_for_omnimoderationlatest_slurm%j.out  # %j = job ID

source your/path/to/conda.sh  # Adjust this to your conda installation path
conda activate your_env_name  # Adjust this to your conda environment name

dataset_csv_path="/your/path/to/violence_data_with_splits.csv"  # Adjust this to your dataset CSV path
output_dir="/your/path/to/output_file.jsonl"  # Adjust this to your desired output path for the JSONL file
image_custom_ids_csv="/your/path/to/image_custom_ids.csv"  # Adjust this to your image custom IDs CSV path
batches="/your/path/to/batches_dir"  # Adjust this to your batches output directory path
max_lines=500 # Adjust this to the maximum number of lines per batch for the JSONL file, adjust as needed to avoid token limit issues

python /your/path/to/create_jsonl_for_omnimoderationlatest.py \
	--dataset_csv_path "${dataset_csv_path}" \
	--output_dir "${output_dir}" \
	--image_custom_ids_csv "${image_custom_ids_csv}" \
	--batches "${batches}" \
	--max_lines ${max_lines}