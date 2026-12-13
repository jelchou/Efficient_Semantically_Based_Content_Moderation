#!/bin/bash
#SBATCH -c # Number of Cores per Task
#SBATCH --mem # Requested Memory
#SBATCH -p # Partition
#SBATCH -G  # Number of GPUs
#SBATCH -t # Job time limit
#SBATCH -o evaluate_clip_finetuned_on_reasoning_on_content_guidelines_prompt_violence_slurm%j.out  # %j = job ID
#SBATCH -C # GPU type constraint (e.g., a100)

source your/path/to/conda.sh  # Adjust this to your conda installation path
conda activate your_env_name  # Adjust this to your conda environment name

nvidia-smi

output_dir="/your/path/to/output_dir"  # Adjust this to your desired output directory
log_filename="your_log_filename.log"
evaluation_results_path="/your/path/to/evaluation_results"  # Adjust this to your output evaluation results path
dataset_csv_path="/your/path/to/violence_data_with_splits.csv" # e.g., "/your/path/to/sexual_data_with_splits.csv"  # Adjust this to your dataset CSV path with ground truth labels available
batch_size=64
positive_class="violence" # e.g., "sexual"
negative_class="non-violence" # e.g., "non-sexual"
csv_name="violence_test_data.csv"  # e.g., "sexual_test_data.csv"  # Adjust this to your desired CSV file name for evaluation results
model_architecture="ViT-L-14-quickgelu"
model_name="dfn2b"
ckpt_file="/your/path/to/ckpt_file.ckpt"
text_column="ground_truth"
mapped_negative_class_prompt="a photo that adheres to content guidelines"
mapped_positive_class_prompt="a photo that violates content guidelines"

python /your/path/to/evaluate_clip_finetuned_on_unique_text_against_abstract_prompt.py \
	--output_dir "${output_dir}" \
	--ckpt_file "${ckpt_file}" \
	--log_filename "${log_filename}" \
	--evaluation_results_path "${evaluation_results_path}" \
	--dataset_csv_path "${dataset_csv_path}" \
	--batch_size ${batch_size} \
	--positive_class "${positive_class}" \
	--negative_class "${negative_class}" \
	--csv_name "${csv_name}" \
	--model_architecture "${model_architecture}" \
	--model_name "${model_name}" \
	--text_column "${text_column}" \
	--mapped_negative_class_prompt "${mapped_negative_class_prompt}" \
	--mapped_positive_class_prompt "${mapped_positive_class_prompt}"