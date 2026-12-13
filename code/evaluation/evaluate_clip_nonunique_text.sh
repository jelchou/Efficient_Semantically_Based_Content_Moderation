#!/bin/bash
#SBATCH -c # Number of Cores per Task
#SBATCH --mem # Requested Memory
#SBATCH -p # Partition
#SBATCH -G # Number of GPUs
#SBATCH -t # Job time limit
#SBATCH -o evaluate_clip_finetuned_on_ground_truth_labels_against_ground_truth_slurm%j.out  # %j = job ID
#SBATCH -C # GPU type constraint (e.g., a100)

source your/path/to/conda.sh  # Adjust this to your conda installation path
conda activate your_env_name  # Adjust this to your conda environment name

nvidia-smi

output_dir="/your/path/to/output_dir"  # Adjust this to your desired output directory
log_filename="your_log_filename.log"
evaluation_results_path="/your/path/to/evaluation_results"  # Adjust this to your output evaluation results path
dataset_csv_path="/your/path/to/csv/with/ground_truth_labels_available.csv"  # Adjust this to your dataset CSV path with ground truth labels available
batch_size=64
positive_class="sexual content" # e.g., "violence"
negative_class="non-sexual content" # e.g., "non-violence"
model_architecture="ViT-L-14-quickgelu"
model_name="dfn2b"
add_content_suffix=1
csv_name="sexual_test_data.csv"	# e.g., "violence_test_data.csv"
ckpt_file="/your/path/to/ckpt_file.ckpt"
text_column="ground_truth"

python /your/path/to/evaluate_clip_nonunique_text.py \
	--output_dir "${output_dir}" \
	--log_filename "${log_filename}" \
	--evaluation_results_path "${evaluation_results_path}" \
	--dataset_csv_path "${dataset_csv_path}" \
	--batch_size ${batch_size} \
	--positive_class "${positive_class}" \
	--negative_class "${negative_class}" \
	--model_architecture "${model_architecture}" \
	--model_name "${model_name}" \
	--add_content_suffix ${add_content_suffix} \
	--csv_name "${csv_name}" \
	--ckpt_file "${ckpt_file}" \
	--text_column "${text_column}"