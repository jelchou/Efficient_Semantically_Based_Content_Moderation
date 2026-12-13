#!/bin/bash
#SBATCH -c  # Number of Cores per Task
#SBATCH --mem=6400  # Requested Memory
#SBATCH -p # Partition
#SBATCH -G # Number of GPUs
#SBATCH -t # Job time limit
#SBATCH -o finetune_clip_on_class_label_no_context_violence_slurm_%j.out  # %j = job ID
#SBATCH -C # GPU type constraint (e.g., a100)

source your/path/to/conda.sh  # Adjust this to your conda installation path
conda activate your_env_name  # Adjust this to your conda environment name

nvidia-smi

dataset_csv_path="/your/path/to/dataset_csv/with/your/desired/annotations.csv"  # Adjust this to your dataset CSV path
text_column="decoded_output_mapped" # Adjust to whatever column you want to use for the text input to CLIP (e.g., "ground_truth", "decoded_output_mapped", etc.)
output_dir="/your/path/to/output_dir" # Adjust this to your desired output directory
log_filename="your_log_filename.log"
model_architecture="ViT-L-14-quickgelu"
model_name="dfn2b"
add_content_suffix=1

python /your/path/to/finetune_clip_nonunique_text.py \
	--dataset_csv_path "${dataset_csv_path}" \
	--text_column "${text_column}" \
	--output_dir "${output_dir}" \
	--log_filename "${log_filename}" \
	--model_architecture "${model_architecture}" \
	--model_name "${model_name}" \
	--add_content_suffix ${add_content_suffix}