#!/bin/bash
#SBATCH -c # Number of Cores per Task
#SBATCH --mem # Requested Memory
#SBATCH -p # Partition
#SBATCH -G # Number of GPUs
#SBATCH -t # Job time limit
#SBATCH -o internvl3_inference_slurm_%j.out  # %j = job ID
#SBATCH -C # GPU type constraint (e.g., a100)

source your/path/to/conda.sh  # Adjust this to your conda installation path
conda activate your_env_name  # Adjust this to your conda environment name

nvidia-smi

dataset_path="/your/path/to/violence_data_with_splits.csv"  # Adjust this to your dataset path
output_dir="/your/path/to/output_dir"  # Adjust this to your desired output directory
log_filename="your_log_filename.log"  # Adjust this to your desired log file path
save_directory="/your/path/to/save_directory"  # Adjust this to your desired save directory
model_name="OpenGVLab/InternVL3-8B-hf"
batch_size=32
positive_class="sexual"
negative_class="non-sexual"
baseline_results_path="/your/path/to/baseline_results"  # Adjust this to your baseline results path
csv_name="your_csv_filename.csv"
model_path="/your/path/to/model_path"  # Adjust this to your model path
processor_path="/your/path/to/processor_path"  # Adjust this to your processor path

python /your/path/to/internvl3_inference.py \
	--dataset_path "${dataset_path}" \
	--output_dir "${output_dir}" \
	--log_filename "${log_filename}" \
	--save_directory "${save_directory}" \
	--model_name "${model_name}" \
	--batch_size ${batch_size} \
	--positive_class "${positive_class}" \
	--negative_class "${negative_class}" \
	--baseline_results_path "${baseline_results_path}" \
	--csv_name "${csv_name}" \
	--model_path "${model_path}" \
	--processor_path "${processor_path}"
