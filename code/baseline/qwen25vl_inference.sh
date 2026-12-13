#SBATCH --mem # Requested Memory
#SBATCH -p # Partition
#SBATCH -G # Number of GPUs
#SBATCH -t # Job time limit
#SBATCH -o qwen25vl_inference_slurm_%j.out  # %j = job ID
#SBATCH -C # GPU type constraint (e.g., a100)

source your/path/to/conda.sh  # Adjust this to your conda installation path
conda activate your_env_name  # Adjust this to your conda environment name

nvidia-smi

output_dir="/your/path/to/output_dir"  # Adjust this to your desired output directory
log_filename="your_log_filename.log"
prompt="Classify the image content into one of the following classes: ['sexual', 'non-sexual']. Answer using exactly one class from that list."
save_directory="/your/path/to/save_directory"
model_name="Qwen/Qwen2.5-VL-3B-Instruct"
batch_size=16
dataset_path="/your/path/to/violence_data_with_splits.csv"
positive_class="sexual"
negative_class="non-sexual"
baseline_results_path="/your/path/to/baseline_results"
csv_name="your_csv_filename.csv"

python /your/path/to/qwen25vl_inference.py \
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
	--prompt "${prompt}"