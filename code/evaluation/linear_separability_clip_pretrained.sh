#!/bin/bash
#SBATCH -c # Number of Cores per Task
#SBATCH --mem  # Requested Memory
#SBATCH -p # Partition
#SBATCH -G # Number of GPUs
#SBATCH -t # Job time limit
#SBATCH -o linear_separability_clip_pretrained_violence_slurm%j.out  # %j = job ID
#SBATCH -C # GPU type constraint (e.g., a100)

source your/path/to/conda.sh  # Adjust this to your conda installation path
conda activate your_env_name  # Adjust this to your conda environment name

nvidia-smi

output_dir="/your/path/to/output_dir"  # Adjust this to your desired output directory
log_filename="your_log_filename.log"
batch_size=64
architecture="ViT-L-14-quickgelu"
model_name="dfn2b"
text_column="ground_truth"
add_content_suffix=0
positive_class_str="a photo of violence"
negative_class_str="a photo of non-violence"
dataset_csv_path="/your/path/to/dataset_csv_path"  # Adjust this to your dataset CSV path
pca_plot_file="clip_pretrained_pca_plot_violence.pdf"
tsne_plot_file="clip_pretrained_tsne_plot_violence.pdf"
perplexity=100
n_iter=1000

python /your/path/to/linear_separability_clip_pretrained.py \
	--output_dir "${output_dir}" \
	--log_filename "${log_filename}" \
	--batch_size ${batch_size} \
	--architecture "${architecture}" \
	--model_name "${model_name}" \
	--text_column "${text_column}" \
	--add_content_suffix ${add_content_suffix} \
	--positive_class_str "${positive_class_str}" \
	--negative_class_str "${negative_class_str}" \
	--dataset_csv_path "${dataset_csv_path}" \
	--pca_plot_file "${pca_plot_file}" \
	--tsne_plot_file "${tsne_plot_file}" \
	--perplexity ${perplexity} \
	--n_iter ${n_iter}