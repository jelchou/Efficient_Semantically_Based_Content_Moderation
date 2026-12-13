#!/bin/bash
#SBATCH -c # Number of Cores per Task
#SBATCH --mem # Requested Memory
#SBATCH -p  # Partition
#SBATCH -t  # Job time limit
#SBATCH -o bootstrap_significance_test_baseline_vlm_entire_dataset_performance_slurm_%j.out  # %j = job ID

source your/path/to/conda.sh  # Adjust this to your conda installation path
conda activate your_env_name  # Adjust this to your conda environment name

python /your/path/to/bootstrap_significance_test.py /path/to/internvl3_1b_outputs_adult.csv /path/to/internvl3_8b_outputs_adult.csv /path/to/internvl3_14b_outputs_adult.csv /path/to/internvl3_38b_outputs_adult.csv /path/to/qwen25vl_3b_outputs_adult.csv /path/to/qwen25vl_7b_outputs_adult.csv /path/to/qwen25vl_32b_outputs_adult.csv \
	--names "internvl3_1b" "internvl3_8b" "internvl3_14b" "internvl3_38b" "qwen25vl_3b" "qwen25vl_7b" "qwen25vl_32b" \
	--n-bootstrap 10000 \
	--alpha 0.05 \
	--seed 42 \
	--output baseline_vlm_entire_dataset_performance_adult.csv \
	--logfile baseline_vlm_entire_dataset_performance_adult.log \
	--ground_truth_label_column "ground_truth" \
	--prediction_column "decoded_output_mapped" \
	--filepath_column "filepath"

python /your/path/to/bootstrap_significance_test.py /path/to/internvl3_1b_outputs_violence.csv /path/to/internvl3_8b_outputs_violence.csv /path/to/internvl3_14b_outputs_violence.csv /path/to/internvl3_38b_outputs_violence.csv /path/to/qwen25vl_3b_outputs_violence.csv /path/to/qwen25vl_7b_outputs_violence.csv /path/to/qwen25vl_32b_outputs_violence.csv \
	--names "internvl3_1b" "internvl3_8b" "internvl3_14b" "internvl3_38b" "qwen25vl_3b" "qwen25vl_7b" "qwen25vl_32b" \
	--n-bootstrap 10000 \
	--alpha 0.05 \
	--seed 42 \
	--output baseline_vlm_entire_dataset_performance_violence.csv \
	--logfile baseline_vlm_entire_dataset_performance_violence.log \
	--ground_truth_label_column "ground_truth" \
	--prediction_column "decoded_output_mapped" \
	--filepath_column "filepath"