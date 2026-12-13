#!/bin/bash
#SBATCH -c # Number of Cores per Task
#SBATCH --mem # Requested Memory
#SBATCH -p # Partition
#SBATCH -G # Number of GPUs
#SBATCH -t # Job time limit
#SBATCH -o frame_extraction_slurm%j.out  # %j = job ID

source your/path/to/conda.sh  # Adjust this to your conda installation path
conda activate your_env_name  # Adjust this to your conda environment name

video_path="your/input/video/directory/path"  # Adjust this to your input video directory path
output_dir="your/output/directory/path"  # Adjust this to your desired output directory

python convert_mp4_to_frames.py \
    --video_path "${video_path}" \
    --output_dir "${output_dir}"