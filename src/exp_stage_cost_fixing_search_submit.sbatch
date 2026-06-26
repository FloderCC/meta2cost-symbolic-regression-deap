#!/bin/bash

#SBATCH --job-name=exp_stage_beam_grid_search_beam_grid_search_top10s1

#SBATCH --output=exp_stage_beam_grid_search_beam_grid_search_top10s1_log.txt
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1       # 1 CPU por tarefa
#SBATCH --time=180-00:00:00         # Limite de tempo para execução
#SBATCH --partition=gpuPartition    # Partição padrão (ajustar conforme necessário)
#SBATCH --nodelist=xbox
#SBATCH --mem=32G

SCRIPT_NAME="exp_stage_beam_grid_search_beam_grid_search_top10s1.py"

# Activate virtual environment and run the script
PYTHONPATH=/slurm_shared/home/jcamejo@av.it.pt/projects/meta2cost-symbolic-regression-deap /slurm_shared/home/jcamejo@av.it.pt/projects/ML_Cost/myvenvinitv3/bin/python /slurm_shared/home/jcamejo@av.it.pt/projects/meta2cost-symbolic-regression-deap/src/${SCRIPT_NAME}