#!/bin/bash
# Sourced by the Slurm job scripts. Cluster Python (torch comes from the module) + the project venv.
module purge
module load python
source "$HOME/envs/physiheat/bin/activate"
export PYTHONPATH="$HOME/physiheat/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
