#!/bin/bash
#
#SBATCH --job-name=conflict_bench
#SBATCH --output=%j_%x.out
#SBATCH --partition=batch          # Lyra (or --partition=gpu for Hercules / Dragon2)

# --- resources ------------------------------------------------------
#SBATCH --gres=gpu:1                   # one GPU per node on Lyra
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-20:00:00             # walltime D-HH:MM:SS

# --- where we are ---------------------------------------------------
# Submit from anywhere inside conflict_bench/ (e.g. conflict_bench/ or
# conflict_bench/scripts/).  The code imports itself as conflict_bench.*, so
# Python must run from the folder that CONTAINS conflict_bench/ - the script
# finds it and cd's there.  sbatch runs a copy of this file, so the start
# point is the submit directory, not the script's own location.
HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
REPO=$HERE
[ -f "$HERE/conflict_bench/construct/build.py" ] && REPO=$HERE/conflict_bench
while [ ! -f "$REPO/construct/build.py" ] && [ "$REPO" != "/" ]; do
    REPO=$(dirname "$REPO")
done
[ -f "$REPO/construct/build.py" ] || { echo "not inside conflict_bench/: $HERE" >&2; exit 1; }
cd "$(dirname "$REPO")"

# --- environment ----------------------------------------------------
module purge
module load CUDA
ml releases/2023a; module load JupyterLab Transformers; source "$REPO/../shaprag/bin/activate"

# --- run ------------------------------------------------------------
# Both commands resume if the job is restarted.
# MODEL is an HF id or a local directory with weights + tokenizer; override
# at submit time with  sbatch --export=ALL,MODEL=/path/to/model build_and_run.sh
MODEL=${MODEL:-/globalsc/ulb/code_wit/ekuzmenk/LLMX/models_phi/microsoft/Phi-3.5-mini-instruct}

# 1. build every instance for this model -> conflict_bench/bench/<model>/
python -m conflict_bench.construct.build --model "$MODEL"

# 2. pilot: the methods on ~100 instances of the four core recipes
python -m conflict_bench.harness --model "$MODEL" --limit 100 --name pilot100
