#!/bin/bash
#SBATCH --job-name=rb_gauss_discovery
#SBATCH --account=gts-rg119
#SBATCH --qos=embers
#SBATCH --partition=cpu-gnr
#SBATCH --constraint=graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
module load anaconda3
source activate "${SPIDER_CONDA_ENV:-SPIDER}"
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
export SPIDER_DATA="${SPIDER_DATA:-/storage/scratch1/2/ashelestov3/preprocessed_paper_data_gauss.npz}"
export SPIDER_ARCHIVES="${SPIDER_ARCHIVES:-/storage/scratch1/2/ashelestov3/rayleigh-benard/gauss-discovery}"
mkdir -p "$SPIDER_ARCHIVES"
export GAUSS_EXECUTION_DIR
GAUSS_EXECUTION_DIR=$(mktemp -d "$SPIDER_ARCHIVES/execution_${SLURM_JOB_ID}_XXXXXXXX")
mkdir -p "$GAUSS_EXECUTION_DIR/tmp" "$GAUSS_EXECUTION_DIR/cache" "$GAUSS_EXECUTION_DIR/pycache"
export TMPDIR="$GAUSS_EXECUTION_DIR/tmp"
export XDG_CACHE_HOME="$GAUSS_EXECUTION_DIR/cache"
export PYTHONPYCACHEPREFIX="$GAUSS_EXECUTION_DIR/pycache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
echo "Execution archive: $GAUSS_EXECUTION_DIR"
if [[ "${SPIDER_PREPROCESS:-0}" == 1 ]]; then
    python -m nbconvert --to notebook --execute prepare-numpy-files-chebyshev-gauss.ipynb \
        --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name="${SPIDER_KERNEL:-spider-gauss}" \
        --output-dir="$GAUSS_EXECUTION_DIR"
fi
# Orchestration only: discovery and scientific archiving remain notebook cells.
python - <<'PY'
import os
from pathlib import Path
import traceback
import nbformat
from nbclient import NotebookClient

output = Path(os.environ['GAUSS_EXECUTION_DIR'])
source = Path('COnvection-FILTER-Copy2-Chebyshev-Gauss.ipynb')
notebook = nbformat.read(source, as_version=4)
nbformat.write(notebook, output / 'source.ipynb')
notebook.cells = [c for c in notebook.cells if c.metadata.get('tags') and
                  any(tag.startswith('pace:') for tag in c.metadata.tags)]
client = NotebookClient(notebook, timeout=None,
    kernel_name=os.environ.get('SPIDER_KERNEL', 'spider-gauss'),
    resources={'metadata': {'path': str(Path.cwd())}})
try:
    client.execute()
except BaseException:
    (output / 'FAILED').write_text(traceback.format_exc(), encoding='utf-8')
    raise
else:
    (output / 'EXECUTION_RETURNED').write_text('Inspect discovery completion status and errors.\n', encoding='utf-8')
finally:
    nbformat.write(notebook, output / 'executed.ipynb')
PY
