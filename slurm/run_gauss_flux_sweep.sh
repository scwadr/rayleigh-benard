#!/usr/bin/env bash
set -euo pipefail
source_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
python -u - "$source_root" "$@" <<'PY'
import json
from pathlib import Path
import sys

GAUSS_BATCH_SOURCE = Path(sys.argv.pop(1))
notebook = GAUSS_BATCH_SOURCE / "COnvection-FILTER-Copy2-Chebyshev-Gauss.ipynb"
cells = {cell["id"]: cell for cell in json.loads(notebook.read_bytes())["cells"]}
for key in ("gauss-flux-diagnostics", "gauss-flux-sweep"):
    exec(compile("".join(cells[key]["source"]), f"{notebook}::{key}", "exec"))
run_gauss_sweep_cli()
PY
