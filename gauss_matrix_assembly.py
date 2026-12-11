"""Run pinned PySPIDER domain workers outside the JAX notebook process."""

import multiprocessing
import os
from copy import copy
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from joblib.externals import cloudpickle

from pyspider_runtime import activate_pyspider


def matrix_workers(requested):
    available = len(os.sched_getaffinity(0))
    allocated = int(os.environ.get("SLURM_CPUS_PER_TASK",
                                  os.environ.get("SLURM_CPUS_ON_NODE", min(64,available))))
    limit = min(allocated, available)
    if requested is None:
        return limit
    if type(requested) is not int or not 1 <= requested <= limit:
        raise ValueError(f"workers must be an integer between 1 and {limit}")
    return requested


def assemble_matrices(dataset, workers, scratch):
    workers = min(workers, len(dataset.domains))
    # The pinned parallel row map coalesces repeated (tensor weight, domain)
    # keys. Preserve the serial implementation's rows if sampling repeats one.
    distinct_domains = len(set(dataset.domains)) == len(dataset.domains)
    unique_keys = distinct_domains
    for irrep in dataset.irreps:
        tensors = [tensor for weight in dataset.weights
                   for tensor in dataset.tensor_weight_basis[irrep, weight].tw_list]
        terms = dataset.libs[irrep].terms
        unique_keys &= len(set(tensors)) == len(tensors) and len(set(terms)) == len(terms)
    if workers == 1 or not unique_keys:
        print("Assembling serially (one worker or repeated matrix keys)", flush=True)
        dataset.make_library_matrices(parallel=False)
        return 1

    print(f"Assembling {len(dataset.domains)} domains with {workers} workers", flush=True)
    # Stage the large arrays once. Workers inherit read-only file mappings from
    # a fresh interpreter, without copying fields per worker or forking JAX.
    with TemporaryDirectory(prefix="assembly_", dir=scratch) as temporary:
        directory = Path(temporary)
        specification = copy(dataset)
        specification.data_dict = {}
        for index, (name, field) in enumerate(dataset.data_dict.items()):
            filename = f"field_{index}.npy"
            np.save(directory / filename, field, allow_pickle=False)
            specification.data_dict[name] = filename
        with (directory / "dataset.pkl").open("wb") as stream:
            cloudpickle.dump(specification, stream)
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        process = subprocess.Popen(
            [sys.executable, __file__, str(directory.resolve()), str(workers)],
            env=env, start_new_session=True)
        try:
            if process.wait() != 0:
                raise RuntimeError(f"PySPIDER assembly exited with status {process.returncode}")
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
        with (directory / "results.pkl").open("rb") as stream:
            dataset.scale_dict, results = cloudpickle.load(stream)
        for irrep, (matrix, weights) in zip(dataset.irreps, results, strict=True):
            dataset.libs[irrep].Q = matrix
            dataset.libs[irrep].col_weights = weights
    return workers


def _run(directory, workers):
    multiprocessing.set_start_method("fork", force=True)
    activate_pyspider()
    with (directory / "dataset.pkl").open("rb") as stream:
        dataset = cloudpickle.load(stream)
    dataset.data_dict = {name: np.load(directory / filename, mmap_mode="r")
                         for name, filename in dataset.data_dict.items()}
    dataset.make_library_matrices(parallel=True, num_processors=workers)
    results = [(dataset.libs[key].Q, dataset.libs[key].col_weights) for key in dataset.irreps]
    with (directory / "results.pkl").open("wb") as stream:
        cloudpickle.dump((dataset.scale_dict, results), stream)


if __name__ == "__main__":
    _run(Path(sys.argv[1]), int(sys.argv[2]))
