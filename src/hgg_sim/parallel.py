"""Distribution of the medium response over transverse points.

For local media every transverse point is independent, which is where the
cost of the TDSE / SFA models goes.  An executor splits the rows of the
``(n_points, nt)`` arrays between workers:

* ``SerialExecutor``  -- in-process (the medium may still use threads);
* ``ProcessExecutor`` -- a pool of local processes (one node, no MPI needed);
* ``MPIExecutor``     -- SPMD over MPI ranks (mpi4py).  Rank 0 drives the
  propagation, the other ranks only evaluate the medium, as in the C++ code.
"""
from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .media.base import Medium, MediumResponse

log = logging.getLogger(__name__)


class Executor(ABC):
    is_root: bool = True

    def __init__(self, medium: Medium):
        self.medium = medium

    @abstractmethod
    def response(self, A: np.ndarray, E: np.ndarray) -> MediumResponse:
        """Medium response for rows of ``(n_points, nt)`` arrays."""

    def worker_loop(self) -> None:
        """Serve requests from the root (only meaningful for MPI workers)."""

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class SerialExecutor(Executor):
    def response(self, A, E):
        self.medium.prepare()  # idempotent; deferred so that building a simulation is cheap
        return self.medium.response(A, E)


# --- process pool -------------------------------------------------------------
_WORKER_MEDIUM: Medium | None = None


def _init_worker(medium: Medium, threads: int) -> None:
    global _WORKER_MEDIUM
    import numba
    numba.set_num_threads(max(1, min(threads, numba.config.NUMBA_NUM_THREADS)))
    medium.set_threads(threads)
    _WORKER_MEDIUM = medium


def _worker_response(A: np.ndarray, E: np.ndarray) -> MediumResponse:
    return _WORKER_MEDIUM.response(A, E)


class ProcessExecutor(Executor):
    """Pool of local worker processes, each holding its own copy of the medium."""

    def __init__(self, medium: Medium, workers: int | None = None, chunk_size: int | None = None):
        super().__init__(medium)
        self.workers = workers or os.cpu_count() or 1
        self.chunk_size = chunk_size
        medium.prepare()  # expensive setup once, then shipped with the medium
        threads = max(1, (os.cpu_count() or 1) // self.workers)
        self._pool = ProcessPoolExecutor(max_workers=self.workers, initializer=_init_worker,
                                         initargs=(medium, threads))

    def response(self, A, E):
        n = A.shape[0]
        if self.chunk_size:
            bounds = list(range(0, n, self.chunk_size)) + [n]
        else:
            bounds = np.linspace(0, n, min(n, self.workers) + 1).round().astype(int).tolist()
        futures = [self._pool.submit(_worker_response, A[a:b], E[a:b])
                   for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
        return MediumResponse.concatenate([f.result() for f in futures])

    def close(self):
        self._pool.shutdown()


# --- MPI ------------------------------------------------------------------------
class MPIExecutor(Executor):
    _EVAL, _STOP = "eval", "stop"

    def __init__(self, medium: Medium, comm=None):
        super().__init__(medium)
        if comm is None:
            from mpi4py import MPI
            comm = MPI.COMM_WORLD
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.is_root = self.rank == 0
        if self.is_root:
            medium.prepare()
        state = comm.bcast(medium.export_state() if self.is_root else None, root=0)
        if not self.is_root:
            medium.import_state(state)
            medium.prepare()
        self._closed = False

    def _split(self, X):
        return np.array_split(X, self.size, axis=0)

    def _evaluate(self, A_parts, E_parts) -> MediumResponse:
        A_loc = self.comm.scatter(A_parts, root=0)
        E_loc = self.comm.scatter(E_parts, root=0)
        local = self.medium.response(A_loc, E_loc)
        parts = self.comm.gather(local, root=0)
        return MediumResponse.concatenate(parts) if self.is_root else local

    def response(self, A, E):
        self.comm.bcast(self._EVAL, root=0)
        return self._evaluate(self._split(A), self._split(E))

    def worker_loop(self):
        while True:
            cmd = self.comm.bcast(None, root=0)
            if cmd == self._STOP:
                break
            self._evaluate(None, None)

    def close(self):
        if self.is_root and not self._closed:
            self.comm.bcast(self._STOP, root=0)
            self._closed = True


def make_executor(kind: str, medium: Medium, workers: int | None = None,
                  chunk_size: int | None = None) -> Executor:
    if kind == "serial":
        return SerialExecutor(medium)
    if kind == "process":
        return ProcessExecutor(medium, workers=workers, chunk_size=chunk_size)
    if kind == "mpi":
        return MPIExecutor(medium)
    raise ValueError(f"unknown executor '{kind}' (serial, process, mpi)")
