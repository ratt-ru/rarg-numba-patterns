"""Time ``lock_array_op`` under contention.

Run it from the repo root, after changing the locks:

  uv run --group dev python scripts/bench_mutex.py

To compare two versions of the locks, run it on each, several times, on an idle
machine: contended timings vary a lot from run to run. The scenarios are:

- ``one lock``: numba's threads all increment one int64 under one lock.
- ``2 rows`` and ``8 rows``: numba's threads add into rows of 32 float64, one lock
  per row. ``work`` is the length of a loop each iteration runs before taking the
  lock, standing in for computing what it adds.
- ``oversubscribed``: twice as many Python threads as CPUs, each running a
  ``nogil`` loop, adding into one row under one lock.

The script prints the fastest and median wall time of several rounds of each.
"""

from __future__ import annotations

import os
import statistics
import threading
import time

import numba
import numpy as np
from numba import prange

from rarg_numba_patterns.concurrency import lock_array_op

ROUNDS = 15
ITERATIONS = 1_000_000
OVERSUBSCRIBED_ITERATIONS = 125_000
ROW_LENGTH = 32


@numba.njit(parallel=True, nogil=True)
def one_lock(counts, locks, n):
  for _ in prange(n):
    lock_array_op(locks, (0,), "lock")
    counts[0] = counts[0] + 1
    lock_array_op(locks, (0,), "unlock")


@numba.njit(nogil=True)
def add_into_row(grid, locks, row, i, work):
  value = 0.0
  for k in range(work):
    value += np.sqrt(float(i + k))
  lock_array_op(locks, (row,), "lock")
  for c in range(grid.shape[1]):
    grid[row, c] += value
  lock_array_op(locks, (row,), "unlock")


@numba.njit(parallel=True, nogil=True)
def parallel_rows(grid, locks, n, work):
  nrows = grid.shape[0]
  for i in prange(n):
    add_into_row(grid, locks, i % nrows, i, work)


@numba.njit(nogil=True)
def serial_one_row(grid, locks, n, work):
  for i in range(n):
    add_into_row(grid, locks, 0, i, work)


def run_one_lock() -> None:
  counts = np.zeros(1, np.int64)
  one_lock(counts, np.zeros(1, np.int32), ITERATIONS)
  assert counts[0] == ITERATIONS


def run_rows(nrows: int, work: int):
  def run() -> None:
    grid = np.zeros((nrows, ROW_LENGTH))
    parallel_rows(grid, np.zeros(nrows, np.int32), ITERATIONS, work)

  return run


def run_oversubscribed(work: int):
  def run() -> None:
    nthreads = 2 * (os.cpu_count() or 1)
    grid = np.zeros((1, ROW_LENGTH))
    locks = np.zeros(1, np.int32)
    per_thread = OVERSUBSCRIBED_ITERATIONS // nthreads
    workers = [
      threading.Thread(target=serial_one_row, args=(grid, locks, per_thread, work))
      for _ in range(nthreads)
    ]
    for w in workers:
      w.start()
    for w in workers:
      w.join()

  return run


def time_scenario(run) -> tuple[float, float]:
  run()  # compile
  times = []
  for _ in range(ROUNDS):
    start = time.perf_counter()
    run()
    times.append(time.perf_counter() - start)
  return min(times), statistics.median(times)


def main() -> None:
  print(f"numba threads {numba.get_num_threads()}, CPUs {os.cpu_count()}")
  print(f"fastest and median of {ROUNDS} rounds")
  for name, run in [
    ("one lock", run_one_lock),
    ("2 rows, work 0", run_rows(2, 0)),
    ("2 rows, work 20", run_rows(2, 20)),
    ("8 rows, work 20", run_rows(8, 20)),
    ("oversubscribed, work 0", run_oversubscribed(0)),
    ("oversubscribed, work 20", run_oversubscribed(20)),
  ]:
    fastest, median = time_scenario(run)
    print(f"{name:>24}: {fastest * 1e3:8.1f} ms {median * 1e3:8.1f} ms")


if __name__ == "__main__":
  main()
