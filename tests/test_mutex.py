import os
import threading
import time

import numba
import numpy as np
import pytest
from numba import prange
from numba.core.errors import TypingError

from rarg_numba_patterns.concurrency import lock_array_op
from rarg_numba_patterns.kernels import threads

CONTENDING_THREADS = 4


@numba.njit(parallel=True, nogil=True)
def contended_increments(counts, locks, nincrements):
  """Each iteration adds one to a shared cell with a deliberately non-atomic
  read-modify-write, guarded by that cell's lock."""
  ncells = counts.shape[0]
  for i in prange(nincrements):
    cell = i % ncells
    lock_array_op(locks, (cell,), "lock")
    counts[cell] = counts[cell] + 1
    lock_array_op(locks, (cell,), "unlock")


@numba.njit(nogil=True)
def serial_increments(counts, locks, nincrements):
  """Like contended_increments, on cell 0, for one Python thread each."""
  for _ in range(nincrements):
    lock_array_op(locks, (0,), "lock")
    counts[0] = counts[0] + 1
    lock_array_op(locks, (0,), "unlock")


@numba.njit(nogil=True)
def lock(locks, index):
  return lock_array_op(locks, index, "lock")


@numba.njit(nogil=True)
def unlock(locks, index):
  return lock_array_op(locks, index, "unlock")


@pytest.mark.skipif(
  numba.config.NUMBA_NUM_THREADS < CONTENDING_THREADS,
  reason=f"needs NUMBA_NUM_THREADS >= {CONTENDING_THREADS}",
)
def test_lock_excludes_concurrent_writers():
  ncells = 3
  nincrements = 300_000
  counts = np.zeros(ncells, np.int64)
  locks = np.zeros(ncells, np.int32)

  with threads(CONTENDING_THREADS):
    contended_increments(counts, locks, nincrements)

  expected = np.bincount(np.arange(nincrements) % ncells, minlength=ncells)
  np.testing.assert_array_equal(counts, expected)


def test_lock_excludes_concurrent_writers_when_threads_outnumber_cpus():
  nthreads = 2 * (os.cpu_count() or 1)
  nincrements = 20_000
  counts = np.zeros(1, np.int64)
  locks = np.zeros(1, np.int32)
  serial_increments(counts, locks, 1)  # compile before the threads start
  counts[0] = 0

  workers = [
    threading.Thread(target=serial_increments, args=(counts, locks, nincrements))
    for _ in range(nthreads)
  ]
  for w in workers:
    w.start()
  for w in workers:
    w.join()

  assert counts[0] == nthreads * nincrements


def test_long_waiter_acquires_once_the_lock_is_released():
  locks = np.zeros(1, np.int32)
  lock(locks, (0,))
  # A daemon, so a waiter that never acquires fails the test instead of hanging
  # the interpreter at exit.
  waiter = threading.Thread(target=lock, args=(locks, (0,)), daemon=True)

  waiter.start()
  # Long enough for the waiter to give up spinning and fall back to yielding.
  time.sleep(0.2)
  still_waiting = waiter.is_alive()
  # Released from this thread, not the holder's, so the test can control when.
  unlock(locks, (0,))
  waiter.join(timeout=10)

  assert still_waiting
  assert not waiter.is_alive()


def test_unlock_clears_the_lock():
  locks = np.zeros(4, np.int32)

  assert lock(locks, (2,))
  assert unlock(locks, (2,))

  np.testing.assert_array_equal(locks, 0)


def test_unlocked_cell_can_be_locked_again():
  locks = np.zeros(4, np.int32)
  lock(locks, (2,))
  unlock(locks, (2,))

  # This would spin forever if the cell were still held.
  assert lock(locks, (2,))


@pytest.mark.parametrize(
  "storage_shape, view, index, storage_cell",
  [
    pytest.param((2, 3), np.s_[:, :], (1, 2), (1, 2), id="2d"),
    pytest.param((8,), np.s_[1::2], (2,), (5,), id="strided"),
  ],
)
def test_lock_holds_only_its_own_cell(storage_shape, view, index, storage_cell):
  storage = np.zeros(storage_shape, np.int32)

  lock(storage[view], index)

  held = np.argwhere(storage != 0)
  np.testing.assert_array_equal(held, [storage_cell])


def test_operation_must_be_lock_or_unlock():
  @numba.njit
  def bad_operation(locks):
    return lock_array_op(locks, (0,), "release")

  with pytest.raises(TypingError, match="lock or unlock"):
    bad_operation(np.zeros(1, np.int32))


def test_locks_must_be_integers():
  with pytest.raises(TypingError, match="must be an Array of integers"):
    lock(np.zeros(1, np.float64), (0,))


def test_index_length_must_match_lock_dimensions():
  with pytest.raises(TypingError, match="must be a Tuple of length 2"):
    lock(np.zeros((2, 2), np.int32), (0,))
