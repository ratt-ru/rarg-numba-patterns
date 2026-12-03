"""PYTEST_DONT_REWRITE"""

import numba
import numpy as np
import pytest
from numba import prange
from numba.core.errors import TypingError

from rarg_numba_patterns.concurrency import lock_array_op

NTHREADS = 4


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


def test_lock_array_op_excludes_concurrent_writers():
  ncells = 3
  nincrements = 300_000
  counts = np.zeros(ncells, np.int64)
  locks = np.zeros(ncells, np.int32)

  previous = numba.get_num_threads()
  numba.set_num_threads(min(NTHREADS, numba.config.NUMBA_NUM_THREADS))
  try:
    contended_increments(counts, locks, nincrements)
  finally:
    numba.set_num_threads(previous)

  expected = np.bincount(np.arange(nincrements) % ncells, minlength=ncells)
  np.testing.assert_array_equal(counts, expected)
  np.testing.assert_array_equal(locks, 0)


@numba.njit(nogil=True)
def lock(locks, index):
  return lock_array_op(locks, index, "lock")


@numba.njit(nogil=True)
def unlock(locks, index):
  return lock_array_op(locks, index, "unlock")


def test_unlock_releases_the_lock():
  locks = np.zeros(4, np.int32)

  assert lock(locks, (2,))
  assert locks[2] != 0
  assert unlock(locks, (2,))
  np.testing.assert_array_equal(locks, 0)

  # The released lock can be taken again, which would spin forever if it
  # were still held.
  assert lock(locks, (2,))
  assert unlock(locks, (2,))


def test_lock_only_touches_its_own_index():
  locks = np.zeros((2, 3), np.uint8)

  lock(locks, (1, 2))

  expected = np.zeros_like(locks)
  expected[1, 2] = locks[1, 2]
  assert expected[1, 2] != 0
  np.testing.assert_array_equal(locks, expected)

  unlock(locks, (1, 2))
  np.testing.assert_array_equal(locks, 0)


def test_lock_follows_strides():
  storage = np.zeros(8, np.int32)
  locks = storage[1::2]

  lock(locks, (2,))

  expected = np.zeros_like(storage)
  expected[5] = storage[5]
  assert expected[5] != 0
  np.testing.assert_array_equal(storage, expected)

  unlock(locks, (2,))
  np.testing.assert_array_equal(storage, 0)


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
