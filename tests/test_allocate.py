"""PYTEST_DONT_REWRITE"""

import re

import numba
import numpy as np
import pytest
from numba import prange
from numba.core.errors import TypingError
from numba.extending import overload

from rarg_numba_patterns.allocate import (
  STACK_ARRAY_MAX_BYTES,
  stack_empty,
  stack_full,
  stack_zeros,
)


@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.float32, np.complex128])
def test_stack_empty_is_c_contiguous_with_the_given_shape(dtype):
  @numba.njit
  def make():
    a = stack_empty((4, 3, 2), dtype)
    return a.shape, a.strides, a.flags.c_contiguous

  itemsize = np.dtype(dtype).itemsize
  shape, strides, contiguous = make()
  assert shape == (4, 3, 2)
  assert strides == (6 * itemsize, 2 * itemsize, itemsize)
  assert contiguous


def test_an_integer_shape_gives_a_1d_array():
  @numba.njit
  def make():
    return stack_zeros(7, np.float64).shape

  assert make() == (7,)


def test_stack_empty_accepts_an_np_dtype():
  @numba.njit
  def make():
    a = stack_empty(3, np.dtype(np.int16))
    a[:] = 7
    return a.sum()

  assert make() == 21


@pytest.mark.parametrize("align", [16, 32, 64, 128])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_data_is_aligned(dtype, align):
  @numba.njit
  def addresses():
    pad = stack_full(3, 1, np.uint8)  # a misaligning neighbour on the stack
    a = stack_empty((5, 3), dtype, align)
    b = stack_zeros(5, dtype, align)
    c = stack_full(5, 1.0, dtype, align)
    return a.ctypes.data, b.ctypes.data, c.ctypes.data, pad[0]

  *addrs, _ = addresses()
  assert all(addr % align == 0 for addr in addrs)


def test_align_below_the_natural_alignment_gives_the_natural_alignment():
  @numba.njit
  def address():
    pad = stack_full(3, 1, np.uint8)
    a = stack_zeros(4, np.float64, 1)
    return a.ctypes.data, pad[0]

  assert address()[0] % np.dtype(np.float64).alignment == 0


def test_stack_zeros_is_zeroed_on_every_pass_of_a_loop():
  @numba.njit
  def passes():
    sums = np.empty(4)
    for i in range(4):
      a = stack_zeros((3, 2), np.float64)
      sums[i] = a.sum()
      a[:] = i + 1  # dirty the storage the next pass reuses
    return sums

  np.testing.assert_array_equal(passes(), 0)


@pytest.mark.parametrize(
  "fill, dtype, expected",
  [(2.5, np.float32, np.float32(2.5)), (3, np.complex64, 3 + 0j), (1, np.bool_, True)],
)
def test_stack_full_is_filled_on_every_pass_of_a_loop(fill, dtype, expected):
  @numba.njit
  def passes():
    out = np.empty((4, 5), dtype)
    for i in range(4):
      a = stack_full(5, fill, dtype)
      out[i] = a
      a[:] = 0  # dirty the storage the next pass reuses
    return out

  np.testing.assert_array_equal(passes(), expected)


@pytest.mark.parametrize(
  "fill, expected", [(2, np.int64), (2.0, np.float64), (2j, np.complex128)]
)
def test_stack_full_takes_its_dtype_from_fill_value(fill, expected):
  @numba.njit
  def make(value):
    return stack_full(3, value).copy()

  result = make(fill)
  assert result.dtype == expected
  np.testing.assert_array_equal(result, fill)


def test_zero_length_dimensions_are_allowed():
  @numba.njit
  def make():
    return stack_zeros((0, 3), np.float64).copy()

  assert make().shape == (0, 3)


def test_a_closed_over_int_is_a_literal_shape():
  n = 6

  @numba.njit
  def make():
    return stack_full((n, 2), 1.0).sum()

  assert make() == 12


def _scratch(x, n):
  pass


@overload(_scratch)
def _overload_scratch(x, n):
  # The intended pattern: compute the shape in the overload, close over it.
  if not isinstance(n, numba.types.IntegerLiteral):
    return None
  size = 2 * n.literal_value

  def impl(x, n):
    a = stack_zeros(size, np.float64)
    a[0] = x
    return a.sum() + a.shape[0]

  return impl


def test_an_overload_can_compute_the_shape_and_close_over_it():
  @numba.njit
  def call(x):
    return _scratch(x, 4)

  assert call(1.0) == 9.0


def test_the_alloca_is_static_and_in_the_entry_block():
  # optnone keeps LLVM from promoting the array away, so its alloca stays visible.
  @numba.njit(_dbg_optnone=True)
  def loop(n):
    total = 0.0
    for i in range(n):
      a = stack_full((4, 2), i, np.float64)
      total += a.sum()
    return total

  assert loop(3) == 8 * 3
  ir = loop.inspect_llvm(loop.signatures[0])
  allocas = re.findall(r"^\s*%stack_array\S* = alloca (.*)$", ir, re.MULTILINE)
  assert allocas == ["[8 x double], align 8"]

  # Within its function, the alloca comes before the first branch out of the entry
  # block.
  for function in ir.split("\ndefine ")[1:]:
    if "%stack_array" in function:
      body = function.split("{", 1)[1]
      entry = body.split("\n\n")[0]
      assert re.search(r"%stack_array\S* = alloca", entry)


def test_each_prange_thread_has_its_own_aligned_storage():
  n = 64

  @numba.njit(parallel=True)
  def run():
    tids = np.empty(n, np.int64)
    addrs = np.empty(n, np.intp)
    ok = np.zeros(n, np.bool_)
    for i in prange(n):
      a = stack_empty(256, np.float64, 64)
      a[:] = i
      acc = 0.0
      for _ in range(200):  # give another thread time to clobber shared storage
        for j in range(a.shape[0]):
          acc += a[j]
      ok[i] = np.all(a == i) and acc == 200 * 256 * i
      tids[i] = numba.get_thread_id()
      addrs[i] = a.ctypes.data
    return tids, addrs, ok

  tids, addrs, ok = run()
  assert ok.all()
  assert (addrs % 64 == 0).all()
  by_thread = {t: set(addrs[tids == t]) for t in set(tids)}
  for t, mine in by_thread.items():
    for u, theirs in by_thread.items():
      if t != u:
        assert not (mine & theirs)


def test_stack_functions_raise_outside_jitted_code():
  with pytest.raises(NotImplementedError, match="jitted"):
    stack_empty(3, np.float64)


def _run_shape(shape):
  @numba.njit
  def make():
    return stack_empty(shape, np.float64).shape

  return make()


def test_a_non_literal_shape_raises():
  @numba.njit
  def make(n):
    return stack_empty((n, 2), np.float64).shape

  with pytest.raises(TypingError, match="integer literals"):
    make(3)


def test_a_negative_dimension_raises():
  with pytest.raises(TypingError, match="must not be negative"):
    _run_shape((2, -1))


def test_an_empty_shape_raises():
  with pytest.raises(TypingError, match="non-empty tuple"):
    _run_shape(())


def test_an_oversized_array_raises():
  size = STACK_ARRAY_MAX_BYTES + 1

  @numba.njit
  def make():
    return stack_empty(size, np.uint8).shape

  with pytest.raises(TypingError, match="np.empty instead"):
    make()


def test_the_largest_array_is_allowed():
  size = STACK_ARRAY_MAX_BYTES

  @numba.njit
  def make():
    return stack_empty(size, np.uint8).shape

  assert make() == (STACK_ARRAY_MAX_BYTES,)


@pytest.mark.parametrize("align", [3, 0, 48])
def test_a_non_power_of_two_align_raises(align):
  @numba.njit
  def make():
    return stack_empty(4, np.float64, align).shape

  with pytest.raises(TypingError, match="power of two"):
    make()


def test_a_run_time_align_raises():
  @numba.njit
  def make(align):
    return stack_empty(4, np.float64, align).shape

  with pytest.raises(TypingError, match="integer literal or None"):
    make(16)


def test_a_non_numeric_dtype_raises():
  @numba.njit
  def make():
    return stack_empty(4, np.dtype("M8[s]")).shape

  with pytest.raises(TypingError, match="numeric or boolean"):
    make()


def test_a_non_scalar_fill_value_raises():
  @numba.njit
  def make(value):
    return stack_full(4, value).shape

  with pytest.raises(TypingError, match="fill_value"):
    make(np.zeros(2))
