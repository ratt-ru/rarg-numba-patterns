"""PYTEST_DONT_REWRITE"""

import numba
import numpy as np
import pytest
from numba.core.errors import TypingError

from rarg_numba_patterns.allocate import aligned_empty, aligned_full, aligned_zeros

ALIGNS = [16, 64, 128, 4096]
DTYPES = [np.uint8, np.float32, np.float64, np.complex128]


@pytest.mark.parametrize("align", ALIGNS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_python_aligned_empty_is_aligned_and_c_contiguous(dtype, align):
  itemsize = np.dtype(dtype).itemsize
  for _ in range(8):  # several allocations, so a lucky address can't pass alone
    a = aligned_empty((5, 3), dtype, align)
    assert a.ctypes.data % align == 0
    assert a.shape == (5, 3)
    assert a.dtype == np.dtype(dtype)
    assert a.strides == (3 * itemsize, itemsize)
    assert a.flags.c_contiguous
    assert a.flags.writeable


@pytest.mark.parametrize("align", [0, -64, 3, 48])
def test_python_align_that_isnt_a_power_of_two_raises(align):
  with pytest.raises(ValueError, match="power of two"):
    aligned_empty(4, np.float64, align)


def test_python_align_below_natural_alignment_gives_natural_alignment():
  for _ in range(8):
    a = aligned_empty(3, np.complex128, 1)
    assert a.ctypes.data % np.dtype(np.complex128).alignment == 0


def test_python_an_integer_shape_gives_a_1d_array():
  assert aligned_empty(7, np.float32, 64).shape == (7,)


def test_python_a_zero_dimension_gives_an_empty_array():
  assert aligned_empty((0, 4), np.float32, 64).shape == (0, 4)


@pytest.mark.parametrize("shape", [-1, (-1, 2), (2, -3)])
def test_python_negative_dimension_raises(shape):
  with pytest.raises(ValueError, match="negative"):
    aligned_empty(shape, np.float64, 64)


@pytest.mark.parametrize("shape", [3.7, (2, 1.5)])
def test_python_non_integer_shape_raises(shape):
  with pytest.raises(TypeError):
    aligned_empty(shape, np.float64, 64)


def test_python_an_empty_shape_raises():
  with pytest.raises(ValueError, match="at least one dimension"):
    aligned_empty((), np.float64, 64)


def test_python_align_above_two_to_the_thirty_raises():
  with pytest.raises(ValueError, match="at most"):
    aligned_empty(4, np.float64, 2**31)


@pytest.mark.parametrize("align", ALIGNS)
def test_python_aligned_zeros_is_aligned_and_zeroed(align):
  a = aligned_zeros((4, 6), np.float64, align)
  assert a.ctypes.data % align == 0
  np.testing.assert_array_equal(a, np.zeros((4, 6)))


@pytest.mark.parametrize("align", ALIGNS)
def test_python_aligned_full_is_aligned_and_filled(align):
  a = aligned_full((4, 6), 2.5, np.float32, align)
  assert a.ctypes.data % align == 0
  assert a.dtype == np.float32
  np.testing.assert_array_equal(a, np.full((4, 6), 2.5, np.float32))


def test_python_aligned_full_without_a_dtype_takes_the_fill_values_type():
  assert aligned_full(3, 7, None, 64).dtype == np.array(7).dtype
  assert aligned_full(3, 1.5j, None, 64).dtype == np.complex128


@pytest.mark.parametrize("align", ALIGNS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_jit_aligned_empty_with_a_literal_align_is_aligned_and_c_contiguous(
  dtype, align
):
  @numba.njit
  def make(n):
    pad = np.empty(3, np.uint8)  # a misaligning neighbour on the heap
    a = aligned_empty((n, 3), dtype, align)
    return pad, a

  itemsize = np.dtype(dtype).itemsize
  for _ in range(8):
    _, a = make(5)
    assert a.ctypes.data % align == 0
    assert a.shape == (5, 3)
    assert a.dtype == np.dtype(dtype)
    assert a.strides == (3 * itemsize, itemsize)
    assert a.flags.c_contiguous


@pytest.mark.parametrize("align", ALIGNS)
def test_jit_aligned_empty_takes_a_runtime_align(align):
  @numba.njit
  def make(n, align):
    return aligned_empty(n, np.float64, align)

  for _ in range(8):
    a = make(7, align)
    assert a.ctypes.data % align == 0
    assert a.shape == (7,)


def test_jit_literal_align_that_isnt_a_power_of_two_raises():
  @numba.njit
  def make():
    return aligned_empty(4, np.float64, 48)

  with pytest.raises(ValueError, match="power of two"):
    make()


def test_jit_align_that_isnt_an_integer_is_a_typing_error():
  @numba.njit
  def make():
    return aligned_empty(4, np.float64, 64.0)

  with pytest.raises(TypingError, match="align must be an integer"):
    make()


@pytest.mark.parametrize("align", [0, -64, 3, 48])
def test_jit_runtime_align_that_isnt_a_power_of_two_raises(align):
  @numba.njit
  def make(align):
    return aligned_empty(4, np.float64, align)

  with pytest.raises(ValueError, match="power of two"):
    make(align)


def test_jit_negative_dimension_raises():
  @numba.njit
  def make(n):
    return aligned_empty((n, 2), np.float64, 64)

  with pytest.raises(ValueError, match="negative"):
    make(-1)


def test_jit_align_below_natural_alignment_gives_natural_alignment():
  @numba.njit
  def make():
    return np.empty(3, np.uint8), aligned_empty(3, np.complex128, 1)

  for _ in range(8):
    _, a = make()
    assert a.ctypes.data % np.dtype(np.complex128).alignment == 0


@pytest.mark.parametrize("align", ALIGNS)
def test_jit_aligned_zeros_is_aligned_and_zeroed(align):
  @numba.njit
  def make(n):
    return aligned_zeros((n, 6), np.float64, align)

  a = make(4)
  assert a.ctypes.data % align == 0
  np.testing.assert_array_equal(a, np.zeros((4, 6)))


@pytest.mark.parametrize("align", ALIGNS)
def test_jit_aligned_full_is_aligned_and_filled(align):
  @numba.njit
  def make(n):
    return aligned_full((n, 6), 2.5, np.float32, align)

  a = make(4)
  assert a.ctypes.data % align == 0
  assert a.dtype == np.float32
  np.testing.assert_array_equal(a, np.full((4, 6), 2.5, np.float32))


def test_jit_aligned_full_without_a_dtype_takes_the_fill_values_type():
  @numba.njit
  def make():
    return aligned_full(3, 7, None, 64), aligned_full(3, 1.5j, None, 64)

  i, c = make()
  assert i.dtype == np.array(7).dtype
  assert c.dtype == np.complex128
  np.testing.assert_array_equal(c, np.full(3, 1.5j))


@pytest.fixture
def nrt_stats():
  """Enable NRT allocation counting, as numba's own MemoryLeakMixin does."""
  from numba.core.registry import cpu_target
  from numba.core.runtime import _nrt_python, rtsys

  rtsys.initialize(cpu_target.target_context)
  _nrt_python.memsys_enable_stats()
  try:
    yield rtsys.get_allocation_stats
  finally:
    _nrt_python.memsys_disable_stats()


def test_jit_arrays_made_in_a_loop_are_all_freed(nrt_stats):
  @numba.njit
  def churn(n):
    total = 0.0
    for i in range(n):
      a = aligned_zeros((i + 1, 3), np.float64, 4096)
      b = aligned_full(i + 1, 1.0, np.float32, 64)
      total += a.sum() + b.sum()
    return total

  churn(1)  # compile outside the counted window
  before = nrt_stats()
  assert churn(100) == sum(range(1, 101))
  after = nrt_stats()
  assert after.alloc - before.alloc == after.free - before.free == 200
  assert after.mi_alloc - before.mi_alloc == after.mi_free - before.mi_free


def test_a_jit_array_returned_to_python_survives_and_is_freed(nrt_stats):
  @numba.njit
  def make(n):
    return aligned_full(n, 3.0, np.float64, 128)

  make(1)
  before = nrt_stats()
  a = make(1000)
  a2 = a[::2]  # a view keeps the allocation alive past `a`
  del a
  assert a2.sum() == 3.0 * 500
  mid = nrt_stats()
  assert mid.alloc - before.alloc == 1
  assert mid.free - before.free == 0
  del a2
  after = nrt_stats()
  assert after.free - before.free == 1


def test_jit_shape_of_mixed_integer_types_is_accepted():
  @numba.njit
  def make(n, m):
    return aligned_empty((n, m, 2), np.float64, 64)

  assert make(np.int8(3), np.uint64(4)).shape == (3, 4, 2)


def test_jit_a_zero_dimension_doesnt_excuse_huge_ones():
  # As numpy: the nonzero dimensions' product must fit, even for an empty array.
  @numba.njit
  def make(n):
    return aligned_empty((n, n, 0), np.float64, 64)

  with pytest.raises(ValueError, match="too big"):
    make(2**40)


def test_jit_an_empty_shape_is_a_typing_error():
  @numba.njit
  def make():
    return aligned_empty((), np.float64, 64)

  with pytest.raises(TypingError, match="at least one dimension"):
    make()


def test_jit_align_above_two_to_the_thirty_raises():
  @numba.njit
  def make(align):
    return aligned_empty(4, np.float64, align)

  with pytest.raises(ValueError, match="at most"):
    make(2**31)
