"""Accuracy and behaviour of ``sincos``.

Errors are measured in ULPs against an mpmath ground truth, never against NumPy:
NumPy's sin and cos are themselves approximations (SVML or the platform libm).
"""

import heapq
import math
import re
import warnings

import numba
import numpy as np
import pytest
from numba import njit
from numba.core.errors import NumbaWarning, TypingError

from rarg_numba_patterns import SINCOS_THRESHOLD_F32, SINCOS_THRESHOLD_F64, sincos

mpmath = pytest.importorskip("mpmath")

DTYPES = [np.float32, np.float64]
THRESHOLDS = {np.float32: SINCOS_THRESHOLD_F32, np.float64: SINCOS_THRESHOLD_F64}


def _sincos_loop(x):
  s = np.empty_like(x)
  c = np.empty_like(x)
  for i in range(x.size):
    s[i], c[i] = sincos(x[i])
  return s, c


_sincos_array = njit(_sincos_loop)
_sincos_array_fastmath = njit(fastmath=True)(_sincos_loop)


@pytest.fixture(params=["ieee", "fastmath"])
def kernel(request):
  """The array loop, compiled for an IEEE caller and for a ``fastmath=True`` one."""
  return _sincos_array_fastmath if request.param == "fastmath" else _sincos_array


def _ulp_errors(x, computed, fn):
  """The error of each ``computed[i]`` against ``fn(x[i])``, in ULPs."""
  finfo = np.finfo(x.dtype)
  min_ulp = mpmath.mpf(float(finfo.smallest_subnormal))
  errors = np.empty(x.size)
  with mpmath.workdps(50):
    for i, (xi, ci) in enumerate(zip(x.tolist(), computed.tolist())):
      exact = fn(mpmath.mpf(xi))
      if exact == 0:
        errors[i] = 0.0 if ci == 0 else np.inf
        continue
      _, exp = mpmath.frexp(exact)
      ulp = max(mpmath.ldexp(1, exp - finfo.nmant - 1), min_ulp)
      errors[i] = float(abs(mpmath.mpf(ci) - exact) / ulp)
  return errors


def _assert_within_one_ulp(kernel, x):
  s, c = kernel(x)
  assert s.dtype == x.dtype and c.dtype == x.dtype
  assert _ulp_errors(x, s, mpmath.sin).max() <= 1.0
  assert _ulp_errors(x, c, mpmath.cos).max() <= 1.0


@pytest.mark.parametrize("dtype", DTYPES)
def test_sincos_is_within_one_ulp_across_the_supported_range(kernel, dtype):
  rng = np.random.default_rng(42)
  threshold = THRESHOLDS[dtype]
  x = np.concatenate(
    [rng.uniform(-threshold, threshold, 4000), rng.uniform(-4.0, 4.0, 4000)]
  )
  _assert_within_one_ulp(kernel, x.astype(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_sincos_is_within_one_ulp_next_to_multiples_of_half_pi(kernel, dtype):
  # x - k*pi/2 cancels hardest for the floats either side of k*pi/2.
  rng = np.random.default_rng(7)
  kmax = int(THRESHOLDS[dtype] / (np.pi / 2))
  ks = np.concatenate([np.arange(1, 65), rng.integers(65, kmax + 1, 1000)])
  with mpmath.workdps(50):
    nearest = np.array([float(k * mpmath.pi / 2) for k in ks]).astype(dtype)
  nearest = np.concatenate([nearest, -nearest])
  x = np.concatenate(
    [nearest, np.nextafter(nearest, dtype(np.inf)), np.nextafter(nearest, -np.inf)]
  )
  _assert_within_one_ulp(kernel, x)


def _closest_to_multiples_of_half_pi(dtype, n):
  """The ``n`` floats up to the threshold closest to a multiple of pi/2, ranked
  by ``|x - k*pi/2|`` and by ``|x - k*pi/2| / x``.

  The search is exact: for every k it finds the float nearest k*pi/2 in integer
  arithmetic, with pi/2 to 256 bits.
  """
  bits = 256
  mant = np.finfo(dtype).nmant + 1
  with mpmath.workprec(bits + 64):
    pio2 = int(mpmath.nint(mpmath.pi / 2 * mpmath.mpf(2) ** bits))
  absolute: list[tuple[int, float]] = []
  relative: list[tuple[float, float]] = []
  for k in range(1, int(THRESHOLDS[dtype] / (math.pi / 2)) + 1):
    y = k * pio2
    shift = y.bit_length() - mant
    m = (y + (1 << (shift - 1))) >> shift
    d = abs((m << shift) - y)
    x = math.ldexp(m, shift - bits)
    for heap, key in ((absolute, -d), (relative, -d / y)):
      if len(heap) < n:
        heapq.heappush(heap, (key, x))
      elif key > heap[0][0]:
        heapq.heapreplace(heap, (key, x))
  x = np.array(sorted({x for _, x in absolute + relative}), dtype)
  return np.concatenate([x, -x])


@pytest.mark.parametrize("dtype", DTYPES)
def test_sincos_is_within_one_ulp_at_the_hardest_reductions(kernel, dtype):
  _assert_within_one_ulp(kernel, _closest_to_multiples_of_half_pi(dtype, 100))


@pytest.mark.parametrize("dtype", DTYPES)
def test_sincos_is_within_one_ulp_for_zero_tiny_and_subnormal_arguments(kernel, dtype):
  finfo = np.finfo(dtype)
  rng = np.random.default_rng(3)
  log_tiny = np.log(float(finfo.smallest_normal))
  x = np.concatenate(
    [
      np.exp(rng.uniform(log_tiny, 0.0, 2000)),
      [
        0.0,
        finfo.smallest_subnormal,
        finfo.smallest_normal,
        finfo.smallest_normal / 3,
      ],
    ]
  ).astype(dtype)
  _assert_within_one_ulp(kernel, np.concatenate([x, -x]))


@pytest.mark.parametrize("dtype", DTYPES)
def test_sincos_is_within_one_ulp_up_to_the_threshold(kernel, dtype):
  threshold = dtype(THRESHOLDS[dtype])
  steps = [np.array([threshold, -threshold], dtype)]
  for _ in range(100):
    steps.append(np.nextafter(steps[-1], dtype(0)))
  _assert_within_one_ulp(kernel, np.concatenate(steps))


@pytest.mark.parametrize("dtype", DTYPES)
def test_sin_keeps_the_sign_of_zero(dtype):
  s, _ = _sincos_array(np.array([0.0, -0.0], dtype))
  assert np.array_equal(np.signbit(s), [False, True])


@pytest.mark.parametrize("dtype", DTYPES)
def test_sincos_can_be_called_on_a_scalar(dtype):
  @njit
  def call(x):
    return sincos(x)

  s, c = call(dtype(0.5))
  # numba boxes the results as Python floats; they must still be dtype values.
  assert dtype(s) == s and dtype(c) == c
  assert _ulp_errors(np.array([0.5], dtype), np.array([s]), mpmath.sin)[0] <= 1.0
  assert _ulp_errors(np.array([0.5], dtype), np.array([c]), mpmath.cos)[0] <= 1.0


@pytest.mark.parametrize("dtype", DTYPES)
def test_sincos_is_nan_beyond_the_threshold_and_for_non_finite_arguments(dtype):
  threshold = dtype(THRESHOLDS[dtype])
  beyond = np.nextafter(threshold, dtype(np.inf))
  finfo = np.finfo(dtype)
  x = np.array(
    [beyond, -beyond, 2 * threshold, finfo.max, np.inf, -np.inf, np.nan], dtype
  )
  s, c = _sincos_array(x)
  assert np.isnan(s).all() and np.isnan(c).all()


@pytest.mark.parametrize("arg", [1, np.complex128(1.0)])
def test_sincos_rejects_non_float_arguments(arg):
  @njit
  def call(x):
    return sincos(x)

  with pytest.raises(TypingError, match="float32 or float64"):
    call(arg)


@pytest.mark.parametrize(
  "dtype, llvm_type", [(np.float32, "float"), (np.float64, "double")]
)
def test_a_loop_calling_sincos_vectorises(kernel, dtype, llvm_type):
  x = np.linspace(-10.0, 10.0, 64, dtype=dtype)
  kernel(x)
  (signature,) = [
    sig for sig in kernel.signatures if sig[0].dtype == numba.from_dtype(dtype)
  ]
  llvm = kernel.inspect_llvm(signature)
  assert re.search(rf"fmul (\w+ )*<\d+ x {llvm_type}>", llvm)


@njit(inline="always")
def _sincos_helper(v):
  return sincos(v)


def _two_call_sites(x, first):
  return sincos(x[0]), sincos(x[1])


def _one_call_in_each_branch(x, first):
  if first:
    r = sincos(x[0])
  else:
    r = sincos(x[1])
  return r, r


def _inlined_helper_called_twice(x, first):
  return _sincos_helper(x[0]), _sincos_helper(x[1])


@pytest.mark.parametrize(
  "shape", [_two_call_sites, _one_call_in_each_branch, _inlined_helper_called_twice]
)
@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
def test_sincos_inlines_at_several_call_sites_without_warnings(shape, first, dtype):
  x = np.array([0.5, -2.0], dtype=dtype)
  # A new dispatcher, so it compiles here, where any warning is an error.
  call = njit(shape)
  with warnings.catch_warnings():
    warnings.simplefilter("error", NumbaWarning)
    a, b = call(x, first)
  expected = _sincos_array(x)
  if shape is _one_call_in_each_branch:
    i = 0 if first else 1
    np.testing.assert_array_equal(np.array(a), np.array(expected)[..., i])
  else:
    np.testing.assert_array_equal(np.array([a, b]).T, np.array(expected))
