"""Accuracy and behaviour of ``exp``.

Errors are measured in ULPs against an mpmath ground truth, never against NumPy:
NumPy's exp is itself an approximation (SVML or the platform libm).
"""

import re
import warnings

import numba
import numpy as np
import pytest
from numba import njit
from numba.core.errors import NumbaWarning, TypingError

from rarg_numba_patterns import exp

mpmath = pytest.importorskip("mpmath")

DTYPES = [np.float32, np.float64]


def _exp_loop(x):
  y = np.empty_like(x)
  for i in range(x.size):
    y[i] = exp(x[i])
  return y


_exp_array = njit(_exp_loop)
_exp_array_fastmath = njit(fastmath=True)(_exp_loop)


@pytest.fixture(params=["ieee", "fastmath"])
def kernel(request):
  """The array loop, compiled for an IEEE caller and for a ``fastmath=True`` one."""
  return _exp_array_fastmath if request.param == "fastmath" else _exp_array


def _finite_range(dtype):
  """The arguments whose exp is finite and non-zero: ``(log(smallest subnormal),
  log(max))``, rounded inwards."""
  finfo = np.finfo(dtype)
  with mpmath.workdps(50):
    lo = mpmath.log(mpmath.mpf(float(finfo.smallest_subnormal)))
    hi = mpmath.log(mpmath.mpf(float(finfo.max)))
  return dtype(float(lo)), dtype(float(hi))


def _ulp_errors(x, computed):
  """The error of each ``computed[i]`` against ``exp(x[i])``, in ULPs.

  Past the overflow boundary, ``inf`` stands for ``2**(emax + 1)``, the value it
  rounds from, and so does any larger exact value, so a result next to the
  boundary is measured like any other.
  """
  finfo = np.finfo(x.dtype)
  min_ulp = mpmath.mpf(float(finfo.smallest_subnormal))
  overflow = mpmath.ldexp(1, finfo.maxexp)
  errors = np.empty(x.size)
  with mpmath.workdps(50):
    for i, (xi, ci) in enumerate(zip(x.tolist(), computed.tolist())):
      exact = min(mpmath.exp(mpmath.mpf(xi)), overflow)
      value = overflow if ci == np.inf else mpmath.mpf(ci)
      _, e = mpmath.frexp(exact)
      ulp = max(mpmath.ldexp(1, e - finfo.nmant - 1), min_ulp)
      errors[i] = float(abs(value - exact) / ulp)
  return errors


@pytest.mark.parametrize("dtype", DTYPES)
def test_exp_can_be_called_on_a_scalar(dtype):
  @njit
  def call(x):
    return exp(x)

  y = call(dtype(0.5))
  # numba boxes the result as a Python float; it must still be a dtype value.
  assert dtype(y) == y
  assert _ulp_errors(np.array([0.5], dtype), np.array([y]))[0] <= 1.0


NP_EXP_SLACK = 1 / 32
"""How many ULPs exp's max error may exceed ``np.exp``'s by.

glibc's float64 exp, which NumPy calls, is all but correctly rounded (about
0.501 ULP on these sweeps). exp's float64 error tops out about 0.01 ULP higher,
from rounding in its polynomial, and closing that gap would cost double-length
arithmetic in the vector loop.
"""


def _assert_within_one_ulp(kernel, x):
  """exp is within 1 ULP on ``x``, and no worse than ``np.exp`` (to the slack).

  Subnormal results are compared with ``np.exp`` only within 1 ULP: exp rounds
  them twice, once in the format's full precision and once into the subnormal.
  """
  y = kernel(x)
  assert y.dtype == x.dtype
  errors = _ulp_errors(x, y)
  assert errors.max() <= 1.0
  normal = np.abs(y) >= np.finfo(x.dtype).smallest_normal
  with np.errstate(over="ignore"):
    np_errors = _ulp_errors(x, np.exp(x))
  bound = max(np_errors[normal].max(initial=0.0), 0.5) + NP_EXP_SLACK
  assert errors[normal].max(initial=0.0) <= bound


@pytest.mark.parametrize("dtype", DTYPES)
def test_exp_is_within_one_ulp_across_the_range(kernel, dtype):
  rng = np.random.default_rng(42)
  lo, hi = _finite_range(dtype)
  x = np.concatenate([rng.uniform(lo, hi, 4000), rng.uniform(-4.0, 4.0, 4000)])
  _assert_within_one_ulp(kernel, x.astype(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_exp_is_within_one_ulp_next_to_multiples_of_half_ln2(kernel, dtype):
  # Odd multiples are where the reduction count k changes; even ones are where r
  # cancels to nearly 0.
  lo, hi = _finite_range(dtype)
  with mpmath.workdps(50):
    half_ln2 = mpmath.ln2 / 2
    js = range(int(lo / half_ln2), int(hi / half_ln2) + 1)
    nearest = np.array([float(j * half_ln2) for j in js]).astype(dtype)
  x = np.concatenate(
    [nearest, np.nextafter(nearest, dtype(np.inf)), np.nextafter(nearest, -np.inf)]
  )
  _assert_within_one_ulp(kernel, x)


@pytest.mark.parametrize("dtype", DTYPES)
def test_exp_is_within_one_ulp_for_zero_and_tiny_arguments(kernel, dtype):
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
        finfo.eps,
        finfo.epsneg,
      ],
    ]
  ).astype(dtype)
  _assert_within_one_ulp(kernel, np.concatenate([x, -x]))


def _steps(x, toward, n=200):
  """``x`` and the ``n`` floats after it, toward ``toward``, both ways."""
  steps = [np.array([x, x], x.dtype)]
  for _ in range(n):
    steps.append(
      np.array(
        [np.nextafter(steps[-1][0], toward), np.nextafter(steps[-1][1], -toward)],
        x.dtype,
      )
    )
  return np.concatenate(steps)


@pytest.mark.parametrize("dtype", DTYPES)
def test_exp_is_within_one_ulp_at_the_overflow_boundary(kernel, dtype):
  _, hi = _finite_range(dtype)
  _assert_within_one_ulp(kernel, _steps(hi, dtype(np.inf)))


@pytest.mark.parametrize("dtype", DTYPES)
def test_exp_is_within_one_ulp_where_results_turn_subnormal_and_vanish(kernel, dtype):
  finfo = np.finfo(dtype)
  lo, _ = _finite_range(dtype)
  normal = dtype(np.log(float(finfo.smallest_normal)))
  x = np.concatenate([_steps(lo, dtype(-np.inf)), _steps(normal, dtype(-np.inf))])
  _assert_within_one_ulp(kernel, x)


@pytest.mark.parametrize("dtype", DTYPES)
def test_exp_overflows_to_inf(kernel, dtype):
  finfo = np.finfo(dtype)
  _, hi = _finite_range(dtype)
  beyond = np.nextafter(hi, dtype(np.inf))
  x = np.array([np.nextafter(beyond, dtype(np.inf)), 2 * hi, 1e4, finfo.max], dtype)
  assert (kernel(x) == np.inf).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_exp_underflows_to_zero_far_below_the_range(kernel, dtype):
  finfo = np.finfo(dtype)
  lo, _ = _finite_range(dtype)
  huge = 1e300 if dtype is np.float64 else 1e30
  x = np.array([2 * lo, -1e4, -huge, -finfo.max], dtype)
  y = kernel(x)
  assert np.array_equal(y, np.zeros_like(y)) and not np.signbit(y).any()


@pytest.mark.parametrize("dtype", DTYPES)
def test_exp_of_non_finite_arguments(dtype):
  y = _exp_array(np.array([np.nan, -np.inf, np.inf], dtype))
  assert np.isnan(y[0]) and y[1] == 0.0 and y[2] == np.inf


@pytest.mark.parametrize("arg", [1, np.complex128(1.0)])
def test_exp_rejects_non_float_arguments(arg):
  @njit
  def call(x):
    return exp(x)

  with pytest.raises(TypingError, match="float32 or float64"):
    call(arg)


@pytest.mark.parametrize(
  "dtype, llvm_type", [(np.float32, "float"), (np.float64, "double")]
)
def test_a_loop_calling_exp_vectorises(kernel, dtype, llvm_type):
  x = np.linspace(-10.0, 10.0, 64, dtype=dtype)
  kernel(x)
  (signature,) = [
    sig for sig in kernel.signatures if sig[0].dtype == numba.from_dtype(dtype)
  ]
  llvm = kernel.inspect_llvm(signature)
  assert re.search(rf"fmul (\w+ )*<\d+ x {llvm_type}>", llvm)


@njit(inline="always")
def _exp_helper(v):
  return exp(v)


def _two_call_sites(x, first):
  return exp(x[0]), exp(x[1])


def _one_call_in_each_branch(x, first):
  if first:
    r = exp(x[0])
  else:
    r = exp(x[1])
  return r, r


def _inlined_helper_called_twice(x, first):
  return _exp_helper(x[0]), _exp_helper(x[1])


@pytest.mark.parametrize(
  "shape", [_two_call_sites, _one_call_in_each_branch, _inlined_helper_called_twice]
)
@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
def test_exp_inlines_at_several_call_sites_without_warnings(shape, first, dtype):
  x = np.array([0.5, -2.0], dtype=dtype)
  # A new dispatcher, so it compiles here, where any warning is an error.
  call = njit(shape)
  with warnings.catch_warnings():
    warnings.simplefilter("error", NumbaWarning)
    a, b = call(x, first)
  expected = _exp_array(x)
  if shape is _one_call_in_each_branch:
    i = 0 if first else 1
    np.testing.assert_array_equal(np.array(a), np.array(expected)[..., i])
  else:
    np.testing.assert_array_equal(np.array([a, b]).T, np.array(expected))
