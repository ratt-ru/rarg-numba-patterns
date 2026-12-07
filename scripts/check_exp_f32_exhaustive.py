"""Check float32 ``exp`` on every float32 whose exp isn't trivially 0 or inf.

Run it from the repo root, after changing ``exp`` or regenerating its constants:

  uv run --group dev python scripts/check_exp_f32_exhaustive.py

It scans every float32 with ``|x| <= 110``, past where exp underflows to 0 and
overflows to inf, both signs. The reference is libm's float64 ``exp`` of the same
argument. Its error, under 1 float64 ULP, is below 2**-28 float32 ULPs, so it
can't hide a float32 error over 1 ULP. An infinite result counts as ``2**128``,
the value it rounds from, as does any larger exact value. Results in the
subnormal range are measured in the subnormal spacing. The script reports the
largest error and where it occurs, and exits non-zero if any error exceeds 1 ULP.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
from numba import njit, prange

from rarg_numba_patterns import exp

CHUNK = 1 << 20
LIMIT = np.float32(110.0)
OVERFLOW = 2.0**128


@njit(inline="always")
def _ulp_error(computed, exact):
  """``|computed - exact|`` in float32 ULPs of ``exact``."""
  exact = min(exact, OVERFLOW)
  value = OVERFLOW if computed == math.inf else np.float64(computed)
  if exact == 0.0:
    return 0.0 if value == 0.0 else math.inf
  _, e = math.frexp(exact)
  return abs(value - exact) / math.ldexp(1.0, max(e - 24, -149))


@njit(parallel=True)
def _scan(first_bits, last_bits):
  """The max error, and its argument, over a range of bit patterns."""
  nchunks = (last_bits - first_bits) // CHUNK + 1
  worst = np.zeros(nchunks)
  where = np.zeros(nchunks, np.float32)
  for chunk in prange(nchunks):
    start = first_bits + chunk * CHUNK
    stop = min(start + CHUNK, last_bits + 1)
    x = np.arange(start, stop, dtype=np.uint32).view(np.float32)
    for i in range(x.size):
      err = _ulp_error(exp(x[i]), math.exp(np.float64(x[i])))
      if err > worst[chunk]:
        worst[chunk], where[chunk] = err, x[i]
  return worst, where


def main() -> int:
  last = int(np.array(LIMIT).view(np.uint32))
  sign = 1 << 31
  ranges = {"+": (0, last), "-": (sign, sign | last)}
  failed = False
  for name, (first, stop) in ranges.items():
    t = time.perf_counter()
    worst, where = _scan(first, stop)
    elapsed = time.perf_counter() - t
    print(f"{name}x: {stop - first + 1} floats in {elapsed:.0f}s")
    i = int(np.argmax(worst))
    err, at = worst[i], where[i]
    print(f"  exp: max error {err:.4f} ULP at x = {at!r} ({float(at).hex()})")
    failed |= not err <= 1.0
  print("FAIL: an error exceeds 1 ULP" if failed else "OK: every error is <= 1 ULP")
  return int(failed)


if __name__ == "__main__":
  sys.exit(main())
