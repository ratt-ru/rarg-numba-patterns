"""Check float32 ``sincos`` on every float32 up to its threshold.

Run it from the repo root, after changing ``sincos`` or regenerating its constants:

  uv run --group dev python scripts/check_sincos_f32_exhaustive.py

The reference is libm's float64 ``sin`` and ``cos`` of the same argument. Their
error, under 1 float64 ULP, is below 2**-28 float32 ULPs, so it can't hide a
float32 error over 1 ULP. The script scans both signs, reports the largest error
and where it occurs, and exits non-zero if any error exceeds 1 ULP.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
from numba import njit, prange

from rarg_numba_patterns import SINCOS_THRESHOLD_F32, sincos

CHUNK = 1 << 20


@njit(inline="always")
def _ulp_error(computed, exact):
  """``|computed - exact|`` in float32 ULPs of ``exact``."""
  if exact == 0.0:
    return 0.0 if computed == 0.0 else math.inf
  _, e = math.frexp(exact)
  return abs(np.float64(computed) - exact) / math.ldexp(1.0, max(e - 24, -149))


@njit(parallel=True)
def _scan(first_bits, last_bits):
  """The max sin and cos errors, and their arguments, over a range of bit patterns."""
  nchunks = (last_bits - first_bits) // CHUNK + 1
  worst = np.zeros((nchunks, 2))
  where = np.zeros((nchunks, 2), np.float32)
  for chunk in prange(nchunks):
    start = first_bits + chunk * CHUNK
    stop = min(start + CHUNK, last_bits + 1)
    x = np.arange(start, stop, dtype=np.uint32).view(np.float32)
    for i in range(x.size):
      s, c = sincos(x[i])
      xd = np.float64(x[i])
      es = _ulp_error(s, math.sin(xd))
      ec = _ulp_error(c, math.cos(xd))
      if es > worst[chunk, 0]:
        worst[chunk, 0], where[chunk, 0] = es, x[i]
      if ec > worst[chunk, 1]:
        worst[chunk, 1], where[chunk, 1] = ec, x[i]
  return worst, where


def main() -> int:
  threshold = np.float32(SINCOS_THRESHOLD_F32)
  last = int(np.array(threshold).view(np.uint32))
  sign = 1 << 31
  ranges = {"+": (0, last), "-": (sign, sign | last)}
  failed = False
  for name, (first, stop) in ranges.items():
    t = time.perf_counter()
    worst, where = _scan(first, stop)
    elapsed = time.perf_counter() - t
    print(f"{name}x: {stop - first + 1} floats in {elapsed:.0f}s")
    for col, fn in enumerate(("sin", "cos")):
      i = int(np.argmax(worst[:, col]))
      err, at = worst[i, col], where[i, col]
      print(f"  {fn}: max error {err:.4f} ULP at x = {at!r} ({float(at).hex()})")
      failed |= not err <= 1.0
  print("FAIL: an error exceeds 1 ULP" if failed else "OK: every error is <= 1 ULP")
  return int(failed)


if __name__ == "__main__":
  sys.exit(main())
