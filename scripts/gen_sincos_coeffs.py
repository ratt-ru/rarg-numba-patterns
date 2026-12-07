"""Generate the constants behind ``rarg_numba_patterns.sincos``.

Writes ``src/rarg_numba_patterns/_sincos_coeffs.py``. Run it from the repo root:

  uv run --group dev python scripts/gen_sincos_coeffs.py

For each float type it emits a dict, ``FLOAT64`` or ``FLOAT32``, holding:

- ``pio2``: pi/2 split into Cody–Waite parts. Every part but the last has
  ``mant - kbits`` significant bits, so ``k * part`` is exact for ``|k| < 2**kbits``.
  ``kbits`` and the number of parts are fixed per format below, not derived: four
  parts give enough bits of pi/2 for the reduction's cancellation next to
  multiples of pi/2, which the tests check.
- ``two_over_pi``: 2/pi, for the quadrant count ``k = round(x * 2/pi)``.
- ``threshold``: the largest supported ``|x|``, which keeps ``|k| < 2**kbits``.
- ``sin`` and ``cos``: minimax coefficients, in ascending powers of z = r**2, for
  ``sin(r) = r + r**3 * P_sin(z)`` and ``cos(r) = 1 - z/2 + z**2 * P_cos(z)`` on
  ``|r| <= pi/4`` (plus a small margin). The fit minimises relative error in sin(r)
  and cos(r), and the degree is the smallest whose rounded coefficients reach the
  target error.

The output depends only on mpmath arithmetic at a fixed precision, so it is
reproducible byte for byte.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import mpmath
from mpmath import mpf

OUTPUT = (
  Path(__file__).resolve().parent.parent
  / "src"
  / "rarg_numba_patterns"
  / "_sincos_coeffs.py"
)

DPS = 60
"""Decimal digits of working precision for every mpmath computation."""

GRID = 2000
"""Points in the dense grid on which the Remez exchange looks for extrema."""

MAX_DEGREE = 12


@dataclass(frozen=True)
class FloatFormat:
  name: str
  mant: int
  """Significand bits, including the implicit bit."""
  kbits: int
  """``|k| < 2**kbits`` bounds the quadrant count of a supported argument."""
  parts: int
  """The number of Cody–Waite parts of pi/2."""
  target_bits: int
  """The fitted polynomials' relative error must be at most ``2**-target_bits``."""


# kbits sets each format's threshold, about 2**kbits * pi/2, and trades range for
# precision. All but the last of the pi/2 parts get mant - kbits bits, so a larger
# kbits leaves fewer bits of pi/2 to absorb the cancellation in x - k*pi/2 next to
# a multiple of pi/2.
#
# FLOAT64: kbits = 20 gives 33-bit parts and |x| < ~1.65e6. That's the split and
# cut-off of fdlibm's medium-range reduction (FreeBSD msun, e_rem_pio2.c), which
# switches to Payne–Hanek above it; sincos returns NaN there instead. Four parts
# carry pi/2 to 3*33 + 53 = 152 bits. The worst cancellation below the threshold
# is ~73 bits, at x = 321307.9594422229. tests/test_sincos.py finds the hardest
# cases exactly and checks them.
#
# FLOAT32: kbits = 12, by analogy with FLOAT64; there's no library precedent,
# because float32 libms usually reduce in float64. It gives 12-bit parts,
# |x| < ~6.4e3 (about 1024 turns) and pi/2 to 3*12 + 24 = 60 bits. Near the
# threshold a float32 resolves x only to ~5e-4 rad anyway.
# scripts/check_sincos_f32_exhaustive.py checks every float32 up to it.
FORMATS = (
  FloatFormat("FLOAT64", mant=53, kbits=20, parts=4, target_bits=57),
  FloatFormat("FLOAT32", mant=24, kbits=12, parts=4, target_bits=28),
)

R_MARGIN = mpf(2) ** -10
"""Relative margin on pi/4: rounding in ``x * 2/pi`` can leave |r| a little over it."""


def round_to(x: mpf, bits: int) -> mpf:
  """Round ``x`` to ``bits`` significant bits, to nearest."""
  with mpmath.workprec(bits):
    return +x


def _sin_tail(z: mpf) -> mpf:
  """``(sin(r) - r) / r**3`` for ``z = r**2``."""
  if z == 0:
    return mpf(-1) / 6
  r = mpmath.sqrt(z)
  return (mpmath.sin(r) - r) / (r * z)


def _sin_weight(z: mpf) -> mpf:
  r = mpmath.sqrt(z)
  return r * z / mpmath.sin(r)


def _cos_tail(z: mpf) -> mpf:
  """``(cos(r) - 1 + r**2/2) / r**4`` for ``z = r**2``."""
  if z == 0:
    return mpf(1) / 24
  return (mpmath.cos(mpmath.sqrt(z)) - 1 + z / 2) / (z * z)


def _cos_weight(z: mpf) -> mpf:
  return z * z / mpmath.cos(mpmath.sqrt(z))


def _horner(coeffs: list[mpf], z: mpf) -> mpf:
  acc = mpf(0)
  for c in reversed(coeffs):
    acc = acc * z + c
  return acc


def _chebyshev_points(a: mpf, b: mpf, n: int) -> list[mpf]:
  """``n`` Chebyshev extrema on ``[a, b]``, ascending, endpoints included."""
  return [
    (a + b) / 2 - (b - a) / 2 * mpmath.cos(mpmath.pi * i / (n - 1)) for i in range(n)
  ]


def remez(f, w, a: mpf, b: mpf, degree: int) -> tuple[list[mpf], mpf]:
  """Minimise ``max |w(z) * (f(z) - p(z))|`` over ``[a, b]``, ``p`` of ``degree``.

  Returns the coefficients of ``p`` in ascending powers and the max weighted error.
  """
  grid = _chebyshev_points(a, b, GRID)
  fg = [f(z) for z in grid]
  wg = [w(z) for z in grid]
  m = degree + 2
  ref = [round(i * (GRID - 1) / (m - 1)) for i in range(m)]

  coeffs: list[mpf] = []
  for _ in range(50):
    # p(z_i) + (-1)**i * E / w(z_i) = f(z_i), solved for the coefficients and E.
    A = mpmath.matrix(m, m)
    rhs = mpmath.matrix(m, 1)
    for row, i in enumerate(ref):
      for j in range(degree + 1):
        A[row, j] = grid[i] ** j
      A[row, degree + 1] = (-1) ** row / wg[i]
      rhs[row] = fg[i]
    sol = mpmath.lu_solve(A, rhs)
    coeffs = [sol[j] for j in range(degree + 1)]
    err = [wg[i] * (fg[i] - _horner(coeffs, grid[i])) for i in range(GRID)]

    # The new reference: the largest |error| in each run of constant sign, then
    # the m consecutive runs whose smallest extremum is largest.
    runs: list[int] = []
    for i, e in enumerate(err):
      if runs and (e > 0) == (err[runs[-1]] > 0):
        if abs(e) > abs(err[runs[-1]]):
          runs[-1] = i
      else:
        runs.append(i)
    if len(runs) < m:
      break
    best = max(
      range(len(runs) - m + 1),
      key=lambda s: min(abs(err[i]) for i in runs[s : s + m]),
    )
    new_ref = runs[best : best + m]
    emax = max(abs(e) for e in err)
    emin = min(abs(err[i]) for i in new_ref)
    if new_ref == ref or emax - emin <= emax * mpf(10) ** -6:
      break
    ref = new_ref

  return coeffs, max(abs(e) for e in err)


def _weighted_error(f, w, coeffs: list[mpf], a: mpf, b: mpf) -> mpf:
  return max(
    abs(w(z) * (f(z) - _horner(coeffs, z))) for z in _chebyshev_points(a, b, GRID)
  )


def fit(f, w, fmt: FloatFormat) -> tuple[list[mpf], mpf]:
  """The lowest-degree fit whose coefficients, rounded to ``fmt``, meet its target.

  Returns the rounded coefficients and their max weighted error.
  """
  r_max = mpmath.pi / 4 * (1 + R_MARGIN)
  # The weights vanish at z = 0, so start the interval just above it.
  a, b = r_max**2 * mpf(2) ** -40, r_max**2
  target = mpf(2) ** -fmt.target_bits
  for degree in range(MAX_DEGREE + 1):
    coeffs, _ = remez(f, w, a, b, degree)
    rounded = [round_to(c, fmt.mant) for c in coeffs]
    error = _weighted_error(f, w, rounded, a, b)
    if error <= target:
      return rounded, error
  raise RuntimeError(f"no fit of degree <= {MAX_DEGREE} reaches 2**-{fmt.target_bits}")


def cody_waite(fmt: FloatFormat) -> list[mpf]:
  """pi/2 split into ``fmt.parts`` parts, each exact when multiplied by ``k``."""
  bits = fmt.mant - fmt.kbits
  parts = []
  remainder = mpmath.pi / 2
  for i in range(fmt.parts):
    part = round_to(remainder, fmt.mant if i == fmt.parts - 1 else bits)
    parts.append(part)
    remainder -= part
  return parts


def threshold(fmt: FloatFormat) -> mpf:
  """The largest ``|x|`` that sincos supports for ``fmt``.

  That's the largest float no greater than ``(2**kbits - 1) * pi/2``, so the
  quadrant count ``k = round(x * 2/pi)`` stays below ``2**kbits`` and every
  ``k * part`` of pi/2 is exact. Beyond it the products round, and the reduction's
  error grows with k past the 1 ULP bound, so sincos returns NaN rather than a
  quietly wrong value. The limit stays one quadrant short of ``2**kbits`` because
  rounding in ``x * 2/pi`` can make k one more than the true count.
  """
  limit = (2**fmt.kbits - 1) * mpmath.pi / 2
  with mpmath.workprec(fmt.mant):
    return mpmath.mpf(limit, rounding="d")


def _literal(x: mpf) -> str:
  """``x``, a value of a binary float format no wider than float64, as source."""
  value = float(x)
  assert mpf(value) == x, f"{x} isn't a float64"
  return repr(value)


def _tuple(values: list[mpf], indent: int = 0) -> str:
  pad = " " * indent
  items = "".join(f"{pad}  {_literal(v)},\n" for v in values)
  return f"(\n{items}{pad})"


def _log2(x: mpf) -> str:
  return f"{float(mpmath.log(x, 2)):.1f}"


def generate() -> str:
  """The source of the generated constants module."""
  out = [
    '"""Constants for ``rarg_numba_patterns.sincos``.',
    "",
    "Generated by scripts/gen_sincos_coeffs.py. Do not edit. Regenerate with:",
    "",
    "  uv run --group dev python scripts/gen_sincos_coeffs.py",
    '"""',
    "",
    "from typing import Any",
    "",
  ]
  with mpmath.workdps(DPS):
    for fmt in FORMATS:
      sin_coeffs, sin_err = fit(_sin_tail, _sin_weight, fmt)
      cos_coeffs, cos_err = fit(_cos_tail, _cos_weight, fmt)
      two_over_pi = round_to(2 / mpmath.pi, fmt.mant)
      out += [
        f"# Cody–Waite reduction for |k| < 2**{fmt.kbits}.",
        f"# sin(r) = r + r**3 * P_sin(r**2), relative error 2**{_log2(sin_err)}.",
        (
          "# cos(r) = 1 - r**2/2 + r**4 * P_cos(r**2), relative error "
          f"2**{_log2(cos_err)}."
        ),
        f"{fmt.name}: dict[str, Any] = {{",
        f'  "two_over_pi": {_literal(two_over_pi)},',
        f'  "pio2": {_tuple(cody_waite(fmt), indent=2)},',
        f'  "threshold": {_literal(threshold(fmt))},',
        f'  "sin": {_tuple(sin_coeffs, indent=2)},',
        f'  "cos": {_tuple(cos_coeffs, indent=2)},',
        "}",
        "",
      ]
    out.pop()
  return "\n".join(out).rstrip("\n") + "\n"


def main() -> int:
  OUTPUT.write_text(generate())
  print(f"wrote {OUTPUT}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
