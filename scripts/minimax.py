"""Minimax fitting and source formatting shared by the constant generators.

``scripts/gen_sincos_coeffs.py`` and ``scripts/gen_exp_coeffs.py`` import it. Every
function is deterministic mpmath arithmetic, so the generated modules are
reproducible byte for byte.
"""

from __future__ import annotations

import mpmath
from mpmath import mpf

GRID = 2000
"""Points in the dense grid on which the Remez exchange looks for extrema."""


def round_to(x: mpf, bits: int) -> mpf:
  """Round ``x`` to ``bits`` significant bits, to nearest."""
  with mpmath.workprec(bits):
    return +x


def horner(coeffs: list[mpf], z: mpf) -> mpf:
  acc = mpf(0)
  for c in reversed(coeffs):
    acc = acc * z + c
  return acc


def chebyshev_points(a: mpf, b: mpf, n: int) -> list[mpf]:
  """``n`` Chebyshev extrema on ``[a, b]``, ascending, endpoints included."""
  return [
    (a + b) / 2 - (b - a) / 2 * mpmath.cos(mpmath.pi * i / (n - 1)) for i in range(n)
  ]


def remez(f, w, a: mpf, b: mpf, degree: int) -> tuple[list[mpf], mpf]:
  """Minimise ``max |w(z) * (f(z) - p(z))|`` over ``[a, b]``, ``p`` of ``degree``.

  Returns the coefficients of ``p`` in ascending powers and the max weighted error.
  """
  grid = chebyshev_points(a, b, GRID)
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
    err = [wg[i] * (fg[i] - horner(coeffs, grid[i])) for i in range(GRID)]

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


def weighted_error(f, w, coeffs: list[mpf], a: mpf, b: mpf) -> mpf:
  return max(
    abs(w(z) * (f(z) - horner(coeffs, z))) for z in chebyshev_points(a, b, GRID)
  )


def fit(f, w, a: mpf, b: mpf, mant: int, target_bits: int, max_degree: int):
  """The lowest-degree fit whose coefficients, rounded to ``mant`` bits, have a max
  weighted error of at most ``2**-target_bits`` on ``[a, b]``.

  Returns the rounded coefficients and their max weighted error.
  """
  target = mpf(2) ** -target_bits
  for degree in range(max_degree + 1):
    coeffs, _ = remez(f, w, a, b, degree)
    rounded = [round_to(c, mant) for c in coeffs]
    error = weighted_error(f, w, rounded, a, b)
    if error <= target:
      return rounded, error
  raise RuntimeError(f"no fit of degree <= {max_degree} reaches 2**-{target_bits}")


def literal(x: mpf) -> str:
  """``x``, a value of a binary float format no wider than float64, as source."""
  value = float(x)
  assert mpf(value) == x, f"{x} isn't a float64"
  return repr(value)


def tuple_literal(values: list[mpf], indent: int = 0) -> str:
  pad = " " * indent
  items = "".join(f"{pad}  {literal(v)},\n" for v in values)
  return f"(\n{items}{pad})"


def log2_str(x: mpf) -> str:
  return f"{float(mpmath.log(x, 2)):.1f}"
