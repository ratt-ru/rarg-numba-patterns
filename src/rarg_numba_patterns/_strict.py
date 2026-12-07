"""Float intrinsics that keep IEEE semantics in ``fastmath=True`` callers.

Shared by the vectorisable maths functions, :mod:`rarg_numba_patterns.sincos` and
:mod:`rarg_numba_patterns.exp`.

Numba's fastmath pass flags every float instruction that has no flags. The strict
ops carry ``arcp``, which only affects division, so the pass skips them and they
keep IEEE semantics even in a ``fastmath=True`` caller. LLVM reassociates only
between instructions that both allow it, so they also fence off their operands.
Error-free transformations, such as Cody–Waite reduction and two_diff, depend on
that.

The impls choose between values with :func:`select`, never a conditional
expression, so they can be inlined at several call sites in one function.
"""

from __future__ import annotations

from llvmlite import ir
from numba.core import types
from numba.extending import intrinsic

STRICT = ("arcp",)


def _strict_binop(name: str):
  @intrinsic
  def op(typingctx, a, b):
    if not isinstance(a, types.Float) or a != b:
      return None

    def codegen(context, builder, signature, args):
      return getattr(builder, name)(*args, flags=STRICT)

    return a(a, b), codegen

  return op


strict_add = _strict_binop("fadd")
strict_sub = _strict_binop("fsub")
strict_mul = _strict_binop("fmul")


@intrinsic
def strict_two_diff(typingctx, a, b):
  """``a - b`` and its exact rounding error, as strict ops."""
  if not isinstance(a, types.Float) or a != b:
    return None

  def codegen(context, builder, signature, args):
    a, b = args
    s = builder.fsub(a, b, flags=STRICT)
    bb = builder.fsub(a, s, flags=STRICT)
    av = builder.fadd(s, bb, flags=STRICT)
    e = builder.fadd(
      builder.fsub(a, av, flags=STRICT),
      builder.fsub(bb, b, flags=STRICT),
      flags=STRICT,
    )
    return context.make_tuple(builder, signature.return_type, (s, e))

  return types.UniTuple(a, 2)(a, b), codegen


@intrinsic
def select(typingctx, cond, a, b):
  """``a if cond else b`` as a single LLVM ``select``, with no branch.

  Numba lowers a conditional expression to branches joined by a phi node. When an
  ``inline="always"`` impl that has two or more of them is inlined twice into one
  function, numba emits ``NumbaIRAssumptionWarning``
  (https://github.com/numba/numba/issues/9489). The maths impls use this instead.
  Both ``a`` and ``b`` are always evaluated. Numba's fastmath pass leaves
  ``select`` unflagged.
  """
  if not isinstance(cond, types.Boolean) or a != b:
    return None

  def codegen(context, builder, signature, args):
    return builder.select(*args)

  return a(cond, a, b), codegen


def horner(coeffs: tuple[float, ...]):
  """An intrinsic evaluating ``coeffs``, in ascending powers of ``z``, by Horner.

  The loop is unrolled at compile time. Its ops are ordinary ones, so a fastmath
  caller may contract them into FMAs.
  """

  @intrinsic
  def poly(typingctx, z):
    if not isinstance(z, types.Float):
      return None

    def codegen(context, builder, signature, args):
      (z,) = args
      acc = ir.Constant(z.type, coeffs[-1])
      for c in reversed(coeffs[:-1]):
        acc = builder.fadd(builder.fmul(acc, z), ir.Constant(z.type, c))
      return acc

    return z(z), codegen

  return poly
