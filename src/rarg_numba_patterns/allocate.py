"""Allocate arrays in jitted code.

:func:`stack_empty`, :func:`stack_zeros` and :func:`stack_full` mirror
``np.empty``, ``np.zeros`` and ``np.full``, but place the array's storage in the
calling function's stack frame rather than on the heap. They can only be called
from jitted code.

A stack array:

- has a shape fixed at compile time: an integer literal, or a tuple of them.
  Compute the shape as Python ints in an ``@overload`` (for example from the
  kernel configuration) and close over it, rather than with arithmetic in the
  jitted body, which doesn't produce literals;
- is C-contiguous, with its data aligned to ``align`` bytes;
- is at most :data:`STACK_ARRAY_MAX_BYTES` bytes; use ``np.empty`` for anything
  bigger;
- is valid only until the calling function returns. It isn't reference counted:
  never return it, or store it anywhere that outlives the call. The exception is
  an ``@njit(inline="always")`` function, which numba inlines into its caller, so
  the array belongs to the caller's frame;
- reuses the same storage each time its call runs, for instance on each pass
  of a loop. :func:`stack_zeros` and :func:`stack_full` refill it every time;
  :func:`stack_empty` leaves the previous pass's values.

Each thread of a ``prange`` loop gets its own storage.
"""

from __future__ import annotations

from typing import Any

from llvmlite import ir
from numba.core import cgutils, types
from numba.core.errors import TypingError
from numba.extending import intrinsic, overload
from numba.np.arrayobj import populate_array

__all__ = ["STACK_ARRAY_MAX_BYTES", "stack_empty", "stack_full", "stack_zeros"]

STACK_ARRAY_MAX_BYTES = 64 * 1024
"""The largest stack array, in bytes. Larger requests raise ``TypingError``."""


def _jit_only(name: str) -> NotImplementedError:
  return NotImplementedError(f"{name} can only be called from jitted code")


def stack_empty(shape: Any, dtype: Any, align: int | None = None) -> Any:
  """Return an uninitialised stack array of ``shape`` and ``dtype``.

  Args:
    shape: an integer literal, or a tuple of them. Dimensions may be zero but not
      negative.
    dtype: a numeric or boolean NumPy scalar type (``np.float32``) or ``np.dtype``.
    align: the alignment of the data in bytes, a literal power of two. ``None``,
      or anything smaller than the dtype's natural alignment, gives the natural
      alignment.

  Raises:
    TypingError: if an argument isn't one of the above, or the array would be
      larger than :data:`STACK_ARRAY_MAX_BYTES`.
  """
  raise _jit_only("stack_empty")


def stack_zeros(shape: Any, dtype: Any, align: int | None = None) -> Any:
  """Return a stack array of ``shape`` and ``dtype``, filled with zeros.

  Takes the same arguments as :func:`stack_empty`.
  """
  raise _jit_only("stack_zeros")


def stack_full(
  shape: Any, fill_value: Any, dtype: Any = None, align: int | None = None
) -> Any:
  """Return a stack array of ``shape``, filled with ``fill_value``.

  Args:
    shape: as for :func:`stack_empty`.
    fill_value: a numeric or boolean scalar, cast to ``dtype``.
    dtype: as for :func:`stack_empty`. ``None`` takes the type of ``fill_value``.
    align: as for :func:`stack_empty`.
  """
  raise _jit_only("stack_full")


def _is_none(ty: Any) -> bool:
  return ty is None or isinstance(ty, (types.NoneType, types.Omitted))


def _resolve_shape(shape: Any) -> tuple[int, ...]:
  if isinstance(shape, types.IntegerLiteral):
    dims = (shape,)
  elif isinstance(shape, types.BaseTuple) and len(shape) > 0:
    dims = tuple(shape)
  else:
    raise TypingError(
      f"shape must be an integer literal or a non-empty tuple of them, got {shape}"
    )
  for d in dims:
    if not isinstance(d, types.IntegerLiteral):
      raise TypingError(
        f"shape dimensions must be integer literals, got {d} in {shape}. Compute "
        f"the shape as Python ints in an @overload and close over it"
      )
    if d.literal_value < 0:
      raise TypingError(f"shape dimensions must not be negative, got {shape}")
  return tuple(d.literal_value for d in dims)


def _resolve_dtype(dtype: Any) -> types.Type:
  if isinstance(dtype, types.NumberClass):
    ty = dtype.instance_type
  elif isinstance(dtype, types.DType):
    ty = dtype.dtype
  else:
    raise TypingError(f"dtype must be a NumPy scalar type or np.dtype, got {dtype}")
  if not isinstance(ty, (types.Number, types.Boolean)):
    raise TypingError(f"dtype must be numeric or boolean, got {ty}")
  return ty


def _resolve_align(align: Any) -> int:
  if _is_none(align):
    return 1
  if not isinstance(align, types.IntegerLiteral):
    raise TypingError(f"align must be an integer literal or None, got {align}")
  value = align.literal_value
  if value < 1 or value & (value - 1):
    raise TypingError(f"align must be a power of two, got {value}")
  return value


def _alloca_array(context, builder, arrty, dims, align):
  """Allocate ``arrty``'s storage in the entry block and build the array."""
  elem = context.get_data_type(arrty.dtype)
  itemsize = context.get_abi_sizeof(elem)
  nelements = 1
  for d in dims:
    nelements *= d
  # Keep the alloca fixed-size and in the entry block: a static alloca can be
  # promoted to registers by LLVM, and isn't re-allocated on each pass of a loop.
  # A zero-length array still gets one element, so its data pointer is valid.
  # Not cgutils.alloca_once: it stores a zeroinitializer to the whole aggregate,
  # which InstCombine takes quadratic time over as the array grows.
  with builder.goto_entry_block():
    storage = builder.alloca(ir.ArrayType(elem, max(nelements, 1)), name="stack_array")
  storage.align = max(align, context.get_abi_alignment(elem))

  strides, stride = [], itemsize
  for d in reversed(dims):
    strides.insert(0, stride)
    stride *= d

  def intp(x):
    return context.get_constant(types.intp, x)

  data = builder.bitcast(storage, elem.as_pointer())
  ary = context.make_array(arrty)(context, builder)
  populate_array(
    ary,
    data=data,
    shape=[intp(d) for d in dims],
    strides=[intp(s) for s in strides],
    itemsize=intp(itemsize),
    meminfo=None,
  )
  return ary, data, nelements, itemsize


def _array_type(shape, dtype):
  dims = _resolve_shape(shape)
  arrty = types.Array(dtype, len(dims), "C")
  nbytes = dtype.bitwidth // 8 if isinstance(dtype, types.Number) else 1
  for d in dims:
    nbytes *= d
  if nbytes > STACK_ARRAY_MAX_BYTES:
    raise TypingError(
      f"a stack array of shape {dims} and dtype {dtype} is {nbytes} bytes, more "
      f"than the {STACK_ARRAY_MAX_BYTES} byte limit. Use np.empty instead"
    )
  return arrty, dims


@intrinsic(prefer_literal=True)
def _stack_empty(typingctx, shape, dtype, align):
  arrty, dims = _array_type(shape, _resolve_dtype(dtype))
  nalign = _resolve_align(align)

  def codegen(context, builder, signature, args):
    ary, _, _, _ = _alloca_array(context, builder, arrty, dims, nalign)
    return ary._getvalue()

  return arrty(shape, dtype, align), codegen


@intrinsic(prefer_literal=True)
def _stack_zeros(typingctx, shape, dtype, align):
  arrty, dims = _array_type(shape, _resolve_dtype(dtype))
  nalign = _resolve_align(align)

  def codegen(context, builder, signature, args):
    ary, data, nelements, itemsize = _alloca_array(
      context, builder, arrty, dims, nalign
    )
    # At the call site, not the entry block, so every call starts zeroed.
    nbytes = context.get_constant(types.intp, nelements * itemsize)
    cgutils.memset(builder, data, nbytes, 0)
    return ary._getvalue()

  return arrty(shape, dtype, align), codegen


@intrinsic(prefer_literal=True)
def _stack_full(typingctx, shape, fill_value, dtype, align):
  value_type = types.unliteral(fill_value)
  if not isinstance(value_type, (types.Number, types.Boolean)):
    raise TypingError(
      f"fill_value must be a numeric or boolean scalar, got {value_type}"
    )
  elem_type = value_type if _is_none(dtype) else _resolve_dtype(dtype)
  arrty, dims = _array_type(shape, elem_type)
  nalign = _resolve_align(align)

  def codegen(context, builder, signature, args):
    ary, data, nelements, _ = _alloca_array(context, builder, arrty, dims, nalign)
    value = context.cast(builder, args[1], signature.args[1], elem_type)
    value = context.get_value_as_data(builder, elem_type, value)
    # At the call site, not the entry block, so every call starts filled.
    n = context.get_constant(types.intp, nelements)
    with cgutils.for_range(builder, n) as loop:
      builder.store(value, builder.gep(data, [loop.index]))
    return ary._getvalue()

  return arrty(shape, fill_value, dtype, align), codegen


# Inlined at IR level, so each intrinsic is lowered in the caller and its storage
# lives in the caller's frame, not in a callee that has already returned.
@overload(stack_empty, inline="always", prefer_literal=True)
def _overload_stack_empty(shape, dtype, align=None):
  def impl(shape, dtype, align=None):
    return _stack_empty(shape, dtype, align)

  return impl


@overload(stack_zeros, inline="always", prefer_literal=True)
def _overload_stack_zeros(shape, dtype, align=None):
  def impl(shape, dtype, align=None):
    return _stack_zeros(shape, dtype, align)

  return impl


@overload(stack_full, inline="always", prefer_literal=True)
def _overload_stack_full(shape, fill_value, dtype=None, align=None):
  def impl(shape, fill_value, dtype=None, align=None):
    return _stack_full(shape, fill_value, dtype, align)

  return impl
