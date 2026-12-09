"""Allocate stack arrays in jitted code, and aligned heap arrays anywhere.

:func:`aligned_empty`, :func:`aligned_zeros` and :func:`aligned_full` mirror
``np.empty``, ``np.zeros`` and ``np.full``, but align the array's data to
``align`` bytes, normally ``host.cache_line``. numba aligns the arrays it
allocates to 32 bytes and numpy to 16. They work from Python and from jitted
code. Use them for heap scratch that vector loops sweep, such as lane buffers. When
threads each take a slab along a leading axis, make that axis's stride a whole
number of cache lines too, so every slab starts on a line and no two threads share
one.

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

import operator
from typing import Any

import numpy as np
from llvmlite import ir
from numba.core import cgutils, types
from numba.core.errors import TypingError
from numba.extending import intrinsic, overload, register_jitable
from numba.np.arrayobj import populate_array
from numba.np.numpy_support import as_dtype

from rarg_numba_patterns._jit import jit_only

__all__ = [
  "MAX_ALIGN",
  "STACK_ARRAY_MAX_BYTES",
  "aligned_empty",
  "aligned_full",
  "aligned_zeros",
  "stack_empty",
  "stack_full",
  "stack_zeros",
]

STACK_ARRAY_MAX_BYTES = 64 * 1024
"""The largest stack array, in bytes. Larger requests raise ``TypingError``."""

MAX_ALIGN = 2**30
"""The largest ``align`` an aligned heap array takes, in bytes."""

_MAX_NBYTES = np.iinfo(np.intp).max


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
  raise jit_only("stack_empty")


def stack_zeros(shape: Any, dtype: Any, align: int | None = None) -> Any:
  """Return a stack array of ``shape`` and ``dtype``, filled with zeros.

  Takes the same arguments as :func:`stack_empty`.
  """
  raise jit_only("stack_zeros")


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
  raise jit_only("stack_full")


def aligned_empty(shape: Any, dtype: Any, align: int) -> np.ndarray:
  """Return an uninitialised C-contiguous heap array whose data is aligned to
  ``align`` bytes.

  From Python, it slices an over-allocated numpy buffer. In jitted code, it is
  numba's own ``np.empty`` allocation with ``align`` in place of 32 bytes.

  Args:
    shape: an integer, or a tuple of them.
    dtype: a NumPy scalar type (``np.float32``) or ``np.dtype``; in jitted code,
      a numeric or boolean one.
    align: the alignment of the data in bytes, a power of two, usually
      ``host.cache_line``. Anything smaller than the dtype's natural alignment
      gives the natural alignment.

  Raises:
    ValueError: if ``align`` isn't a power of two or is above
      :data:`MAX_ALIGN`, if a dimension is negative, or if ``shape`` is empty. In
      jitted code a bad ``align`` raises at run time, even when it is a literal,
      and an empty ``shape`` is a ``TypingError``.
  """
  dtype = np.dtype(dtype)
  if np.ndim(shape) == 0:
    shape = (operator.index(shape),)
  else:
    shape = tuple(operator.index(d) for d in shape)
  if not shape:
    raise ValueError("shape must have at least one dimension")
  align = operator.index(align)
  _check_align(align)
  align = max(align, dtype.alignment)
  nbytes = _heap_nbytes(shape, dtype.itemsize)
  raw = np.empty(nbytes + align, np.uint8)
  offset = -raw.ctypes.data % align
  return raw[offset : offset + nbytes].view(dtype).reshape(shape)


def aligned_zeros(shape: Any, dtype: Any, align: int) -> np.ndarray:
  """Return an aligned heap array filled with zeros.

  Takes the same arguments as :func:`aligned_empty`.
  """
  a = aligned_empty(shape, dtype, align)
  a[...] = 0
  return a


def aligned_full(shape: Any, fill_value: Any, dtype: Any, align: int) -> np.ndarray:
  """Return an aligned heap array filled with ``fill_value``.

  Args:
    shape: as for :func:`aligned_empty`.
    fill_value: a numeric or boolean scalar, cast to ``dtype``.
    dtype: as for :func:`aligned_empty`. ``None`` takes the type of
      ``fill_value``. Unlike :func:`stack_full`'s it has no default, so that
      ``align`` can stay required and in the same position.
    align: as for :func:`aligned_empty`.
  """
  if dtype is None:
    dtype = np.array(fill_value).dtype
  a = aligned_empty(shape, dtype, align)
  a[...] = fill_value
  return a


@register_jitable
def _is_power_of_two(n: int) -> bool:
  return n >= 1 and not n & (n - 1)


@register_jitable
def _check_align(align: int) -> None:
  if not _is_power_of_two(align):
    raise ValueError("align must be a power of two")
  if align > MAX_ALIGN:
    raise ValueError("align must be at most 2**30")


@register_jitable
def _heap_nbytes(dims, itemsize):
  """The size of a C array of ``dims``, checked for negative dimensions and for
  overflow. As in numpy, the product of the nonzero dimensions must fit, even
  when a zero dimension makes the array empty."""
  nbytes, size = itemsize, itemsize
  for d in dims:
    if d < 0:
      raise ValueError("negative dimensions are not allowed")
    if d != 0:
      if size > _MAX_NBYTES // d:
        raise ValueError("array is too big")
      size *= d
    nbytes *= d
  return nbytes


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
  if not _is_power_of_two(value):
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


def _heap_ndim(shape: Any) -> int:
  if isinstance(shape, types.Integer):
    return 1
  if not (
    isinstance(shape, types.BaseTuple)
    and all(isinstance(d, types.Integer) for d in shape)
  ):
    raise TypingError(f"shape must be an integer or a tuple of them, got {shape}")
  if len(shape) == 0:
    raise TypingError("shape must have at least one dimension")
  return len(shape)


@intrinsic
def _intp_dims(typingctx, shape):
  """``shape``, an integer or a tuple of integers of any types, as intps."""
  dims_ty = types.UniTuple(types.intp, _heap_ndim(shape))

  def codegen(context, builder, signature, args):
    shape_ty = signature.args[0]
    if isinstance(shape_ty, types.Integer):
      values, tys = [args[0]], [shape_ty]
    else:
      values, tys = cgutils.unpack_tuple(builder, args[0]), list(shape_ty)
    dims = [context.cast(builder, v, t, types.intp) for v, t in zip(values, tys)]
    return context.make_tuple(builder, dims_ty, dims)

  return dims_ty(shape), codegen


@intrinsic
def _aligned_alloc(typingctx, dims, dtype, nbytes, align):
  """An array of shape ``dims`` whose data is a fresh NRT allocation of ``nbytes``
  aligned to ``align``: numba's own ``np.empty``, with ``align`` in place of 32."""
  arrty = types.Array(_resolve_dtype(dtype), len(dims), "C")

  def codegen(context, builder, signature, args):
    shape = cgutils.unpack_tuple(builder, args[0])
    align = context.cast(builder, args[3], signature.args[3], types.uint32)
    meminfo = context.nrt.meminfo_alloc_aligned(builder, args[2], align)

    elem = context.get_data_type(arrty.dtype)
    itemsize = context.get_constant(types.intp, context.get_abi_sizeof(elem))
    strides, stride = [], itemsize
    for d in reversed(shape):
      strides.insert(0, stride)
      stride = builder.mul(stride, d)

    ary = context.make_array(arrty)(context, builder)
    populate_array(
      ary,
      data=builder.bitcast(
        context.nrt.meminfo_data(builder, meminfo), elem.as_pointer()
      ),
      shape=shape,
      strides=strides,
      itemsize=itemsize,
      meminfo=meminfo,
    )
    return ary._getvalue()

  return arrty(dims, dtype, types.intp, align), codegen


@overload(aligned_empty)
def _overload_aligned_empty(shape, dtype, align):
  _heap_ndim(shape)
  # A literal align that isn't a power of two can't be a TypingError here: numba
  # retries the overload with the literal dropped, so _check_align reports it.
  if not isinstance(align, types.Integer):
    raise TypingError(f"align must be an integer, got {align}")
  np_dtype = as_dtype(_resolve_dtype(dtype))
  itemsize, natural_align = np_dtype.itemsize, np_dtype.alignment

  def impl(shape, dtype, align):
    _check_align(align)
    dims = _intp_dims(shape)
    nbytes = _heap_nbytes(dims, itemsize)
    return _aligned_alloc(dims, dtype, nbytes, max(align, natural_align))

  return impl


@overload(aligned_zeros)
def _overload_aligned_zeros(shape, dtype, align):
  def impl(shape, dtype, align):
    a = aligned_empty(shape, dtype, align)
    a.fill(0)
    return a

  return impl


@overload(aligned_full)
def _overload_aligned_full(shape, fill_value, dtype, align):
  value_type = types.unliteral(fill_value)
  if not isinstance(value_type, (types.Number, types.Boolean)):
    raise TypingError(
      f"fill_value must be a numeric or boolean scalar, got {value_type}"
    )
  fill_type = as_dtype(value_type).type if _is_none(dtype) else None

  if fill_type is None:

    def impl(shape, fill_value, dtype, align):
      a = aligned_empty(shape, dtype, align)
      a.fill(fill_value)
      return a

  else:

    def impl(shape, fill_value, dtype, align):
      a = aligned_empty(shape, fill_type, align)
      a.fill(fill_value)
      return a

  return impl
