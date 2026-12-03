"""This module contains code for some simple atomic spinlocks

See the discussion here
https://numba.discourse.group/t/phi-node-error-when-creating-a-while-loop-for-an-atomic-spinlock/3046
"""

import ctypes
import os

from llvmlite import ir
from numba.core import cgutils, types
from numba.core.errors import RequireLiteralValue, TypingError
from numba.extending import intrinsic

if os.name == "posix":
  YIELD_FUNCTION = "sched_yield"
elif os.name == "nt":
  YIELD_FUNCTION = "SwitchToThread"
else:
  raise NotImplementedError(f"atomic locks on OS {os.name}")

if not hasattr(ctypes.CDLL(None), YIELD_FUNCTION):
  raise ImportError(
    f"{YIELD_FUNCTION} not found in the default OS system libraries. "
    f"atomic locks are not supported on this platform"
  )


def _emit_lock_op(context, builder, operation, ptr, lock_type):
  """Emit IR for a lock or unlock operation on an already-resolved pointer."""

  llvm_lock_type = context.get_value_type(lock_type.dtype)

  ll_index_type = context.get_value_type(types.int64)

  if operation.literal_value == "unlock":
    builder.store_atomic(
      ir.Constant(llvm_lock_type, 0),
      ptr,
      ordering="release",
      align=context.get_abi_alignment(llvm_lock_type),
    )
    return ir.Constant(ir.IntType(1), 1)

  # Spin until the lock is acquired
  loop_cond = builder.append_basic_block(name="lock.while.cond")
  loop_body = builder.append_basic_block(name="lock.while.body")
  loop_end = builder.append_basic_block(name="lock.while.end")

  # Get the OS yield function
  try:
    sched_yield = builder.module.globals[YIELD_FUNCTION]
  except KeyError:
    sched_yield_fnty = ir.FunctionType(ir.IntType(32), [])
    sched_yield = ir.Function(builder.module, sched_yield_fnty, name=YIELD_FUNCTION)

  start_block = builder.block
  builder.branch(loop_cond)

  with builder.goto_block(loop_cond):
    count_phi = builder.phi(ll_index_type, name="lock.while.index")
    xchng_result = builder.cmpxchg(
      ptr,
      ir.Constant(llvm_lock_type, 0),
      ir.Constant(llvm_lock_type, 1),
      ordering="acquire",
      failordering="acquire",
    )
    success = builder.extract_value(xchng_result, 1)
    pred = builder.icmp_signed("==", success, success.type(1))
    builder.cbranch(pred, loop_end, loop_body)

  with builder.goto_block(loop_body):
    next_count = builder.add(count_phi, count_phi.type(1))
    builder.call(sched_yield, [])
    branch_block = builder.block
    builder.branch(loop_cond)

  count_phi.add_incoming(count_phi.type(0), start_block)
  count_phi.add_incoming(next_count, branch_block)

  builder.position_at_end(loop_end)
  return ir.Constant(ir.IntType(1), 1)


@intrinsic(prefer_literal=True)
def atomic_lock(typingctx, lock_type):
  """Create one unlocked lock, from jitted code, and return a pointer to it.

  ``lock_type`` is an integer dtype or type, such as ``np.dtype(np.int32)``. Pass
  the pointer to ``lock_int_op``. The lock is valid only until the function that
  created it returns.
  """

  if not isinstance(lock_type, (types.NumberClass, types.DType)):
    raise TypingError(f"{lock_type} is not a NumberClass or DType")

  def codegen(context, builder, signature, args):
    llvm_lock_type = context.get_value_type(lock_type.dtype)
    ptr = cgutils.alloca_once(builder, llvm_lock_type)
    builder.store(ir.Constant(llvm_lock_type, 0), ptr)
    return ptr

  return types.CPointer(lock_type.dtype)(lock_type), codegen


@intrinsic(prefer_literal=True)
def lock_int_op(typingctx, lock: types.CPointer, operation: types.StringLiteral):
  """Atomically lock or unlock the lock at a pointer, from jitted code.

  ``lock`` is a pointer to an integer, such as one from ``atomic_lock``, and
  ``operation`` is the literal string ``"lock"`` or ``"unlock"``. ``"lock"`` spins
  until the lock is free, yielding to the OS between attempts, and then holds it.
  ``"unlock"`` releases it. Both return ``True``.
  """
  if not isinstance(operation, types.StringLiteral) or operation.literal_value not in {
    "lock",
    "unlock",
  }:
    raise RequireLiteralValue(
      f"'operation' {operation} must be a StringLiteral set to either lock or unlock"
    )

  if not (isinstance(lock, types.CPointer) and isinstance(lock.dtype, types.Integer)):
    raise TypingError(f"lock {lock} must be an CPointer to an integer")

  sig = types.bool(lock, operation)

  def codegen(context, builder, signature, args):
    lock, _ = args
    lock_type, _ = signature.args
    return _emit_lock_op(context, builder, operation, lock, lock_type)

  return sig, codegen


@intrinsic(prefer_literal=True)
def lock_array_op(
  typingctx, lock: types.Array, idx: types.UniTuple, operation: types.StringLiteral
):
  """Atomically lock or unlock one cell of an integer array, from jitted code.

  ``lock`` is an integer array of locks, all initially zero (unlocked). ``idx`` is
  a tuple with one integer per dimension of ``lock``, and ``operation`` is the
  literal string ``"lock"`` or ``"unlock"``.

  ``"lock"`` spins until the cell is free, yielding to the OS between attempts,
  and then holds it. ``"unlock"`` releases it. Both return ``True``. Every lock
  taken must be released by the same thread, and a thread that locks a cell it
  already holds waits forever.
  """
  if not isinstance(operation, types.StringLiteral) or operation.literal_value not in {
    "lock",
    "unlock",
  }:
    raise RequireLiteralValue(
      f"'operation' {operation} must be a StringLiteral set to either lock or unlock"
    )

  if not isinstance(lock, types.Array) or not isinstance(lock.dtype, types.Integer):
    raise TypingError(f"lock {lock} must be an Array of integers")

  if (
    not isinstance(idx, types.UniTuple)
    or not isinstance(idx.dtype, types.Integer)
    or len(idx) != lock.ndim
  ):
    raise TypingError(f"idx {idx} must be a Tuple of length {lock.ndim} integers")

  sig = types.bool(lock, idx, operation)

  def codegen(context, builder, signature, args):
    lock, idx, _ = args
    lock_type, idx_type, _ = signature.args
    lock_array = context.make_array(lock_type)(context, builder, lock)
    native_idx = [builder.extract_value(idx, i) for i in range(len(idx_type))]
    out_ptr = cgutils.get_item_pointer(
      context, builder, lock_type, lock_array, native_idx, wraparound=False
    )
    return _emit_lock_op(context, builder, operation, out_ptr, lock_type)

  return sig, codegen
