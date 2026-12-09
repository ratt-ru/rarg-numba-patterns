"""This module contains code for some simple atomic spinlocks

See the discussion here
https://numba.discourse.group/t/phi-node-error-when-creating-a-while-loop-for-an-atomic-spinlock/3046
"""

import ctypes
import os

from llvmlite import binding, ir
from numba.core import cgutils, types
from numba.core.errors import RequireLiteralValue, TypingError
from numba.extending import intrinsic

if os.name == "posix":
  YIELD_FUNCTION = "sched_yield"
elif os.name == "nt":
  YIELD_FUNCTION = "SwitchToThread"
else:
  raise NotImplementedError(f"atomic locks on OS {os.name}")

# Reads of a held lock before a waiter starts yielding to the OS. Kept short:
# spinning longer made contended locks slower, not faster, in scripts/bench_mutex.py.
SPINS_BEFORE_YIELD = 4

_ARCH = binding.get_process_triple().split("-")[0]

if not hasattr(ctypes.CDLL(None), YIELD_FUNCTION):
  raise ImportError(
    f"{YIELD_FUNCTION} not found in the default OS system libraries. "
    f"atomic locks are not supported on this platform"
  )


def _emit_spin_hint(builder):
  """Tell the CPU this thread is spin-waiting, where the CPU has such a hint.

  It frees execution resources for a sibling hyperthread and saves power while
  the lock is held.
  """
  if _ARCH in {"x86_64", "i386", "i486", "i586", "i686"}:
    name, args = "llvm.x86.sse2.pause", []
  elif _ARCH in {"aarch64", "arm64"}:
    # HINT #1 is the AArch64 YIELD instruction
    name, args = "llvm.aarch64.hint", [ir.Constant(ir.IntType(32), 1)]
  else:
    return

  fnty = ir.FunctionType(ir.VoidType(), [a.type for a in args])
  builder.call(cgutils.get_or_insert_function(builder.module, fnty, name), args)


def _emit_lock_op(context, builder, operation, ptr, lock_type):
  """Emit IR for a lock or unlock operation on an already-resolved pointer.

  Locking is test-and-test-and-set. A failed ``cmpxchg`` drops into a loop that
  reads the lock with a relaxed load, so waiters share its cache line instead of
  taking it exclusively, and retries the ``cmpxchg`` only when the lock reads
  free. After ``SPINS_BEFORE_YIELD`` reads of a held lock, every further read
  is followed by an OS yield, for when threads outnumber cores.
  """

  llvm_lock_type = context.get_value_type(lock_type.dtype)
  align = context.get_abi_alignment(llvm_lock_type)
  unlocked = ir.Constant(llvm_lock_type, 0)

  if operation.literal_value == "unlock":
    builder.store_atomic(unlocked, ptr, ordering="release", align=align)
    return ir.Constant(ir.IntType(1), 1)

  spin_type = ir.IntType(32)
  yield_fn = cgutils.get_or_insert_function(
    builder.module, ir.FunctionType(ir.IntType(32), []), YIELD_FUNCTION
  )

  try_block = builder.append_basic_block(name="lock.try")
  wait_block = builder.append_basic_block(name="lock.wait")
  spin_block = builder.append_basic_block(name="lock.spin")
  yield_block = builder.append_basic_block(name="lock.yield")
  end_block = builder.append_basic_block(name="lock.end")

  start_block = builder.block
  builder.branch(try_block)

  # Try to take the lock. The spin count carries over a failed attempt, so a
  # waiter that keeps losing the race still falls back to yielding.
  with builder.goto_block(try_block):
    try_spins = builder.phi(spin_type, name="lock.try.spins")
    result = builder.cmpxchg(
      ptr,
      unlocked,
      ir.Constant(llvm_lock_type, 1),
      ordering="acquire",
      failordering="monotonic",
    )
    acquired = builder.extract_value(result, 1)
    builder.cbranch(acquired, end_block, wait_block)

  # Read the lock without claiming its cache line, until it reads free.
  with builder.goto_block(wait_block):
    wait_spins = builder.phi(spin_type, name="lock.wait.spins")
    value = builder.load_atomic(ptr, ordering="monotonic", align=align)
    is_free = builder.icmp_unsigned("==", value, unlocked)
    builder.cbranch(is_free, try_block, spin_block)

  with builder.goto_block(spin_block):
    _emit_spin_hint(builder)
    next_spins = builder.add(wait_spins, spin_type(1))
    exhausted = builder.icmp_unsigned(">=", next_spins, spin_type(SPINS_BEFORE_YIELD))
    builder.cbranch(exhausted, yield_block, wait_block)

  # Come back one short of the budget, so every further read of a held lock
  # yields again, and the count can't overflow.
  with builder.goto_block(yield_block):
    builder.call(yield_fn, [])
    builder.branch(wait_block)

  try_spins.add_incoming(spin_type(0), start_block)
  try_spins.add_incoming(wait_spins, wait_block)
  wait_spins.add_incoming(try_spins, try_block)
  wait_spins.add_incoming(next_spins, spin_block)
  wait_spins.add_incoming(spin_type(SPINS_BEFORE_YIELD - 1), yield_block)

  builder.position_at_end(end_block)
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
  ``operation`` is the literal string ``"lock"`` or ``"unlock"``. ``"lock"`` waits
  until the lock is free and then holds it. It spins at first, then yields to the
  OS if the wait goes on.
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

  ``"lock"`` waits until the cell is free and then holds it. It spins at first,
  then yields to the OS if the wait goes on. ``"unlock"`` releases it. Both
  return ``True``. Every lock taken must be released by the same thread, and a
  thread that locks a cell it already holds waits forever.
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
