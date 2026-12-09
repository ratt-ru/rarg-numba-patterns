"""General-purpose numba intrinsics and literals patterns"""

from rarg_numba_patterns.allocate import (
  MAX_ALIGN,
  STACK_ARRAY_MAX_BYTES,
  aligned_empty,
  aligned_full,
  aligned_zeros,
  stack_empty,
  stack_full,
  stack_zeros,
)
from rarg_numba_patterns.exp import exp
from rarg_numba_patterns.host import HostDescription, detect_host
from rarg_numba_patterns.intrinsics import (
  accumulate_data,
  atomic_rmw_intrinsic,
  field_ptr,
  item_ptr,
  load_data,
  overload_atomic_rmw,
  overload_field_ptr,
  overload_item_ptr,
  store_data,
)
from rarg_numba_patterns.kernels import KernelConfiguration, configuration, threads
from rarg_numba_patterns.literals import (
  BooleanDatumLiteral,
  Datum,
  DatumLiteral,
  FloatDatumLiteral,
  IntegerDatumLiteral,
  LiteralStructRef,
  Schema,
  SchemaLiteral,
  StringDatumLiteral,
  is_datum_literal,
)
from rarg_numba_patterns.sincos import (
  SINCOS_THRESHOLD_F32,
  SINCOS_THRESHOLD_F64,
  sincos,
)

__all__ = [
  "MAX_ALIGN",
  "SINCOS_THRESHOLD_F32",
  "SINCOS_THRESHOLD_F64",
  "STACK_ARRAY_MAX_BYTES",
  "BooleanDatumLiteral",
  "Datum",
  "DatumLiteral",
  "FloatDatumLiteral",
  "HostDescription",
  "IntegerDatumLiteral",
  "KernelConfiguration",
  "LiteralStructRef",
  "Schema",
  "SchemaLiteral",
  "StringDatumLiteral",
  "accumulate_data",
  "aligned_empty",
  "aligned_full",
  "aligned_zeros",
  "atomic_rmw_intrinsic",
  "configuration",
  "detect_host",
  "exp",
  "field_ptr",
  "is_datum_literal",
  "item_ptr",
  "load_data",
  "overload_atomic_rmw",
  "overload_field_ptr",
  "overload_item_ptr",
  "sincos",
  "stack_empty",
  "stack_full",
  "stack_zeros",
  "store_data",
  "threads",
]

__version__ = "0.0.7"
