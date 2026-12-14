=========
Changelog
=========

All notable changes to this project will be documented in this file.

The format is based on `Keep a Changelog <https://keepachangelog.com/en/1.1.0/>`_,
and this project adheres to `Semantic Versioning <https://semver.org/spec/v2.0.0.html>`_.

Unreleased
==========

0.0.8
=====

Added
-----

- A ``Datum`` holding a tuple can fill a ``LiteralStructRef`` field, so a
  StructRef can specialise on a tuple such as an array's dimension names.
- ``aligned_empty``, ``aligned_zeros`` and ``aligned_full``: heap arrays whose
  data is aligned to ``align`` bytes, normally ``host.cache_line``, from Python
  or jitted code. numba aligns its arrays to 32 bytes and numpy to 16 (:pr:`19`)
- ``HostDescription.cache_line``, the host's cache line size in bytes, which
  kernels can align buffers and pad shared data to as a compile-time constant.
  It is always a power of two. ``detect_host()`` reports it on Linux and macOS;
  elsewhere, or when it can't be determined, it is 64, which is also the default
  for a ``HostDescription`` built by hand (:pr:`18`)

Changed
-------

- ``lock_array_op`` and ``lock_int_op`` are faster when many threads contend for
  one lock (:pr:`20`)
- ``cache_line`` comes after ``l2`` in ``HostDescription``, so code that passes
  ``l3`` or ``l3_total`` by position must pass them by keyword instead (:pr:`18`)
- Kernels whose configuration holds a ``HostDescription`` are compiled again,
  once, after upgrading, because the cache line size is part of their cache key (:pr:`18`)

0.0.7
=====

Fixed
-----

- A jitted function that calls ``sincos`` or ``exp`` at more than one call site,
  including in both branches of an ``if`` or through an inlined helper called
  twice, no longer emits ``NumbaIRAssumptionWarning`` when it compiles
  (:pr:`17`)

0.0.6
=====

Added
-----

- ``exp(x)`` returns ``exp(x)`` for a float32 or float64 scalar in jitted code. A
  loop that calls it vectorises, and the result is within 1 ULP of the exact value
  over the whole range, in ``fastmath=True`` functions too. Results too large for
  the format are ``inf`` and results too small even for a subnormal are ``0``,
  however far out ``x`` is. Subnormal results are rounded twice, so they are less
  accurate than normal ones, though still within 1 ULP, and they may flush to zero.
  ``exp(nan)`` is NaN, ``exp(-inf)`` is 0 and ``exp(inf)`` is inf, except in
  ``fastmath=True`` functions, where non-finite arguments give unspecified results
  (:pr:`16`)

0.0.5
=====

Added
-----

- ``sincos(x)`` returns ``(sin(x), cos(x))`` for a float32 or float64 scalar in
  jitted code. A loop that calls it vectorises, and each result is within 1 ULP of
  the exact value, in ``fastmath=True`` functions too. It supports
  ``|x| <= SINCOS_THRESHOLD_F64`` (about 1.6e6) for float64 and
  ``|x| <= SINCOS_THRESHOLD_F32`` (about 6.4e3) for float32: reduce larger
  arguments first. Beyond the threshold, and for infinities and NaN, both results
  are NaN, except in ``fastmath=True`` functions, where they are unspecified
  (:pr:`14`)

Changed
-------

- ``requires-python`` now caps Python at ``<4.0`` instead of ``<3.15``, so the
  package installs on Python 3.15, which numba 0.68.1 supports (:pr:`15`)

0.0.4
=====

Added
-----

- ``atomic_lock``, ``lock_int_op`` and ``lock_array_op`` are now exported from
  ``rarg_numba_patterns.concurrency``. ``lock_array_op`` locks or unlocks one cell
  of an integer array from jitted code, spinning and yielding to the OS until the
  cell is free (:pr:`12`)

Fixed
-----

- ``lock_array_op`` now works on multi-dimensional and non-contiguous lock arrays.
  Before, multi-dimensional arrays failed to compile and strided arrays locked the
  wrong cell (:pr:`12`)

0.0.3
=====

Added
-----

- The pre-commit hooks now run in CI, through the reusable ``precommit.yml``
  workflow. ``deploy`` gates on them alongside the test suite, so a tagged
  release cannot publish with the lint and type gate red (:pr:`4`)
- ``HostDescription`` and ``detect_host()`` describe the CPU a kernel runs on:
  SIMD bytes, and per-core and total cache sizes rounded down to powers of
  two. Carried in a kernel's configuration, they let it derive block sizes as
  compile-time constants, and each distinct host compiles and caches separately
  (:pr:`8`)
- ``KernelConfiguration``, a frozen dataclass base for a kernel's compile-time
  configuration passed as a ``Datum``, with ``configuration()`` to read it in an
  ``@overload`` and ``threads()`` to set numba's thread count around a parallel
  call (:pr:`8`)
- ``stack_empty``, ``stack_zeros`` and ``stack_full`` allocate NumPy-style
  arrays on the calling function's stack from jitted code, aligned to a given
  number of bytes. Shapes must be compile-time integer literals, and arrays are
  limited to ``STACK_ARRAY_MAX_BYTES``. An array is valid only until the
  function that created it returns (:pr:`11`)

Changed
-------

- mypy no longer runs in ``strict`` mode. numba's ``@intrinsic``,
  ``@overload_method`` and ``@njit`` decorators are untyped, so strict mode
  flagged every decorated function and every lowering closure (:pr:`4`)
- Pre-commit hook revisions updated, and the deprecated ``ruff`` hook id
  renamed to ``ruff-check``. ruff 0.16 widens its default rule set, which
  brings assorted lint and formatting changes with it (:pr:`4`)

Fixed
-----

- The ``mypy`` pre-commit hook failed on every run, so the commit gate never
  passed. ``python_version`` was pinned below the 3.12 that numpy's stubs
  require, and the hook resolved none of the project's dependencies, leaving
  every numpy symbol as ``Any`` (:pr:`4`)
- ``load_data``, ``store_data`` and ``accumulate_data`` read and wrote the
  wrong elements for ``axis=-1`` when the data tuple was shorter than the
  index. Negative axes are now counted from the end of the array, and
  out-of-range axes raise a ``TypingError`` (:pr:`7`)

0.0.2
=====

Added
-----

- ``store_data`` intrinsic, the write counterpart of ``load_data``, which stores
  a tuple of values into an array at a given axis and index using plain
  assignment (:pr:`2`)

0.0.1
=====

- Initial release.
