# rarg-numba-patterns: general-purpose numba intrinsics and literals patterns

[ratt-ru/rarg-numba-patterns](https://github.com/ratt-ru/rarg-numba-patterns) provides
reusable low-level building blocks for numba `@njit` code: intrinsics, literal
types, and atomic-lock primitives shared across RARG codebases.

## Layout

- [`intrinsics.py`](src/rarg_numba_patterns/intrinsics.py): `@intrinsic`
  helpers and their `@overload_method` wrappers.
  - `load_data` / `store_data` / `accumulate_data` read, write, and `+=` a
    tuple of values along one axis of an array, at a compile-time-literal `ndata`
    and `axis`.
  - `field_ptr` / `item_ptr` return `CPointer`s into a record field or an array
    element (exposed as `.field_ptr(...)` / `.item_ptr(...)` methods).
  - `atomic_rmw_intrinsic` lowers to llvmlite's `atomic_rmw`, exposed as the
    `.atomic_rmw(op, value, ordering)` method on `CPointer`.
- [`literals.py`](src/rarg_numba_patterns/literals.py): passing arbitrary Python
  objects into jitted code as compile-time literals. `Schema`/`SchemaLiteral`,
  `Datum`/`DatumLiteral` (and the typed subclasses `BooleanDatumLiteral`,
  `IntegerDatumLiteral`, `FloatDatumLiteral` and `StringDatumLiteral`, with
  `lower_cast` to native constants), and
  `LiteralStructRef`, a `StructRef` that specialises on its literal-typed fields.
- [`allocate.py`](src/rarg_numba_patterns/allocate.py): `stack_empty`,
  `stack_zeros` and `stack_full`, NumPy-style arrays whose storage is a
  fixed-size, aligned alloca in the calling function's entry block. Shapes must
  be integer literals, up to `STACK_ARRAY_MAX_BYTES`. Each is an
  `inline="always"` overload over an `@intrinsic`, so the alloca lands in the
  caller's frame; keep it that way. It also has `aligned_empty`,
  `aligned_zeros` and `aligned_full`, heap arrays aligned to a runtime `align`
  in bytes. From Python they slice an over-allocated numpy buffer; in jitted
  code `_aligned_alloc` calls `nrt.meminfo_alloc_aligned`, as numba's own
  `np.empty` does with 32. A literal `align` that isn't a power of two can't be
  a `TypingError`: numba retries the overload with the literal dropped, so the
  run-time check reports it.
- [`host.py`](src/rarg_numba_patterns/host.py): `HostDescription` and
  `detect_host()`, the SIMD bytes, cache line size and power-of-two cache
  sizes of the CPU a kernel runs on. SIMD bytes is the widest vector register
  the instruction set allows, independent of element type; kernels derive their
  lane count from it.
  Scalable vector ISAs (ARM SVE, RISC-V V) have no entry, so those hosts report
  the 16-byte NEON or baseline size.
- [`sincos.py`](src/rarg_numba_patterns/sincos.py): `sincos(x)`, a branch-free
  float32/float64 sin and cos that LLVM vectorises: Cody–Waite reduction, then
  minimax polynomials. Arguments beyond `SINCOS_THRESHOLD_F32` /
  `SINCOS_THRESHOLD_F64` give NaN. The steps that need exact IEEE rounding use
  the `strict_*` intrinsics from [`_strict.py`](src/rarg_numba_patterns/_strict.py),
  which numba's fastmath pass leaves alone, so the 1 ULP guarantee holds in
  `fastmath=True` callers; keep those steps on them. The polynomials are unrolled
  by its `horner` intrinsic. The overload is `inline="always"`: LLVM won't inline
  the separately compiled impl, and a call stops the loop vectorising. The impl
  chooses between values with `_strict.py`'s `select`, never a conditional
  expression: numba warns when an impl with two or more of them is inlined twice
  into one function ([numba#9489](https://github.com/numba/numba/issues/9489)),
  and the tests make that warning an error. Don't add
  recursive `register_jitable` helpers to it; they made the first compile take
  seconds. Its constants are in the generated
  [`_sincos_coeffs.py`](src/rarg_numba_patterns/_sincos_coeffs.py) (see Tooling).
- [`exp.py`](src/rarg_numba_patterns/exp.py): `exp(x)`, a branch-free
  float32/float64 exp that LLVM vectorises, built the same way as `sincos`, on the
  same `_strict.py` intrinsics and with the same `inline="always"` and `select`
  rules. It clamps
  the argument, so it covers the whole range: overflow gives inf and deep
  underflow 0. The `_scale` intrinsic multiplies by `2**k` in two halves built
  from exponent bits, so neither half leaves the normal range. Its constants are
  in the generated [`_exp_coeffs.py`](src/rarg_numba_patterns/_exp_coeffs.py).
- [`kernels.py`](src/rarg_numba_patterns/kernels.py): `KernelConfiguration`, the
  base for a kernel's single compile-time configuration (passed as a `Datum`),
  `configuration()` to read it in an `@overload`, and `threads()` to set numba's
  thread count around a parallel call.
- [`concurrency/mutex.py`](src/rarg_numba_patterns/concurrency/mutex.py):
  `atomic_lock`, `lock_int_op` and `lock_array_op`, test-and-test-and-set
  spinlocks. A waiter reads the lock with relaxed loads and a CPU spin hint, and
  after `SPINS_BEFORE_YIELD` reads of a held lock calls the OS yield function
  (`sched_yield` / `SwitchToThread`) between reads. Keep that budget short:
  longer spinning measured slower under contention. Time changes with
  [`scripts/bench_mutex.py`](scripts/bench_mutex.py). They are
  exported from `rarg_numba_patterns.concurrency`, **not** re-exported from the
  top-level package.

## Conventions

- ruff for formatting and linting: **2-space indent**, line length 88, imports
  sorted by the ruff `I` rules.
- mypy runs in non-strict mode, because numba's decorators are untyped. Still
  type public signatures.
- pytest: one behaviour per test, named for the behaviour; prefer fixtures over
  setup/teardown; keep tests deterministic.

## Testing notes

The tests need no external data. They already work around these numba
gotchas; follow them:

- Test modules that put `assert` inside `@njit` functions carry a
  `PYTEST_DONT_REWRITE` docstring so pytest doesn't rewrite asserts inside numba
  code (see [`test_pointers.py`](tests/test_pointers.py)).
- Call `numba.get_thread_id()` only from functions compiled with
  `parallel=True`. A cached function without `parallel=True` that calls it
  segfaults when it is loaded from cache, unless something in the process has
  already started the threading layer (numba 0.68.1, every threading layer).
  Loading a cached `parallel=True` function starts the threading layer, so the
  call is safe anywhere in its body, inside a `prange` or not.
- Numba cache-debugging env vars must be set **before** numba is imported (see
  `_init_numba_cache_debugging_with_capture` in [`conftest.py`](tests/conftest.py)).

## Tooling

Use `uv` to interact with this package.

- Install: `uv sync`
- Test: `uv run --group dev pytest tests/`
- Pre-commit hooks (ruff, mypy and file hygiene) gate commits; run them before
  proposing a change as done: `uv run --group dev pre-commit run -a`
- Regenerate the `sincos` constants after changing
  [`scripts/gen_sincos_coeffs.py`](scripts/gen_sincos_coeffs.py) (never hand-edit
  `_sincos_coeffs.py`; a test fails when it is stale):
  `uv run --group dev python scripts/gen_sincos_coeffs.py`
  Then rerun the exhaustive float32 check, which takes a few minutes and is too
  slow for the test suite:
  `uv run --group dev python scripts/check_sincos_f32_exhaustive.py`
- `exp` works the same way, with
  [`scripts/gen_exp_coeffs.py`](scripts/gen_exp_coeffs.py) writing
  `_exp_coeffs.py` and `scripts/check_exp_f32_exhaustive.py` checking every
  float32. Both generators share the Remez fit in
  [`scripts/minimax.py`](scripts/minimax.py); after changing it, regenerate both
  and rerun both checks.
- Versioning: tbump (never hand-edit version strings; they live in
  `pyproject.toml` and `__init__.py`): `uv run --group dev tbump <new-version>`.

CI is delegated to the reusable `ratt-ru/rarg-gh-workflows` python-ci workflow;
tagged pushes publish to PyPI via trusted publishing (no API tokens). Update
[`CHANGELOG.rst`](CHANGELOG.rst) for user-visible changes.
