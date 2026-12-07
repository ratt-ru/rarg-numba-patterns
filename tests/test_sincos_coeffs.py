"""The committed sincos constants are what the generator produces."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("mpmath")

ROOT = Path(__file__).resolve().parent.parent
GENERATOR = ROOT / "scripts" / "gen_sincos_coeffs.py"


def test_generated_coefficients_are_up_to_date(monkeypatch):
  spec = importlib.util.spec_from_file_location("gen_sincos_coeffs", GENERATOR)
  assert spec is not None and spec.loader is not None
  generator = importlib.util.module_from_spec(spec)
  # The generator imports scripts/minimax.py, as it does when run as a script.
  monkeypatch.syspath_prepend(str(GENERATOR.parent))
  # dataclasses looks the module up in sys.modules while the script executes.
  monkeypatch.setitem(sys.modules, spec.name, generator)
  spec.loader.exec_module(generator)
  assert generator.generate() == generator.OUTPUT.read_text(), (
    "src/rarg_numba_patterns/_sincos_coeffs.py is stale; regenerate it with "
    "`uv run --group dev python scripts/gen_sincos_coeffs.py`"
  )
