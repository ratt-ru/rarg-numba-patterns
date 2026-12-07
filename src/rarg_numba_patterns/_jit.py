"""Helpers shared by the jit-only public functions."""


def jit_only(name: str) -> NotImplementedError:
  """The error a jit-only function raises when called from Python."""
  return NotImplementedError(f"{name} can only be called from jitted code")
