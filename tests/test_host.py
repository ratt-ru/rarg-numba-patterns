import os
import platform
import subprocess
import sys

import pytest

from rarg_numba_patterns import host
from rarg_numba_patterns.host import (
  HostDescription,
  _cache_line,
  _floor_pow2,
  _linux_cache_line,
  _linux_caches,
  _parse_cpu_list,
  _parse_size,
  _simd_bytes,
  detect_host,
)

KB = 1024
MB = 1024 * KB


@pytest.mark.parametrize(
  "n,expected",
  [(1, 1), (32 * KB, 32 * KB), (48 * KB, 32 * KB), (1280 * KB, MB), (12 * MB, 8 * MB)],
)
def test_floor_pow2_rounds_down(n, expected):
  assert _floor_pow2(n) == expected


def test_floor_pow2_rejects_zero():
  with pytest.raises(ValueError):
    _floor_pow2(0)


@pytest.mark.parametrize(
  "text,expected", [("48K\n", 48 * KB), ("1280K", 1280 * KB), ("12M", 12 * MB)]
)
def test_parse_size(text, expected):
  assert _parse_size(text) == expected


def test_parse_cpu_list():
  assert _parse_cpu_list("0-3,8\n") == [0, 1, 2, 3, 8]


@pytest.mark.parametrize(
  "features,expected",
  [
    ({"sse2", "avx", "avx2", "avx512f"}, 64),
    ({"sse2", "avx", "avx2"}, 32),
    ({"sse2"}, 16),
    ({"neon"}, 16),
    (set(), 16),
  ],
)
def test_simd_bytes_takes_the_widest_feature(features, expected):
  assert _simd_bytes(frozenset(features)) == expected


def _write_cpu(root, cpu, core, caches, line=64):
  """caches: (level, type, size, shared_cpu_list[, coherency_line_size]) per
  index, with line as the default coherency_line_size"""
  topology = root / f"cpu{cpu}" / "topology"
  topology.mkdir(parents=True)
  (topology / "physical_package_id").write_text("0\n")
  (topology / "core_id").write_text(f"{core}\n")
  for i, (level, kind, size, shared, *rest) in enumerate(caches):
    index = root / f"cpu{cpu}" / "cache" / f"index{i}"
    index.mkdir(parents=True)
    (index / "level").write_text(f"{level}\n")
    (index / "type").write_text(f"{kind}\n")
    (index / "size").write_text(f"{size}\n")
    (index / "shared_cpu_list").write_text(f"{shared}\n")
    (index / "coherency_line_size").write_text(f"{rest[0] if rest else line}\n")


@pytest.fixture
def hybrid_sysfs(tmp_path):
  """One performance core with SMT siblings 0-1, and efficiency cores 2-5 sharing
  an L2. All six CPUs share a 12M L3."""
  for cpu in (0, 1):
    _write_cpu(
      tmp_path,
      cpu,
      core=0,
      caches=[
        (1, "Data", "48K", "0-1"),
        (1, "Instruction", "64K", "0-1"),
        (2, "Unified", "1280K", "0-1"),
        (3, "Unified", "12M", "0-5"),
      ],
    )
  for cpu in range(2, 6):
    _write_cpu(
      tmp_path,
      cpu,
      core=cpu,
      caches=[
        (1, "Data", "32K", str(cpu)),
        (2, "Unified", "2M", "2-5"),
        (3, "Unified", "12M", "0-5"),
      ],
    )
  return tmp_path


def test_linux_caches_takes_the_smallest_per_core_share(hybrid_sysfs):
  # L2: 1280K on the performance core, 2M / 4 on the efficiency cores. L3: 12M
  # shared by 5 cores, since SMT siblings count once.
  l1d, l2, l3, l3_total = _linux_caches(hybrid_sysfs, tuple(range(6)))
  assert (l1d, l2, l3, l3_total) == (32 * KB, 512 * KB, 12 * MB // 5, 12 * MB)


def test_linux_caches_follows_affinity(hybrid_sysfs):
  l1d, l2, l3, l3_total = _linux_caches(hybrid_sysfs, (0, 1))
  assert (l1d, l2, l3, l3_total) == (48 * KB, 1280 * KB, 12 * MB // 5, 12 * MB)


def test_linux_caches_without_l3(tmp_path):
  _write_cpu(
    tmp_path, 0, core=0, caches=[(1, "Data", "32K", "0"), (2, "Unified", "1M", "0")]
  )
  assert _linux_caches(tmp_path, (0,)) == (32 * KB, MB, None, None)


def test_linux_caches_needs_l1d_and_l2(tmp_path):
  _write_cpu(tmp_path, 0, core=0, caches=[(1, "Data", "32K", "0")])
  with pytest.raises(ValueError):
    _linux_caches(tmp_path, (0,))


@pytest.fixture
def mixed_line_sysfs(tmp_path):
  """Three CPUs whose data caches have 64, 128 and 32 byte lines"""
  for cpu, line in enumerate((64, 128, 32)):
    _write_cpu(
      tmp_path, cpu, core=cpu, caches=[(1, "Data", "32K", str(cpu))], line=line
    )
  return tmp_path


def test_linux_cache_line_takes_the_largest(mixed_line_sysfs):
  assert _linux_cache_line(mixed_line_sysfs, (0, 1, 2)) == 128


def test_linux_cache_line_follows_affinity(mixed_line_sysfs):
  assert _linux_cache_line(mixed_line_sysfs, (0, 2)) == 64


def test_linux_cache_line_ignores_instruction_caches(tmp_path):
  caches = [(1, "Data", "32K", "0", 64), (1, "Instruction", "32K", "0", 256)]
  _write_cpu(tmp_path, 0, core=0, caches=caches)
  assert _linux_cache_line(tmp_path, (0,)) == 64


def test_cache_line_on_linux_reads_sysfs(mixed_line_sysfs):
  assert _cache_line("Linux", (0, 1, 2), mixed_line_sysfs) == 128


@pytest.mark.parametrize("sysctl,expected", [(128, 128), (None, 64), (96, 64)])
def test_cache_line_on_macos_reads_sysctl(monkeypatch, tmp_path, sysctl, expected):
  values = {"hw.cachelinesize": sysctl}
  monkeypatch.setattr(host, "_sysctl", values.get)
  assert _cache_line("Darwin", None, tmp_path) == expected


@pytest.mark.parametrize("line", [0, 96])
def test_cache_line_not_a_power_of_two_falls_back_to_64(tmp_path, line):
  _write_cpu(tmp_path, 0, core=0, caches=[(1, "Data", "32K", "0")], line=line)
  assert _cache_line("Linux", (0,), tmp_path) == 64


def test_cache_line_missing_from_sysfs_falls_back_to_64(tmp_path):
  _write_cpu(tmp_path, 0, core=0, caches=[(1, "Data", "32K", "0")], line=128)
  (tmp_path / "cpu0" / "cache" / "index0" / "coherency_line_size").unlink()
  assert _cache_line("Linux", (0,), tmp_path) == 64


def test_cache_line_elsewhere_is_64(tmp_path):
  assert _cache_line("Windows", None, tmp_path) == 64


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS only")
def test_detect_host_reads_the_macos_cache_line():
  out = subprocess.run(
    ["sysctl", "-n", "hw.cachelinesize"], capture_output=True, text=True, check=True
  )
  assert detect_host().cache_line == int(out.stdout)


def _is_pow2(n):
  return n > 0 and n & (n - 1) == 0


def test_detect_host_rounds_to_powers_of_two():
  host = detect_host()
  assert host.simd_bytes in (16, 32, 64)
  sizes = [host.cache_line, host.l1d, host.l2, host.l3, host.l3_total]
  assert all(_is_pow2(s) for s in sizes if s is not None)


def test_detect_host_is_memoised():
  assert detect_host() is detect_host()


def test_host_description_cache_line_defaults_to_64():
  assert HostDescription(simd_bytes=32, l1d=32 * KB, l2=MB).cache_line == 64


def test_host_description_is_hashable_and_compares_by_value():
  a = HostDescription(simd_bytes=32, l1d=32 * KB, l2=MB)
  b = HostDescription(simd_bytes=32, l1d=32 * KB, l2=MB)
  assert a == b and hash(a) == hash(b)


@pytest.mark.skipif(platform.machine() not in ("x86_64", "AMD64"), reason="x86 only")
def test_generic_cpu_name_gives_baseline_vectors():
  code = "from rarg_numba_patterns import detect_host; print(detect_host().simd_bytes)"
  env = {**os.environ, "NUMBA_CPU_NAME": "generic"}
  out = subprocess.run(
    [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
  )
  assert out.stdout.strip() == "16"
