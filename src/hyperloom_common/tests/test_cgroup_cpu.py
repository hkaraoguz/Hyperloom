# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The binding cgroup v2 CPU limit and its throttling, read from a fake cgroup tree."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest

from hyperloom_common.cgroup_cpu import (
    CfsCounts,
    CpuFact,
    Unmeasured,
    binding_cpu,
    cgroup_v2_path,
    own_cgroup_dir,
    throttled_pct,
)


def _cgroup(directory: Path, cpu_max: str | None = None, cpu_stat: str | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cgroup.controllers").write_text("cpu memory\n", encoding="utf-8")
    if cpu_max is not None:
        (directory / "cpu.max").write_text(cpu_max + "\n", encoding="utf-8")
    if cpu_stat is not None:
        (directory / "cpu.stat").write_text(cpu_stat, encoding="utf-8")
    return directory


def _tree(tmp_path: Path, own: str = "/pod/ctr") -> tuple[Path, Path]:
    """A v2 mount with this process in ``own``; the root has no cpu.max, as a real root cgroup has none."""
    proc = tmp_path / "proc_cgroup"
    proc.write_text(f"0::{own}\n", encoding="utf-8")
    mount = _cgroup(tmp_path / "mount")
    return proc, mount


def _stat(periods: int, throttled: int) -> str:
    return f"usage_usec 1\nnr_periods {periods}\nnr_throttled {throttled}\nthrottled_usec 9\n"


def test_a_quota_on_its_own_cgroup_binds_and_its_counters_give_the_throttled_share(tmp_path: Path) -> None:
    proc, mount = _tree(tmp_path)
    _cgroup(mount / "pod", cpu_max="max 100000")
    ctr = _cgroup(mount / "pod" / "ctr", cpu_max="3200000 100000", cpu_stat=_stat(100, 10))
    binding = binding_cpu(proc, mount)
    assert (binding.limit, binding.cgroup) == (CpuFact.measured(32.0), ctr)
    start = binding.counts()
    (ctr / "cpu.stat").write_text(_stat(300, 50), encoding="utf-8")
    assert throttled_pct(start, binding.counts()) == CpuFact.measured(20.0)


def test_the_tightest_quota_up_to_the_mount_binds(tmp_path: Path) -> None:
    proc, mount = _tree(tmp_path)
    pod = _cgroup(mount / "pod", cpu_max="800000 100000", cpu_stat=_stat(5, 1))
    _cgroup(mount / "pod" / "ctr", cpu_max="3200000 100000")
    binding = binding_cpu(proc, mount)
    assert (binding.limit, binding.cgroup) == (CpuFact.measured(8.0), pod)
    assert binding.counts() == CfsCounts(5, 1)


def test_no_quota_anywhere_is_unlimited_and_has_no_throttling_to_measure(tmp_path: Path) -> None:
    proc, mount = _tree(tmp_path)
    _cgroup(mount / "pod", cpu_max="max 100000")
    _cgroup(mount / "pod" / "ctr", cpu_max="max 100000", cpu_stat=_stat(0, 0))
    binding = binding_cpu(proc, mount)
    assert binding.limit == CpuFact.unlimited()
    assert binding.counts() == CpuFact.unmeasured(Unmeasured.NO_CPU_QUOTA)


@pytest.mark.parametrize(
    "proc_text",
    ["12:cpu,cpuacct:/docker/abc\n", "0::/../elsewhere\n"],
    ids=["v1: no 0:: line", "outside the namespace"],
)
def test_without_a_visible_v2_cgroup_every_fact_is_unmeasured(tmp_path: Path, proc_text: str) -> None:
    proc, mount = _tree(tmp_path)
    proc.write_text(proc_text, encoding="utf-8")
    binding = binding_cpu(proc, mount)
    assert binding.limit == CpuFact.unmeasured(Unmeasured.NO_CGROUP_V2)
    assert throttled_pct(binding.counts(), binding.counts()) == CpuFact.unmeasured(Unmeasured.NO_CGROUP_V2)


def test_the_v2_path_is_the_0_line_relative_to_the_mount() -> None:
    assert cgroup_v2_path("12:memory:/old\n0::/a/b\n") == PurePosixPath("a/b")
    assert cgroup_v2_path("0::/\n") == PurePosixPath(".")
    assert cgroup_v2_path("12:memory:/old\n") is None
    assert cgroup_v2_path("0::/a/../../b\n") is None


def test_a_hybrid_host_whose_mount_is_no_v2_cgroup_has_none(tmp_path: Path) -> None:
    proc = tmp_path / "proc_cgroup"
    proc.write_text("0::/user.slice\n", encoding="utf-8")
    mount = tmp_path / "mount"
    (mount / "user.slice").mkdir(parents=True)  # v1 tmpfs: no cgroup.controllers anywhere
    assert own_cgroup_dir(proc, mount) is None
    assert own_cgroup_dir(tmp_path / "no-proc", mount) is None


def test_a_cpu_stat_without_cfs_counters_is_unmeasured(tmp_path: Path) -> None:
    proc, mount = _tree(tmp_path, own="/")
    (mount / "cpu.max").write_text("200000 100000\n", encoding="utf-8")
    (mount / "cpu.stat").write_text("usage_usec 1\nuser_usec 1\n", encoding="utf-8")
    binding = binding_cpu(proc, mount)
    assert (binding.limit, binding.cgroup) == (CpuFact.measured(2.0), mount)
    assert binding.counts() == CpuFact.unmeasured(Unmeasured.NO_NR_PERIODS)


def test_no_period_between_two_reads_is_unmeasured_not_zero() -> None:
    assert throttled_pct(CfsCounts(7, 2), CfsCounts(7, 2)) == CpuFact.unmeasured(Unmeasured.ZERO_PERIODS)


def test_a_fact_whose_value_contradicts_its_state_is_refused() -> None:
    with pytest.raises(ValueError, match="unlimited CPU fact holds value 4"):
        CpuFact(CpuFact.unlimited().state, value=4)
