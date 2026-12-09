# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The CPU bandwidth cgroup v2 grants this process: the ``cpu.max`` limit that binds it, and its CFS throttling.

A fact is measured, unlimited, or unmeasured with the reason, and the three never stand in for each other: a host
without cgroup v2 or a cgroup without CFS counters is an unmeasured fact, not an unlimited one and not a zero. Reading
the environment never raises; a fact built against its own state does.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath

__all__ = [
    "CfsCounts",
    "CpuBinding",
    "CpuFact",
    "CpuFactState",
    "Unmeasured",
    "binding_cpu",
    "cgroup_v2_path",
    "own_cgroup_dir",
    "parse_cpu_max",
    "throttled_pct",
]

PROC_SELF_CGROUP = Path("/proc/self/cgroup")
CGROUP_MOUNT = Path("/sys/fs/cgroup")
_CONTROLLERS = "cgroup.controllers"
_UTF8 = "utf-8"
_PERCENT = 100.0


class CpuFactState(str, Enum):
    MEASURED = "measured"
    UNLIMITED = "unlimited"
    UNMEASURED = "unmeasured"


class Unmeasured(str, Enum):
    """Why a CPU fact holds no number."""

    NO_CGROUP_V2 = "no cgroup v2"
    UNREADABLE_CPU_MAX = "unreadable cpu.max"
    NO_CPU_QUOTA = "no cpu quota"
    NO_NR_PERIODS = "no cpu.stat nr_periods"
    ZERO_PERIODS = "zero periods"
    MARK_MISSING = "mark missing"
    EXTERNAL_SERVER = "external server"


@dataclass(frozen=True)
class CpuFact:
    """One CPU fact: ``value`` is set exactly when it is measured, ``reason`` exactly when it is unmeasured."""

    state: CpuFactState
    value: float | None = None
    reason: Unmeasured | None = None

    def __post_init__(self) -> None:
        measured = self.state is CpuFactState.MEASURED
        unmeasured = self.state is CpuFactState.UNMEASURED
        if (self.value is not None) != measured or (self.reason is not None) != unmeasured:
            raise ValueError(f"a {self.state.value} CPU fact holds value {self.value!r} and reason {self.reason!r}")

    @classmethod
    def measured(cls, value: float) -> CpuFact:
        return cls(CpuFactState.MEASURED, value=value)

    @classmethod
    def unlimited(cls) -> CpuFact:
        return cls(CpuFactState.UNLIMITED)

    @classmethod
    def unmeasured(cls, reason: Unmeasured) -> CpuFact:
        return cls(CpuFactState.UNMEASURED, reason=reason)


def cgroup_v2_path(proc_cgroup_text: str) -> PurePosixPath | None:
    """The cgroup v2 path of a ``/proc/<pid>/cgroup`` text, relative to the cgroup mount: its ``0::/path`` line's path
    without the leading ``/``, so ``0::/`` is ``.``. ``None`` without such a line, and for a path with a ``..``, as a
    cgroup outside the reader's cgroup namespace reads."""
    line = next((line for line in proc_cgroup_text.splitlines() if line.startswith("0::")), None)
    if line is None:
        return None
    path = PurePosixPath(line[len("0::") :].lstrip("/"))
    return None if ".." in path.parts else path


def own_cgroup_dir(proc_cgroup: Path = PROC_SELF_CGROUP, mount: Path = CGROUP_MOUNT) -> Path | None:
    """This process's cgroup v2 directory below ``mount``, from its ``0::/path`` line in ``proc_cgroup``.

    ``None`` on a v1 or hybrid host (no v2 line, or no v2 cgroup at that path below ``mount``) and for a path that
    leaves ``mount``, as a cgroup outside this process's cgroup namespace reads.
    """
    try:
        text = proc_cgroup.read_text(encoding=_UTF8)
    except OSError:
        return None
    relative = cgroup_v2_path(text)
    if relative is None:
        return None
    own = mount / relative
    return own if (mount / _CONTROLLERS).is_file() and (own / _CONTROLLERS).is_file() else None


def parse_cpu_max(text: str) -> tuple[int | None, int | None]:
    """``cpu.max``'s quota and period in microseconds: ``max 100000`` is no quota, ``(None, 100000)``; anything that
    is not ``<quota|max> <period>`` reads as ``(None, None)``."""
    parts = text.split()
    if len(parts) != 2 or not parts[1].isdigit():
        return None, None
    return (int(parts[0]) if parts[0].isdigit() else None), int(parts[1])


@dataclass(frozen=True)
class CfsCounts:
    """A cgroup's CFS bandwidth counters from ``cpu.stat``, at one instant."""

    nr_periods: int
    nr_throttled: int


@dataclass(frozen=True)
class CpuBinding:
    """The tightest ``cpu.max`` limit, in CPUs, from this process's cgroup up to the mount, and the cgroup setting it.

    ``cgroup`` is set exactly when ``limit`` is measured: an unlimited or unmeasured limit has no counters to read.
    """

    limit: CpuFact
    cgroup: Path | None

    def __post_init__(self) -> None:
        if (self.cgroup is not None) != (self.limit.state is CpuFactState.MEASURED):
            raise ValueError(f"a {self.limit.state.value} CPU limit names the cgroup {self.cgroup}")

    def counts(self) -> CfsCounts | CpuFact:
        """The binding cgroup's counters now, or the unmeasured fact saying why there are none."""
        if self.cgroup is None:
            unlimited = self.limit.state is CpuFactState.UNLIMITED
            return CpuFact.unmeasured(Unmeasured.NO_CPU_QUOTA) if unlimited else self.limit
        try:
            text = (self.cgroup / "cpu.stat").read_text(encoding=_UTF8)
        except OSError:
            text = ""
        stat = dict(line.split(maxsplit=1) for line in text.splitlines() if len(line.split()) == 2)
        periods, throttled = stat.get("nr_periods", ""), stat.get("nr_throttled", "")
        if not (periods.isdigit() and throttled.isdigit()):
            return CpuFact.unmeasured(Unmeasured.NO_NR_PERIODS)
        return CfsCounts(int(periods), int(throttled))


def _up_to(own: Path, mount: Path) -> Iterator[Path]:
    cgroup = own
    yield cgroup
    while cgroup != mount:
        cgroup = cgroup.parent
        yield cgroup


def binding_cpu(proc_cgroup: Path = PROC_SELF_CGROUP, mount: Path = CGROUP_MOUNT) -> CpuBinding:
    """The CPU limit binding this process: of the cgroups from its own up to ``mount`` that set a quota, the one with
    the smallest ``quota/period``; unlimited when none does. A cgroup above ``mount`` is not visible and not read."""
    own = own_cgroup_dir(proc_cgroup, mount)
    if own is None:
        return CpuBinding(CpuFact.unmeasured(Unmeasured.NO_CGROUP_V2), None)
    limits: list[tuple[float, Path]] = []
    for cgroup in _up_to(own, mount):
        try:
            text = (cgroup / "cpu.max").read_text(encoding=_UTF8)
        except FileNotFoundError:
            continue  # the root cgroup has no cpu.max: it sets no quota
        except OSError:
            return CpuBinding(CpuFact.unmeasured(Unmeasured.UNREADABLE_CPU_MAX), None)
        quota, period = parse_cpu_max(text)
        if not period:
            return CpuBinding(CpuFact.unmeasured(Unmeasured.UNREADABLE_CPU_MAX), None)
        if quota is not None:
            limits.append((quota / period, cgroup))
    if not limits:
        return CpuBinding(CpuFact.unlimited(), None)
    cpus, cgroup = min(limits, key=lambda limit: limit[0])
    return CpuBinding(CpuFact.measured(cpus), cgroup)


def throttled_pct(start: CfsCounts | CpuFact, end: CfsCounts | CpuFact) -> CpuFact:
    """The share of CFS periods between two reads of one cgroup's counters that it was throttled in, in percent."""
    if isinstance(start, CpuFact):
        return start
    if isinstance(end, CpuFact):
        return end
    periods = end.nr_periods - start.nr_periods
    if periods <= 0:
        return CpuFact.unmeasured(Unmeasured.ZERO_PERIODS)
    return CpuFact.measured(_PERCENT * (end.nr_throttled - start.nr_throttled) / periods)
