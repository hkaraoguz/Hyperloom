# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The host CPU facts of the session baseline: held once its throttling measured, then carried by the orchestrator's
context and every specialist's hardware section."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.orchestrator.actions.executors.benchmark_result import extract_benchmark_measurement
from hyperloom.orchestrator.loop._baseline_promotion import BaselinePromotionMixin
from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.orchestrator.prompts.specialist_prompt_builder import build_specialist_prompts
from hyperloom.orchestrator.specialists.domains import get_domain
from hyperloom.orchestrator.specialists.prompt_inputs import SpecialistPromptInputs
from hyperloom.orchestrator.specialists.runner import _workload_prompt_fields
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom_common.cgroup_cpu import CpuFact, Unmeasured
from inference_suite.contracts import CpuSummary

from .conftest import make_coordinator
from .test_round_folder import _run_dir

_THROTTLED = CpuSummary(CpuFact.measured(512), CpuFact.measured(32.0), CpuFact.measured(20.4), 118.5)
_LINES = (
    "cpus_visible=512  (CPUs the server can run on)\n"
    "container_cpu_limit=32  (cgroup cpu.max quota/period)\n"
    "cpu_throttled_pct=20  (share of CFS periods the container was throttled in the baseline round's measured window)"
)
_HEADING = "=== Host CPU (container, session baseline) ==="


@pytest.fixture
def coord(session_dir) -> Coordinator:
    return make_coordinator(session_dir)


def _promote(state: SharedState, round_dir: Path, cpu: CpuSummary) -> None:
    """Promote, as the session baseline, the measurement of a round whose report carries ``cpu``."""
    measurement = extract_benchmark_measurement(_run_dir(round_dir, cpu=cpu))
    BaselinePromotionMixin._promote_anchor_run_facts(SimpleNamespace(shared_state=state), measurement, {})


def test_the_first_baseline_whose_throttling_measured_holds_the_host_cpu_for_the_session(tmp_path: Path) -> None:
    state = SharedState()
    unmeasured = CpuSummary(
        CpuFact.measured(512), CpuFact.unlimited(), CpuFact.unmeasured(Unmeasured.NO_CPU_QUOTA), None
    )
    _promote(state, tmp_path / "unlimited", unmeasured)
    assert state.host_cpu is None and state.to_host_cpu_summary() == ""
    _promote(state, tmp_path / "throttled", _THROTTLED)
    assert state.host_cpu == _THROTTLED
    rebaseline = CpuSummary(CpuFact.measured(512), CpuFact.measured(64.0), CpuFact.measured(1.0), 90.0)
    _promote(state, tmp_path / "rebaseline", rebaseline)
    assert state.host_cpu == _THROTTLED, "a re-baseline keeps the facts the prompts already carry"
    assert SharedState.from_dict(state.to_dict()).to_host_cpu_summary() == _LINES


def test_rendering_a_fact_that_is_not_measured_is_an_error() -> None:
    state = SharedState()
    state.host_cpu = CpuSummary(
        CpuFact.measured(512), CpuFact.unlimited(), CpuFact.unmeasured(Unmeasured.NO_CPU_QUOTA), None
    )

    with pytest.raises(ValueError, match="cpu_limit is unlimited"):
        state.to_host_cpu_summary()


@pytest.mark.asyncio
async def test_the_orchestrator_context_carries_the_host_cpu_once_a_baseline_held_it(coord: Coordinator) -> None:
    assert _HEADING not in (await coord.conversation.compose_prompt()).text
    coord.shared_state.host_cpu = _THROTTLED

    assert f"{_HEADING}\n{_LINES}\n" in (await coord.conversation.compose_prompt()).text


@pytest.mark.asyncio
async def test_a_specialist_hardware_section_carries_the_host_cpu_once_a_baseline_held_it(coord: Coordinator) -> None:
    async def hardware_prompt() -> str:
        params: dict = {"domain": "system_specialist"}
        await coord.specialist_dispatch.warm_specialist_params(params)
        inputs = SpecialistPromptInputs(domain=get_domain("system_specialist"), **_workload_prompt_fields(params))
        system, user = build_specialist_prompts(inputs)
        return system + "\n" + user

    assert "Host CPU" not in await hardware_prompt()
    coord.shared_state.host_cpu = _THROTTLED

    assert f"\nHost CPU (container, session baseline):\n{_LINES}\n" in await hardware_prompt()
