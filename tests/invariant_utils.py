from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List

from src.engine.simulator import SimulationResult
from src.invariants import (
    check_finite_mapping,
    check_latency_bound,
    check_no_crossed_quotes,
)


def result_dict(result: SimulationResult) -> Dict[str, Any]:
    return asdict(result)


def check_result_report_invariants(result: SimulationResult, *, max_inventory: int, max_p99_latency_us: float = 2000.0) -> None:
    # INV-1: no crossed top-of-book in reported snapshot
    book = result.book_snapshot
    check_no_crossed_quotes(book.get("best_bid"), book.get("best_ask"), context=f"{result.scenario}@{result.seed}")

    # INV-3: no NaN/Inf in structured output
    check_finite_mapping(asdict(result), context="result")

    # Reported bounds sanity (full runtime checks happen in step-loop).
    for agent in result.agents:
        inv = int(agent["inventory"])
        assert abs(inv) <= max_inventory, f"INV-2 report: inventory out of bounds for {agent['agent_id']}: {inv}"
        # INV-6
        check_latency_bound(float(agent["latency_p99_us"]), max_p99_us=max_p99_latency_us, context=agent["agent_id"])


def agent_by_id(result: SimulationResult, agent_id: str) -> Dict[str, Any]:
    for a in result.agents:
        if a["agent_id"] == agent_id:
            return a
    raise KeyError(agent_id)
