from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence
import math

from src.engine.order_book import BookSnapshot


class InvariantError(AssertionError):
    """Raised when a system invariant is violated."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def assert_int_tick(value: int, name: str) -> None:
    if not _is_int(value):
        raise InvariantError(f"{name} must be int")
    if value <= 0:
        raise InvariantError(f"{name} must be positive")


def assert_non_negative_int(value: int, name: str) -> None:
    if not _is_int(value):
        raise InvariantError(f"{name} must be int")
    if value < 0:
        raise InvariantError(f"{name} must be non-negative")


def assert_finite(value: float, name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise InvariantError(f"{name} must be finite")


def validate_snapshot(snapshot: BookSnapshot) -> None:
    if snapshot.best_bid is not None:
        assert_int_tick(snapshot.best_bid, "best_bid")
    if snapshot.best_ask is not None:
        assert_int_tick(snapshot.best_ask, "best_ask")
    if snapshot.best_bid is not None and snapshot.best_ask is not None:
        if snapshot.best_bid >= snapshot.best_ask:
            # crossed/locked book is invalid for a resting snapshot
            raise InvariantError("book is crossed")
    if snapshot.spread_ticks is not None and snapshot.spread_ticks < 0:
        raise InvariantError("negative spread")
    if snapshot.mid_price_ticks is not None:
        assert_finite(snapshot.mid_price_ticks, "mid_price_ticks")
    if snapshot.micro_price_ticks is not None:
        assert_finite(snapshot.micro_price_ticks, "micro_price_ticks")
    for lvl in list(snapshot.bids) + list(snapshot.asks):
        assert_int_tick(lvl.price_ticks, "level.price_ticks")
        assert_non_negative_int(lvl.qty, "level.qty")
        if lvl.order_count < 0:
            raise InvariantError("level.order_count must be non-negative")


@dataclass(slots=True)
class RiskLimits:
    max_inventory: int
    max_order_qty: int
    max_open_exposure: int
    max_drawdown_ticks: int


def check_inventory_bounds(position: int, limits: RiskLimits) -> None:
    if not _is_int(position):
        raise InvariantError("position must be int")
    if abs(position) > limits.max_inventory:
        raise InvariantError("inventory limit breached")


def check_order_size(qty: int, limits: RiskLimits) -> None:
    assert_int_tick(qty, "qty")
    if qty > limits.max_order_qty:
        raise InvariantError("order size limit breached")


def check_drawdown(drawdown_ticks: int, limits: RiskLimits) -> None:
    if not isinstance(drawdown_ticks, (int, float)) or isinstance(drawdown_ticks, bool):
        raise InvariantError("drawdown_ticks must be numeric")
    if float(drawdown_ticks) < 0:
        raise InvariantError("drawdown_ticks must be non-negative")
    if float(drawdown_ticks) > float(limits.max_drawdown_ticks):
        raise InvariantError("drawdown limit breached")


# ---------------------------------------------------------------------------
# INV-1: No Crossed Quotes
# ---------------------------------------------------------------------------

def check_no_crossed_quotes(
    bid_ticks: Optional[int],
    ask_ticks: Optional[int],
    *,
    context: str = "",
) -> None:
    """INV-1: every active two-sided quote pair satisfies bid_ticks < ask_ticks."""
    if bid_ticks is None or ask_ticks is None:
        return
    assert_int_tick(bid_ticks, "bid_ticks")
    assert_int_tick(ask_ticks, "ask_ticks")
    if bid_ticks >= ask_ticks:
        prefix = f"{context}: " if context else ""
        raise InvariantError(f"{prefix}INV-1 crossed quote: bid={bid_ticks} ask={ask_ticks}")


# ---------------------------------------------------------------------------
# INV-2: Hard Inventory Ceiling
# ---------------------------------------------------------------------------

def check_hard_inventory_ceiling(
    *,
    inventory: int,
    open_bid_qty: int,
    open_ask_qty: int,
    max_inventory: int,
    context: str = "",
) -> None:
    """INV-2: abs(inventory) <= max_inventory and directional exposure is capped.

    The simulator enforces directional caps:
      - long exposure  = inventory + open_bid_qty <= max_inventory
      - short exposure = -inventory + open_ask_qty <= max_inventory
    which also implies abs(inventory) <= max_inventory and that pending open
    exposure on either side cannot push the agent beyond the hard ceiling.
    """
    prefix = f"{context}: " if context else ""
    for name, value in (
        ("inventory", inventory),
        ("open_bid_qty", open_bid_qty),
        ("open_ask_qty", open_ask_qty),
        ("max_inventory", max_inventory),
    ):
        if not _is_int(value):
            raise InvariantError(f"{prefix}{name} must be int")
    if max_inventory <= 0:
        raise InvariantError(f"{prefix}max_inventory must be positive")
    if open_bid_qty < 0 or open_ask_qty < 0:
        raise InvariantError(f"{prefix}open exposure must be non-negative")
    if abs(inventory) > max_inventory:
        raise InvariantError(
            f"{prefix}INV-2 inventory ceiling breached: abs({inventory}) > {max_inventory}"
        )

    long_exposure = inventory + open_bid_qty
    short_exposure = (-inventory) + open_ask_qty
    if long_exposure > max_inventory:
        raise InvariantError(
            f"{prefix}INV-2 long exposure breached: inventory({inventory}) + open_bid_qty({open_bid_qty})={long_exposure} > {max_inventory}"
        )
    if short_exposure > max_inventory:
        raise InvariantError(
            f"{prefix}INV-2 short exposure breached: -inventory({-inventory}) + open_ask_qty({open_ask_qty})={short_exposure} > {max_inventory}"
        )

    # Also enforce the literal formula from the spec using total directional open exposure.
    # open_exposure is interpreted as the side that can increase absolute position.
    worst_open_exposure = open_bid_qty if inventory >= 0 else open_ask_qty
    if abs(inventory) + worst_open_exposure > max_inventory:
        raise InvariantError(
            f"{prefix}INV-2 abs(inventory)+open_exposure breached: {abs(inventory)} + {worst_open_exposure} > {max_inventory}"
        )


# ---------------------------------------------------------------------------
# INV-3: Positive Integer Lots & Ticks / finite signals
# ---------------------------------------------------------------------------

def check_positive_integer_order(price_ticks: Optional[int], qty: int, *, context: str = "") -> None:
    """INV-3: order prices and quantities are finite positive integers."""
    prefix = f"{context}: " if context else ""
    if price_ticks is not None:
        assert_int_tick(price_ticks, f"{prefix}price_ticks")
    assert_int_tick(qty, f"{prefix}qty")


def check_finite_number(value: Any, name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise InvariantError(f"INV-3 non-finite value for {name}: {value!r}")


def check_finite_mapping(values: Mapping[str, Any], *, context: str = "") -> None:
    prefix = f"{context}." if context else ""
    for key, value in values.items():
        if isinstance(value, Mapping):
            check_finite_mapping(value, context=f"{prefix}{key}")
            continue
        if isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                if isinstance(item, Mapping):
                    check_finite_mapping(item, context=f"{prefix}{key}[{i}]")
                elif isinstance(item, (int, float)) and not isinstance(item, bool):
                    check_finite_number(item, f"{prefix}{key}[{i}]")
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            check_finite_number(value, f"{prefix}{key}")


# ---------------------------------------------------------------------------
# INV-4: Zero-Sum Value Conservation
# ---------------------------------------------------------------------------

def check_value_conservation(
    *,
    cash_by_agent: Mapping[str, int],
    inventory_by_agent: Mapping[str, int],
    mark_price_ticks: int,
    initial_total_cash_ticks: int = 0,
    tol: float = 1e-9,
    context: str = "",
) -> float:
    """INV-4: sum(cash) + sum(inventory * mark_price) == initial_total_cash."""
    prefix = f"{context}: " if context else ""
    assert_int_tick(mark_price_ticks, "mark_price_ticks")
    if not _is_int(initial_total_cash_ticks):
        raise InvariantError("initial_total_cash_ticks must be int")
    total = 0.0
    for agent_id in sorted(set(cash_by_agent) | set(inventory_by_agent)):
        cash = cash_by_agent.get(agent_id, 0)
        inv = inventory_by_agent.get(agent_id, 0)
        if not _is_int(cash):
            raise InvariantError(f"{prefix}cash for {agent_id} must be int")
        if not _is_int(inv):
            raise InvariantError(f"{prefix}inventory for {agent_id} must be int")
        total += float(cash) + float(inv) * float(mark_price_ticks)
    expected = float(initial_total_cash_ticks)
    if abs(total - expected) > tol:
        raise InvariantError(
            f"{prefix}INV-4 conservation violated: total={total} expected={expected} delta={total - expected}"
        )
    return total


# ---------------------------------------------------------------------------
# INV-5: Deterministic Reproducibility
# ---------------------------------------------------------------------------

def check_deterministic_reproducibility(run_a: Mapping[str, Any], run_b: Mapping[str, Any], *, context: str = "") -> None:
    """INV-5: same scenario+seed => bit-for-bit identical outcomes."""
    prefix = f"{context}: " if context else ""
    if run_a != run_b:
        # Produce a compact diff location for debugging.
        keys = sorted(set(run_a) | set(run_b))
        for key in keys:
            if run_a.get(key) != run_b.get(key):
                raise InvariantError(
                    f"{prefix}INV-5 nondeterminism detected at key {key!r}: {run_a.get(key)!r} != {run_b.get(key)!r}"
                )
        raise InvariantError(f"{prefix}INV-5 nondeterminism detected")


# ---------------------------------------------------------------------------
# INV-6: Latency Bound
# ---------------------------------------------------------------------------

def check_latency_bound(
    latency_p99_us: float,
    *,
    max_p99_us: float = 2000.0,
    context: str = "",
) -> None:
    """INV-6: p99 per-tick agent decision latency remains strictly below 2.0 ms."""
    prefix = f"{context}: " if context else ""
    check_finite_number(latency_p99_us, f"{prefix}latency_p99_us")
    check_finite_number(max_p99_us, f"{prefix}max_p99_us")
    if float(latency_p99_us) >= float(max_p99_us):
        raise InvariantError(
            f"{prefix}INV-6 latency bound violated: p99={latency_p99_us}us >= {max_p99_us}us"
        )


def percentile_int(values: Sequence[int], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(int(v) for v in values)
    if len(xs) == 1:
        return float(xs[0])
    k = max(0, min(len(xs) - 1, int(math.ceil((p / 100.0) * len(xs)) - 1)))
    return float(xs[k])
