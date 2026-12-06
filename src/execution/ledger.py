from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import math

from src.engine.order_book import Fill, Order, OrderStatus, Side


@dataclass(slots=True)
class FillRecord:
    timestamp: int
    trade_id: int
    order_id: int
    side: str
    price_ticks: int
    qty: int
    role: str  # "MAKER" or "TAKER"
    agent_id: str
    reference_mid_ticks: Optional[float] = None


@dataclass(slots=True)
class AgentState:
    agent_id: str
    cash_ticks: int = 0  # cash in tick*lot units (integer accounting)
    inventory: int = 0  # signed inventory in lots
    realized_pnl_ticks: float = 0.0
    unrealized_pnl_ticks: float = 0.0
    total_pnl_ticks: float = 0.0
    avg_entry_price_ticks: Optional[float] = None
    open_bid_qty: int = 0
    open_ask_qty: int = 0
    pending_open_orders: int = 0
    fills: List[FillRecord] = field(default_factory=list)
    orders_seen: int = 0
    orders_filled: int = 0
    maker_fills: int = 0
    taker_fills: int = 0
    total_volume: int = 0
    maker_volume: int = 0
    taker_volume: int = 0
    adverse_fills_count: int = 0
    adverse_markout_loss_ticks_sum: float = 0.0
    adverse_markout_loss_samples: int = 0
    quoted_spread_ticks_sum: int = 0
    quoted_spread_samples: int = 0
    realized_spread_ticks_sum: int = 0
    realized_spread_samples: int = 0
    peak_pnl_ticks: float = 0.0
    max_drawdown_ticks: float = 0.0
    decision_latencies_ns: List[int] = field(default_factory=list)
    equity_history_ticks: List[float] = field(default_factory=list)
    inventory_history: List[int] = field(default_factory=list)
    last_equity_ticks: float = 0.0

    @property
    def position(self) -> int:
        return self.inventory

    @position.setter
    def position(self, value: int) -> None:
        self.inventory = int(value)


class OrderLifecycle:
    """Tracks order state transitions for audit/metrics."""

    _ALLOWED = {
        OrderStatus.NEW: {
            OrderStatus.OPEN,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCELED,
            OrderStatus.REJECTED,
        },
        OrderStatus.OPEN: {OrderStatus.PARTIALLY_FILLED, OrderStatus.FILLED, OrderStatus.CANCELED},
        OrderStatus.PARTIALLY_FILLED: {OrderStatus.PARTIALLY_FILLED, OrderStatus.FILLED, OrderStatus.CANCELED},
        OrderStatus.FILLED: set(),
        OrderStatus.CANCELED: set(),
        OrderStatus.REJECTED: set(),
    }

    def __init__(self) -> None:
        self.transitions: List[tuple[int, int, Optional[str], str]] = []

    def record(self, timestamp: int, order_id: int, old: Optional[str], new: str) -> None:
        if old is not None:
            allowed = self._ALLOWED.get(old, set())
            if new != old and new not in allowed:
                raise ValueError(f"invalid order transition {old} -> {new} for order {order_id}")
        self.transitions.append((timestamp, order_id, old, new))


def _is_finite_number(x: float) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


@dataclass(slots=True)
class _OpenOrder:
    agent_id: str
    side: str
    remaining: int
    price_ticks: Optional[int] = None


class Ledger:
    """Per-agent position, PnL, and execution metrics ledger.

    Accounting convention (integer ticks * lots):
    - cash_ticks decreases by price*qty on buys, increases on sells.
    - equity = cash_ticks + inventory * mark_price_ticks.
    - Realized PnL is tracked using average entry price of the current open inventory.
      This is deterministic and avoids lot-matching ambiguity.
    """

    def __init__(self) -> None:
        self.agents: Dict[str, AgentState] = {}
        self.order_owner: Dict[int, str] = {}
        self.order_status: Dict[int, str] = {}
        self.order_quote_spread: Dict[int, Optional[int]] = {}
        self.lifecycle = OrderLifecycle()
        self._marks: Dict[str, int] = {}
        self._open_orders: Dict[int, _OpenOrder] = {}

    def ensure_agent(self, agent_id: str) -> AgentState:
        st = self.agents.get(agent_id)
        if st is None:
            st = AgentState(agent_id=agent_id)
            self.agents[agent_id] = st
        return st

    def set_mark(self, agent_id: str, mark_price_ticks: int) -> None:
        if not isinstance(mark_price_ticks, int) or mark_price_ticks <= 0:
            raise ValueError("mark_price_ticks must be a positive int")
        self._marks[agent_id] = mark_price_ticks
        self._update_equity(agent_id)

    def _set_open_order(self, order: Order) -> None:
        prev = self._open_orders.pop(order.order_id, None)
        if prev is not None:
            self._apply_open_delta(prev.agent_id, prev.side, -prev.remaining)
        if order.status in (OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED) and order.remaining > 0:
            self._open_orders[order.order_id] = _OpenOrder(
                agent_id=order.agent_id,
                side=order.side,
                remaining=order.remaining,
                price_ticks=order.price_ticks,
            )
            self._apply_open_delta(order.agent_id, order.side, order.remaining)
        self._refresh_pending_open_orders(order.agent_id)
        if prev is not None and prev.agent_id != order.agent_id:
            self._refresh_pending_open_orders(prev.agent_id)

    def _clear_open_order(self, order_id: int) -> None:
        prev = self._open_orders.pop(order_id, None)
        if prev is not None:
            self._apply_open_delta(prev.agent_id, prev.side, -prev.remaining)
            self._refresh_pending_open_orders(prev.agent_id)

    def _apply_open_delta(self, agent_id: str, side: str, delta: int) -> None:
        st = self.ensure_agent(agent_id)
        if side == Side.BUY:
            st.open_bid_qty = max(0, st.open_bid_qty + delta)
        elif side == Side.SELL:
            st.open_ask_qty = max(0, st.open_ask_qty + delta)
        else:
            raise ValueError(f"invalid side: {side}")

    def _refresh_pending_open_orders(self, agent_id: str) -> None:
        st = self.ensure_agent(agent_id)
        st.pending_open_orders = sum(1 for o in self._open_orders.values() if o.agent_id == agent_id)

    def record_order_submission(
        self,
        *,
        timestamp: int,
        agent_id: str,
        order: Order,
        quoted_spread_ticks: Optional[int] = None,
    ) -> None:
        st = self.ensure_agent(agent_id)
        st.orders_seen += 1
        old = self.order_status.get(order.order_id)
        self.lifecycle.record(timestamp, order.order_id, old, order.status)
        self.order_owner[order.order_id] = agent_id
        self.order_status[order.order_id] = order.status
        self.order_quote_spread[order.order_id] = quoted_spread_ticks
        if quoted_spread_ticks is not None:
            if not isinstance(quoted_spread_ticks, int) or quoted_spread_ticks < 0:
                raise ValueError("quoted_spread_ticks must be a non-negative int")
            st.quoted_spread_ticks_sum += quoted_spread_ticks
            st.quoted_spread_samples += 1
        self._set_open_order(order)

    def record_order_update(self, *, timestamp: int, order: Order) -> None:
        agent_id = self.order_owner.get(order.order_id, order.agent_id)
        self.ensure_agent(agent_id)
        self.order_owner.setdefault(order.order_id, agent_id)
        old = self.order_status.get(order.order_id)
        self.lifecycle.record(timestamp, order.order_id, old, order.status)
        self.order_status[order.order_id] = order.status
        self._set_open_order(order)

    def record_cancel(self, *, timestamp: int, order: Order) -> None:
        agent_id = self.order_owner.get(order.order_id, order.agent_id)
        self.ensure_agent(agent_id)
        old = self.order_status.get(order.order_id)
        self.lifecycle.record(timestamp, order.order_id, old, OrderStatus.CANCELED)
        self._clear_open_order(order.order_id)
        self.order_status[order.order_id] = OrderStatus.CANCELED

    def record_decision_latency(self, agent_id: str, latency_ns: int) -> None:
        if not isinstance(latency_ns, int) or latency_ns < 0:
            raise ValueError("latency_ns must be a non-negative int")
        st = self.ensure_agent(agent_id)
        st.decision_latencies_ns.append(latency_ns)

    def on_fill(
        self,
        *,
        fill: Fill,
        maker_order: Optional[Order] = None,
        taker_order: Optional[Order] = None,
        reference_mid_ticks: Optional[float] = None,
    ) -> None:
        if fill.qty <= 0 or fill.price_ticks <= 0:
            raise ValueError("invalid fill")
        self._apply_agent_fill(
            agent_id=fill.maker_agent_id,
            side=self._maker_side(fill.taker_side),
            price_ticks=fill.price_ticks,
            qty=fill.qty,
            timestamp=fill.timestamp,
            trade_id=fill.trade_id,
            order_id=fill.maker_order_id,
            role="MAKER",
            reference_mid_ticks=reference_mid_ticks,
        )
        self._apply_agent_fill(
            agent_id=fill.taker_agent_id,
            side=fill.taker_side,
            price_ticks=fill.price_ticks,
            qty=fill.qty,
            timestamp=fill.timestamp,
            trade_id=fill.trade_id,
            order_id=fill.taker_order_id,
            role="TAKER",
            reference_mid_ticks=reference_mid_ticks,
        )

        # Update order statuses/exposure.
        if maker_order is not None:
            self._sync_order_after_fill(maker_order, fill.timestamp)
        else:
            self._decrement_open_order(fill.maker_order_id, fill.qty, timestamp=fill.timestamp, filled=True)
        if taker_order is not None:
            self._sync_order_after_fill(taker_order, fill.timestamp)
        else:
            # Taker may not have been resting; clear if tracked.
            self._decrement_open_order(fill.taker_order_id, fill.qty, timestamp=fill.timestamp, filled=True)

        # Realized spread metric: when our maker quote fills, compare quoted spread to fill edge.
        maker_qs = self.order_quote_spread.get(fill.maker_order_id)
        if maker_qs is not None and reference_mid_ticks is not None and _is_finite_number(reference_mid_ticks):
            st = self.ensure_agent(fill.maker_agent_id)
            if self._maker_side(fill.taker_side) == Side.SELL:
                realized = (fill.price_ticks - float(reference_mid_ticks)) * 2.0
            else:
                realized = (float(reference_mid_ticks) - fill.price_ticks) * 2.0
            st.realized_spread_ticks_sum += int(round(realized))
            st.realized_spread_samples += 1

    def _maker_side(self, taker_side: str) -> str:
        return Side.SELL if taker_side == Side.BUY else Side.BUY

    def _apply_agent_fill(
        self,
        *,
        agent_id: str,
        side: str,
        price_ticks: int,
        qty: int,
        timestamp: int,
        trade_id: int,
        order_id: int,
        role: str,
        reference_mid_ticks: Optional[float],
    ) -> None:
        st = self.ensure_agent(agent_id)
        signed_qty = qty if side == Side.BUY else -qty
        # cash
        if side == Side.BUY:
            st.cash_ticks -= price_ticks * qty
        else:
            st.cash_ticks += price_ticks * qty

        realized = self._realized_pnl_for_fill(st.inventory, st.avg_entry_price_ticks, signed_qty, price_ticks)
        st.realized_pnl_ticks += realized
        st.inventory, st.avg_entry_price_ticks = self._next_position_and_avg(
            st.inventory, st.avg_entry_price_ticks, signed_qty, price_ticks
        )

        st.fills.append(
            FillRecord(
                timestamp=timestamp,
                trade_id=trade_id,
                order_id=order_id,
                side=side,
                price_ticks=price_ticks,
                qty=qty,
                role=role,
                agent_id=agent_id,
                reference_mid_ticks=reference_mid_ticks,
            )
        )
        st.orders_filled += 1
        st.total_volume += qty
        if role == "MAKER":
            st.maker_fills += 1
            st.maker_volume += qty
            # Adverse fill proxy: buy below mid or sell above mid at fill reference.
            if reference_mid_ticks is not None and _is_finite_number(reference_mid_ticks):
                if side == Side.BUY and price_ticks > float(reference_mid_ticks):
                    st.adverse_fills_count += 1
                elif side == Side.SELL and price_ticks < float(reference_mid_ticks):
                    st.adverse_fills_count += 1
                # Post-fill adverse markout loss (ticks, MM perspective; positive = adverse).
                if side == Side.BUY:
                    markout_loss = float(price_ticks) - float(reference_mid_ticks)
                else:
                    markout_loss = float(reference_mid_ticks) - float(price_ticks)
                if markout_loss > 0:
                    st.adverse_markout_loss_ticks_sum += markout_loss
                st.adverse_markout_loss_samples += 1
        else:
            st.taker_fills += 1
            st.taker_volume += qty
        self._update_equity(agent_id)

    @staticmethod
    def _realized_pnl_for_fill(
        old_pos: int,
        avg_entry: Optional[float],
        signed_qty: int,
        price_ticks: int,
    ) -> float:
        """Realized PnL in tick*lots using average-open-price method."""
        if signed_qty == 0:
            return 0.0
        if old_pos == 0 or avg_entry is None:
            return 0.0
        # Reducing long: sell (signed_qty < 0)
        if old_pos > 0 and signed_qty < 0:
            reduce_qty = min(old_pos, -signed_qty)
            return float((price_ticks - avg_entry) * reduce_qty)
        # Reducing short: buy (signed_qty > 0)
        if old_pos < 0 and signed_qty > 0:
            reduce_qty = min(-old_pos, signed_qty)
            return float((avg_entry - price_ticks) * reduce_qty)
        return 0.0

    @staticmethod
    def _next_position_and_avg(
        old_pos: int,
        avg_entry: Optional[float],
        signed_qty: int,
        price_ticks: int,
    ) -> tuple[int, Optional[float]]:
        new_pos = old_pos + signed_qty
        if new_pos == 0:
            return 0, None
        if old_pos == 0 or avg_entry is None:
            return new_pos, float(price_ticks)

        same_direction = (old_pos > 0 and signed_qty > 0) or (old_pos < 0 and signed_qty < 0)
        if same_direction:
            old_abs = abs(old_pos)
            add_abs = abs(signed_qty)
            new_avg = ((avg_entry * old_abs) + (price_ticks * add_abs)) / (old_abs + add_abs)
            return new_pos, new_avg

        # Opposite direction: reduce or flip.
        if (old_pos > 0 and new_pos > 0) or (old_pos < 0 and new_pos < 0):
            # Reduced but not flipped; avg unchanged.
            return new_pos, avg_entry
        # Flipped through zero: new avg is fill price for residual.
        return new_pos, float(price_ticks)

    def _decrement_open_order(self, order_id: int, qty: int, *, timestamp: int, filled: bool = True) -> None:
        prev = self._open_orders.get(order_id)
        if prev is None:
            return
        if qty <= 0:
            return
        new_remaining = prev.remaining - qty
        if new_remaining > 0:
            prev.remaining = new_remaining
            self._apply_open_delta(prev.agent_id, prev.side, -qty)
            old = self.order_status.get(order_id)
            self.lifecycle.record(timestamp, order_id, old, OrderStatus.PARTIALLY_FILLED)
            self.order_status[order_id] = OrderStatus.PARTIALLY_FILLED
        else:
            self._clear_open_order(order_id)
            old = self.order_status.get(order_id)
            new_status = OrderStatus.FILLED if filled else OrderStatus.CANCELED
            self.lifecycle.record(timestamp, order_id, old, new_status)
            self.order_status[order_id] = new_status

    def _sync_order_after_fill(self, order: Order, timestamp: int) -> None:
        agent_id = self.order_owner.get(order.order_id, order.agent_id)
        self.ensure_agent(agent_id)
        self.order_owner.setdefault(order.order_id, agent_id)
        old = self.order_status.get(order.order_id)
        self.lifecycle.record(timestamp, order.order_id, old, order.status)
        self.order_status[order.order_id] = order.status
        self._set_open_order(order)

    def set_open_exposure(self, agent_id: str, *, bid_qty: int, ask_qty: int) -> None:
        if bid_qty < 0 or ask_qty < 0:
            raise ValueError("open exposure must be non-negative")
        st = self.ensure_agent(agent_id)
        st.open_bid_qty = int(bid_qty)
        st.open_ask_qty = int(ask_qty)

    def get_open_orders(self, agent_id: str) -> Dict[int, Dict[str, object]]:
        out: Dict[int, Dict[str, object]] = {}
        for oid, o in self._open_orders.items():
            if o.agent_id != agent_id:
                continue
            out[oid] = {
                "order_id": oid,
                "side": o.side,
                "remaining": o.remaining,
                "price_ticks": o.price_ticks,
            }
        return out

    def pending_open_order_count(self, agent_id: str) -> int:
        self.ensure_agent(agent_id)
        return sum(1 for o in self._open_orders.values() if o.agent_id == agent_id)

    def mark_price(self, agent_id: str) -> Optional[int]:
        return self._marks.get(agent_id)

    def equity_ticks(self, agent_id: str, mark_price_ticks: Optional[int] = None) -> float:
        st = self.ensure_agent(agent_id)
        mark = self._marks.get(agent_id) if mark_price_ticks is None else mark_price_ticks
        if mark is None:
            # Fall back to avg entry or zero-price neutral mark; but prefer explicit mark.
            if st.avg_entry_price_ticks is not None:
                mark = int(round(st.avg_entry_price_ticks))
            else:
                mark = 0
        if not isinstance(mark, int):
            raise ValueError("mark_price_ticks must be int")
        return float(st.cash_ticks + st.inventory * mark)

    def unrealized_pnl_ticks(self, agent_id: str, mark_price_ticks: Optional[int] = None) -> float:
        st = self.ensure_agent(agent_id)
        mark = self._marks.get(agent_id) if mark_price_ticks is None else mark_price_ticks
        if mark is None:
            return 0.0
        if st.inventory == 0 or st.avg_entry_price_ticks is None:
            return 0.0
        if st.inventory > 0:
            return float((mark - st.avg_entry_price_ticks) * st.inventory)
        return float((st.avg_entry_price_ticks - mark) * (-st.inventory))

    def total_pnl_ticks(self, agent_id: str, mark_price_ticks: Optional[int] = None) -> float:
        st = self.ensure_agent(agent_id)
        return float(st.realized_pnl_ticks + self.unrealized_pnl_ticks(agent_id, mark_price_ticks))

    def _update_equity(self, agent_id: str) -> None:
        st = self.ensure_agent(agent_id)
        mark = self._marks.get(agent_id)
        if mark is None:
            return
        eq = self.equity_ticks(agent_id, mark)
        st.last_equity_ticks = float(eq)
        st.unrealized_pnl_ticks = float(self.unrealized_pnl_ticks(agent_id, mark))
        st.total_pnl_ticks = float(st.realized_pnl_ticks + st.unrealized_pnl_ticks)
        if st.total_pnl_ticks > st.peak_pnl_ticks:
            st.peak_pnl_ticks = float(st.total_pnl_ticks)
        dd = float(st.peak_pnl_ticks - st.total_pnl_ticks)
        if dd > st.max_drawdown_ticks:
            st.max_drawdown_ticks = dd

    def record_step(self, agent_id: str, *, mark_price_ticks: Optional[int] = None) -> Dict[str, float]:
        """Record an end-of-step equity/inventory sample for summary statistics."""
        st = self.ensure_agent(agent_id)
        eq = float(self.equity_ticks(agent_id, mark_price_ticks))
        st.equity_history_ticks.append(eq)
        st.inventory_history.append(int(st.inventory))
        # Keep PnL fields synchronized to the provided mark.
        if mark_price_ticks is not None:
            self.set_mark(agent_id, mark_price_ticks)
        else:
            self._update_equity(agent_id)
        return {"equity_ticks": eq, "inventory": float(st.inventory)}

    def fill_ratio(self, agent_id: str) -> float:
        st = self.ensure_agent(agent_id)
        if st.orders_seen == 0:
            return 0.0
        filled = sum(
            1
            for oid, owner in self.order_owner.items()
            if owner == agent_id and self.order_status.get(oid) == OrderStatus.FILLED
        )
        return filled / st.orders_seen

    def maker_fill_ratio(self, agent_id: str) -> float:
        st = self.ensure_agent(agent_id)
        total = st.maker_fills + st.taker_fills
        if total == 0:
            return 0.0
        return st.maker_fills / total

    def latency_percentiles_ns(self, agent_id: str) -> Dict[str, float]:
        st = self.ensure_agent(agent_id)
        xs = sorted(st.decision_latencies_ns)
        if not xs:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}

        def pct(p: float) -> float:
            if len(xs) == 1:
                return float(xs[0])
            k = max(0, min(len(xs) - 1, int(math.ceil((p / 100.0) * len(xs)) - 1)))
            return float(xs[k])

        return {"p50": pct(50), "p95": pct(95), "p99": pct(99)}

    def avg_quoted_spread_ticks(self, agent_id: str) -> Optional[float]:
        st = self.ensure_agent(agent_id)
        if st.quoted_spread_samples == 0:
            return None
        return st.quoted_spread_ticks_sum / st.quoted_spread_samples

    def avg_realized_spread_ticks(self, agent_id: str) -> Optional[float]:
        st = self.ensure_agent(agent_id)
        if st.realized_spread_samples == 0:
            return None
        return st.realized_spread_ticks_sum / st.realized_spread_samples

    def avg_post_fill_adverse_markout_ticks(self, agent_id: str) -> Optional[float]:
        st = self.ensure_agent(agent_id)
        if st.adverse_markout_loss_samples == 0:
            return None
        return st.adverse_markout_loss_ticks_sum / st.adverse_markout_loss_samples

    def snapshot(self, agent_id: str, mark_price_ticks: Optional[int] = None) -> Dict[str, object]:
        st = self.ensure_agent(agent_id)
        mark = self._marks.get(agent_id) if mark_price_ticks is None else mark_price_ticks
        eq = self.equity_ticks(agent_id, mark)
        unreal = self.unrealized_pnl_ticks(agent_id, mark)
        total = st.realized_pnl_ticks + unreal
        return {
            "agent_id": agent_id,
            "cash_ticks": st.cash_ticks,
            "inventory": st.inventory,
            "position": st.inventory,
            "open_bid_qty": st.open_bid_qty,
            "open_ask_qty": st.open_ask_qty,
            "pending_open_orders": self.pending_open_order_count(agent_id),
            "realized_pnl_ticks": float(st.realized_pnl_ticks),
            "unrealized_pnl_ticks": float(unreal),
            "total_pnl_ticks": float(total),
            "equity_ticks": float(eq),
            "peak_pnl_ticks": float(st.peak_pnl_ticks),
            "max_drawdown_ticks": float(st.max_drawdown_ticks),
            "fill_ratio": self.fill_ratio(agent_id),
            "maker_fill_ratio": self.maker_fill_ratio(agent_id),
            "maker_fills": st.maker_fills,
            "taker_fills": st.taker_fills,
            "total_volume": st.total_volume,
            "maker_volume": st.maker_volume,
            "taker_volume": st.taker_volume,
            "adverse_fills_count": st.adverse_fills_count,
            "avg_post_fill_adverse_markout_ticks": self.avg_post_fill_adverse_markout_ticks(agent_id),
            "avg_quoted_spread_ticks": self.avg_quoted_spread_ticks(agent_id),
            "avg_realized_spread_ticks": self.avg_realized_spread_ticks(agent_id),
            "latency_ns": self.latency_percentiles_ns(agent_id),
            "num_fills": len(st.fills),
        }

    def summary(self, agent_id: str, *, mark_price_ticks: Optional[int] = None, periods_per_year: int = 252) -> Dict[str, object]:
        """Aggregate run summary with PnL/risk/latency metrics.

        Sharpe is computed on per-step equity returns when step history exists; it
        falls back to total PnL / inventory std when no history was recorded.
        Latency percentiles are reported in microseconds.
        """
        st = self.ensure_agent(agent_id)
        mark = self._marks.get(agent_id) if mark_price_ticks is None else mark_price_ticks
        total_pnl = float(self.total_pnl_ticks(agent_id, mark))
        realized = float(st.realized_pnl_ticks)
        unrealized = float(self.unrealized_pnl_ticks(agent_id, mark))

        inv_hist = st.inventory_history or [int(st.inventory)]
        inv_mean = sum(inv_hist) / len(inv_hist)
        inv_var = sum((x - inv_mean) ** 2 for x in inv_hist) / len(inv_hist)
        inv_std = math.sqrt(inv_var)

        returns: List[float] = []
        eq_hist = st.equity_history_ticks
        for i in range(1, len(eq_hist)):
            prev = eq_hist[i - 1]
            cur = eq_hist[i]
            if prev != 0:
                returns.append((cur - prev) / abs(prev))
            else:
                returns.append(cur - prev)
        if returns:
            r_mean = sum(returns) / len(returns)
            r_var = sum((r - r_mean) ** 2 for r in returns) / len(returns)
            r_std = math.sqrt(r_var)
            sharpe_per_step = 0.0 if r_std == 0 else r_mean / r_std
        else:
            # Fallback when no explicit step history was recorded.
            sharpe_per_step = 0.0 if inv_std == 0 else total_pnl / inv_std
        sharpe_annualized = sharpe_per_step * math.sqrt(max(1, periods_per_year))

        lat_ns = self.latency_percentiles_ns(agent_id)
        return {
            "agent_id": agent_id,
            "total_pnl_ticks": total_pnl,
            "realized_pnl_ticks": realized,
            "unrealized_pnl_ticks": unrealized,
            "max_drawdown_ticks": float(st.max_drawdown_ticks),
            "inventory_std": float(inv_std),
            "maker_fill_ratio": self.maker_fill_ratio(agent_id),
            "fill_ratio": self.fill_ratio(agent_id),
            "sharpe_ratio": float(sharpe_per_step),
            "sharpe_ratio_annualized": float(sharpe_annualized),
            "latency_us": {
                "p50": float(lat_ns["p50"]) / 1000.0,
                "p95": float(lat_ns["p95"]) / 1000.0,
                "p99": float(lat_ns["p99"]) / 1000.0,
            },
            "total_volume": st.total_volume,
            "maker_volume": st.maker_volume,
            "taker_volume": st.taker_volume,
            "adverse_fills_count": st.adverse_fills_count,
            "avg_post_fill_adverse_markout_ticks": self.avg_post_fill_adverse_markout_ticks(agent_id),
            "avg_quoted_spread_ticks": self.avg_quoted_spread_ticks(agent_id),
            "avg_realized_spread_ticks": self.avg_realized_spread_ticks(agent_id),
            "pending_open_orders": self.pending_open_order_count(agent_id),
            "open_bid_qty": st.open_bid_qty,
            "open_ask_qty": st.open_ask_qty,
        }

    def global_cash_inventory_conservation(self, mark_price_ticks: int) -> int:
        """Net cash + marked inventory across all agents. Must be 0 for internal-only trading."""
        total = 0
        for agent_id in self.agents:
            snap = self.snapshot(agent_id, mark_price_ticks)
            total += int(snap["cash_ticks"]) + int(snap["inventory"]) * int(mark_price_ticks)
        return total
