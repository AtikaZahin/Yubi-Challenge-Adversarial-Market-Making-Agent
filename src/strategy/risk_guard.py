from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import math

from src.engine.order_book import Side


@dataclass(slots=True)
class RiskLimits:
    max_inventory: int = 20
    max_order_qty: int = 10
    max_open_exposure: int = 20
    max_drawdown_ticks: float = 500.0
    price_collar_ticks: int = 200
    min_price_ticks: int = 1

    def __post_init__(self) -> None:
        if self.max_inventory <= 0:
            raise ValueError("max_inventory must be positive")
        if self.max_order_qty <= 0:
            raise ValueError("max_order_qty must be positive")
        if self.max_open_exposure <= 0:
            raise ValueError("max_open_exposure must be positive")
        if self.max_drawdown_ticks < 0:
            raise ValueError("max_drawdown_ticks must be non-negative")
        if self.price_collar_ticks <= 0:
            raise ValueError("price_collar_ticks must be positive")
        if self.min_price_ticks <= 0:
            raise ValueError("min_price_ticks must be positive")


@dataclass(slots=True)
class QuoteAction:
    side: str
    price_ticks: int
    qty: int
    post_only: bool = True
    reason: str = "ok"


@dataclass(slots=True)
class RiskDecision:
    allowed: bool
    actions: list[QuoteAction] = field(default_factory=list)
    reason: str = "ok"
    circuit_breaker: bool = False


class RiskGuard:
    """Deterministic gatekeeper wrapping all strategy actions.

    Enforces hard inventory, exposure, price, and drawdown limits before any
    order reaches the book.
    """

    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()

    def _collar(self, mid_price_ticks: Optional[float]) -> tuple[int, int]:
        lo = self.limits.min_price_ticks
        hi = 10**12
        if mid_price_ticks is not None and mid_price_ticks > 0:
            mid = int(round(float(mid_price_ticks)))
            lo = max(self.limits.min_price_ticks, mid - self.limits.price_collar_ticks)
            hi = max(lo + 1, mid + self.limits.price_collar_ticks)
        return lo, hi

    def drawdown_breached(self, drawdown_ticks: float) -> bool:
        return float(drawdown_ticks) > float(self.limits.max_drawdown_ticks)

    def can_quote_side(
        self,
        side: str,
        *,
        inventory: int,
        pending_buy_qty: int,
        pending_sell_qty: int,
        qty: int,
    ) -> bool:
        side = Side.validate(side)
        if qty <= 0:
            return False
        if side == Side.BUY:
            # Hard cap: abs(inventory + pending_buy_qty) <= max_inventory
            projected = inventory + pending_buy_qty + qty
            return abs(projected) <= self.limits.max_inventory and (pending_buy_qty + qty) <= self.limits.max_open_exposure
        projected = inventory - (pending_sell_qty + qty)
        return abs(projected) <= self.limits.max_inventory and (pending_sell_qty + qty) <= self.limits.max_open_exposure

    def _risk_tolerance_scale(
        self,
        *,
        inventory: int,
        toxicity_score: float = 0.0,
        adverse_markout: float = 0.0,
        markout_ewma_ticks: float = 0.0,
    ) -> float:
        # Tighten exposure/size when recent markouts are adverse; relax slightly only when benign.
        tox = max(0.0, min(1.0, float(toxicity_score)))
        adv = max(0.0, min(1.0, float(adverse_markout)))
        markout = float(markout_ewma_ticks)
        adverse_pressure = max(0.0, min(1.0, 0.55 * tox + 0.35 * adv + 0.20 * max(0.0, markout)))
        inv_pressure = min(1.0, abs(int(inventory)) / max(1, int(self.limits.max_inventory)))
        tighten = min(0.75, 0.45 * adverse_pressure + 0.25 * tox * inv_pressure + 0.15 * max(0.0, markout) / 2.0)
        benign = max(0.0, 1.0 - 1.5 * tox - 1.5 * adv - max(0.0, markout))
        loosen = min(0.10, 0.10 * benign * (1.0 - 0.5 * inv_pressure))
        return max(0.25, min(1.10, 1.0 - tighten + loosen))

    def clamp_quote(
        self,
        action: QuoteAction,
        *,
        inventory: int,
        pending_buy_qty: int = 0,
        pending_sell_qty: int = 0,
        mid_price_ticks: Optional[float] = None,
        toxicity_score: float = 0.0,
        adverse_markout: float = 0.0,
        markout_ewma_ticks: float = 0.0,
    ) -> Optional[QuoteAction]:
        side = Side.validate(action.side)
        if not isinstance(action.price_ticks, int) or not isinstance(action.qty, int):
            return None
        if action.qty <= 0 or action.price_ticks <= 0:
            return None

        tol = self._risk_tolerance_scale(
            inventory=inventory,
            toxicity_score=toxicity_score,
            adverse_markout=adverse_markout,
            markout_ewma_ticks=markout_ewma_ticks,
        )
        max_qty = max(1, int(math.ceil(self.limits.max_order_qty * tol)))
        max_exposure = max(1, int(math.ceil(self.limits.max_open_exposure * min(1.0, 0.85 + 0.15 * tol))))
        qty = min(int(action.qty), max_qty)
        lo, hi = self._collar(mid_price_ticks)
        price = min(max(int(action.price_ticks), lo), hi)

        # Ensure side remains on correct side of collar when possible.
        if mid_price_ticks is not None and mid_price_ticks > 0:
            mid = int(round(float(mid_price_ticks)))
            if side == Side.BUY:
                price = min(price, max(lo, mid))  # do not cross above mid by default
            else:
                price = max(price, min(hi, max(mid, lo + 1)))

        # Enforce inventory/open exposure caps by shrinking qty.
        if side == Side.BUY:
            max_by_inv = self.limits.max_inventory - (inventory + pending_buy_qty)
            max_by_exp = max_exposure - pending_buy_qty
        else:
            max_by_inv = self.limits.max_inventory - (pending_sell_qty - inventory)
            max_by_exp = max_exposure - pending_sell_qty
        qty = min(qty, max_by_inv, max_by_exp)
        if qty <= 0:
            return None

        return QuoteAction(
            side=side,
            price_ticks=int(price),
            qty=int(qty),
            post_only=bool(action.post_only),
            reason=action.reason,
        )

    def filter_actions(
        self,
        actions: list[QuoteAction],
        *,
        inventory: int,
        pending_buy_qty: int = 0,
        pending_sell_qty: int = 0,
        mid_price_ticks: Optional[float] = None,
        drawdown_ticks: float = 0.0,
        toxicity_score: float = 0.0,
        adverse_markout: float = 0.0,
        markout_ewma_ticks: float = 0.0,
    ) -> RiskDecision:
        if self.drawdown_breached(drawdown_ticks):
            return RiskDecision(allowed=False, actions=[], reason="drawdown_circuit_breaker", circuit_breaker=True)

        tol = self._risk_tolerance_scale(
            inventory=inventory,
            toxicity_score=toxicity_score,
            adverse_markout=adverse_markout,
            markout_ewma_ticks=markout_ewma_ticks,
        )
        max_exposure = max(1, int(math.ceil(self.limits.max_open_exposure * min(1.0, 0.85 + 0.15 * tol))))

        # Clamp individually first.
        clamped: list[QuoteAction] = []
        for action in actions:
            c = self.clamp_quote(
                action,
                inventory=inventory,
                pending_buy_qty=pending_buy_qty,
                pending_sell_qty=pending_sell_qty,
                mid_price_ticks=mid_price_ticks,
                toxicity_score=toxicity_score,
                adverse_markout=adverse_markout,
                markout_ewma_ticks=markout_ewma_ticks,
            )
            if c is not None:
                clamped.append(c)

        bid = next((a for a in clamped if a.side == Side.BUY), None)
        ask = next((a for a in clamped if a.side == Side.SELL), None)

        # Enforce bid < ask when quoting two-sided.
        if bid is not None and ask is not None and bid.price_ticks >= ask.price_ticks:
            if mid_price_ticks is not None and mid_price_ticks > 0:
                mid = int(round(float(mid_price_ticks)))
                bid.price_ticks = min(bid.price_ticks, mid)
                ask.price_ticks = max(ask.price_ticks, mid + 1)
            if bid.price_ticks >= ask.price_ticks:
                # Widen deterministically around mid/cross.
                mid = int(round(float(mid_price_ticks))) if (mid_price_ticks is not None and mid_price_ticks > 0) else bid.price_ticks
                bid.price_ticks = max(self.limits.min_price_ticks, mid - 1)
                ask.price_ticks = max(bid.price_ticks + 1, mid + 1)
            if bid.price_ticks >= ask.price_ticks:
                # Last resort: keep safer unwind side.
                if inventory > 0:
                    bid = None
                elif inventory < 0:
                    ask = None
                else:
                    ask = None

        out: list[QuoteAction] = []
        # Re-check caps in deterministic order (buy then sell) with pending exposure accounting.
        pending_buy = int(pending_buy_qty)
        pending_sell = int(pending_sell_qty)
        for side in (Side.BUY, Side.SELL):
            action = bid if side == Side.BUY else ask
            if action is None:
                continue
            if action.qty <= 0 or action.price_ticks < self.limits.min_price_ticks:
                continue
            if side == Side.BUY:
                # Recompute projected with dynamic exposure cap.
                if not self.can_quote_side(side, inventory=inventory, pending_buy_qty=pending_buy, pending_sell_qty=pending_sell, qty=action.qty) or (pending_buy + action.qty) > max_exposure:
                    max_by_inv = self.limits.max_inventory - (inventory + pending_buy)
                    max_by_exp = max_exposure - pending_buy
                    action.qty = min(action.qty, max_by_inv, max_by_exp)
                    if action.qty <= 0:
                        continue
                pending_buy += action.qty
                out.append(action)
            else:
                if not self.can_quote_side(side, inventory=inventory, pending_buy_qty=pending_buy, pending_sell_qty=pending_sell, qty=action.qty) or (pending_sell + action.qty) > max_exposure:
                    max_by_inv = self.limits.max_inventory - (pending_sell - inventory)
                    max_by_exp = max_exposure - pending_sell
                    action.qty = min(action.qty, max_by_inv, max_by_exp)
                    if action.qty <= 0:
                        continue
                pending_sell += action.qty
                out.append(action)

        # Final two-sided invariant check.
        bid2 = next((a for a in out if a.side == Side.BUY), None)
        ask2 = next((a for a in out if a.side == Side.SELL), None)
        if bid2 is not None and ask2 is not None and bid2.price_ticks >= ask2.price_ticks:
            # Deterministic safe fallback: drop risk-increasing side.
            if inventory >= 0:
                out = [a for a in out if a.side != Side.BUY]
            else:
                out = [a for a in out if a.side != Side.SELL]

        return RiskDecision(allowed=True, actions=out, reason="ok", circuit_breaker=False)
