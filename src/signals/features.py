from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import math

from src.engine.order_book import BookSnapshot


def _safe_float(value: float, default: float = 0.0) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return default
    return float(value)


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass(slots=True)
class FeatureConfig:
    short_vol_alpha: float = 0.20
    medium_vol_alpha: float = 0.05
    trade_rate_alpha: float = 0.10
    depth_levels: int = 5
    eps: float = 1e-12

    def __post_init__(self) -> None:
        for name in ("short_vol_alpha", "medium_vol_alpha", "trade_rate_alpha"):
            v = getattr(self, name)
            if not (0.0 < float(v) <= 1.0):
                raise ValueError(f"{name} must be in (0, 1]")
        if self.depth_levels <= 0:
            raise ValueError("depth_levels must be positive")
        if self.eps <= 0:
            raise ValueError("eps must be positive")


@dataclass(slots=True)
class FeatureSnapshot:
    timestamp: int
    mid_price_ticks: float
    micro_price_ticks: float
    ewma_mid_price_ticks: float
    ewma_micro_price_ticks: float
    spread_ticks: float
    short_vol_ticks: float
    medium_vol_ticks: float
    sigma_short: float
    sigma_long: float
    top_imbalance: float
    depth_imbalance: float
    obi: float
    trade_arrival_rate: float
    arrival_intensity: float
    return_zscore: float
    last_return_ticks: float
    best_bid: Optional[int]
    best_ask: Optional[int]
    last_trade_count: int = 0
    last_trade_qty: int = 0


class StreamingMarketFeatures:
    """Causal, O(1)-per-update market observers.

    Volatility is tracked as EWMA variance of tick returns (price changes in ticks),
    which matches the tick-unit reservation-price formula used by the quoter.
    """

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig()
        self._prev_mid: Optional[float] = None
        self._ewma_mid: Optional[float] = None
        self._ewma_micro: Optional[float] = None
        self._short_var: float = 0.0
        self._medium_var: float = 0.0
        self._trade_rate: float = 0.0
        self._last: Optional[FeatureSnapshot] = None

    @property
    def last(self) -> Optional[FeatureSnapshot]:
        return self._last

    def reset(self) -> None:
        self._prev_mid = None
        self._ewma_mid = None
        self._ewma_micro = None
        self._short_var = 0.0
        self._medium_var = 0.0
        self._trade_rate = 0.0
        self._last = None

    def _reference_mid(self, snapshot: BookSnapshot) -> float:
        if snapshot.mid_price_ticks is not None and math.isfinite(float(snapshot.mid_price_ticks)):
            mid = float(snapshot.mid_price_ticks)
            if mid > 0:
                return mid
        if snapshot.micro_price_ticks is not None and math.isfinite(float(snapshot.micro_price_ticks)):
            micro = float(snapshot.micro_price_ticks)
            if micro > 0:
                return micro
        if snapshot.best_bid is not None and snapshot.best_ask is not None:
            mid = (snapshot.best_bid + snapshot.best_ask) / 2.0
            if mid > 0:
                return mid
        if snapshot.best_bid is not None:
            return float(snapshot.best_bid)
        if snapshot.best_ask is not None:
            return float(snapshot.best_ask)
        if self._prev_mid is not None:
            return self._prev_mid
        return 0.0

    @staticmethod
    def _micro_from_levels(snapshot: BookSnapshot, mid: float) -> float:
        bid_px = snapshot.best_bid
        ask_px = snapshot.best_ask
        bid_sz = max(0, int(snapshot.bid_qty))
        ask_sz = max(0, int(snapshot.ask_qty))
        if bid_px is not None and ask_px is not None and (bid_sz + ask_sz) > 0:
            micro = ((ask_px * bid_sz) + (bid_px * ask_sz)) / float(bid_sz + ask_sz)
            if math.isfinite(micro) and micro > 0:
                return float(micro)
        if snapshot.micro_price_ticks is not None and math.isfinite(float(snapshot.micro_price_ticks)):
            micro = float(snapshot.micro_price_ticks)
            if micro > 0:
                return micro
        return mid

    @staticmethod
    def _imbalance(bid_qty: int, ask_qty: int) -> float:
        bid = max(0, int(bid_qty))
        ask = max(0, int(ask_qty))
        denom = bid + ask
        if denom <= 0:
            return 0.0
        return _clip((bid - ask) / denom, -1.0, 1.0)

    def _depth_imbalance(self, snapshot: BookSnapshot) -> float:
        levels = max(1, int(self.config.depth_levels))
        bid_qty = sum(max(0, int(lvl.qty)) for lvl in snapshot.bids[:levels])
        ask_qty = sum(max(0, int(lvl.qty)) for lvl in snapshot.asks[:levels])
        return self._imbalance(bid_qty, ask_qty)

    def update(
        self,
        snapshot: BookSnapshot,
        *,
        trade_count: int = 0,
        trade_qty: int = 0,
    ) -> FeatureSnapshot:
        if trade_count < 0 or trade_qty < 0:
            raise ValueError("trade_count and trade_qty must be non-negative")

        mid = self._reference_mid(snapshot)
        micro = self._micro_from_levels(snapshot, mid)

        # EWMA mid/micro (causal).
        a_m = self.config.medium_vol_alpha
        if mid > 0:
            self._ewma_mid = mid if self._ewma_mid is None else ((1.0 - a_m) * self._ewma_mid + a_m * mid)
        if micro > 0:
            self._ewma_micro = micro if self._ewma_micro is None else ((1.0 - a_m) * self._ewma_micro + a_m * micro)
        ewma_mid = self._ewma_mid if self._ewma_mid is not None else mid
        ewma_micro = self._ewma_micro if self._ewma_micro is not None else micro

        # Return/volatility update (causal: uses previous mid only).
        if self._prev_mid is None or self._prev_mid <= 0 or mid <= 0:
            ret = 0.0
            warm = False
        else:
            ret = mid - self._prev_mid
            warm = True
        ret2 = ret * ret
        a_s = self.config.short_vol_alpha
        a_l = self.config.medium_vol_alpha
        if warm:
            self._short_var = max(0.0, a_s * ret2 + (1.0 - a_s) * self._short_var)
            self._medium_var = max(0.0, a_l * ret2 + (1.0 - a_l) * self._medium_var)
        short_vol = math.sqrt(self._short_var)
        medium_vol = math.sqrt(self._medium_var)
        scale = max(medium_vol, short_vol, self.config.eps)
        ret_z = _clip(ret / scale, -20.0, 20.0) if warm else 0.0

        top_imb = self._imbalance(snapshot.bid_qty, snapshot.ask_qty)
        depth_imb = self._depth_imbalance(snapshot)

        a_t = self.config.trade_rate_alpha
        self._trade_rate = max(0.0, a_t * float(trade_count) + (1.0 - a_t) * self._trade_rate)

        spread = 0.0
        if snapshot.spread_ticks is not None:
            spread = float(max(0, snapshot.spread_ticks))
        elif snapshot.best_bid is not None and snapshot.best_ask is not None:
            spread = float(max(0, snapshot.best_ask - snapshot.best_bid))

        fs = FeatureSnapshot(
            timestamp=int(snapshot.timestamp),
            mid_price_ticks=_safe_float(mid, 0.0),
            micro_price_ticks=_safe_float(micro, 0.0),
            ewma_mid_price_ticks=_safe_float(ewma_mid, 0.0),
            ewma_micro_price_ticks=_safe_float(ewma_micro, 0.0),
            spread_ticks=_safe_float(spread, 0.0),
            short_vol_ticks=_safe_float(short_vol, 0.0),
            medium_vol_ticks=_safe_float(medium_vol, 0.0),
            sigma_short=_safe_float(short_vol, 0.0),
            sigma_long=_safe_float(medium_vol, 0.0),
            top_imbalance=_safe_float(top_imb, 0.0),
            depth_imbalance=_safe_float(depth_imb, 0.0),
            obi=_safe_float(top_imb, 0.0),
            trade_arrival_rate=_safe_float(self._trade_rate, 0.0),
            arrival_intensity=_safe_float(self._trade_rate, 0.0),
            return_zscore=_safe_float(ret_z, 0.0),
            last_return_ticks=_safe_float(ret, 0.0),
            best_bid=snapshot.best_bid,
            best_ask=snapshot.best_ask,
            last_trade_count=int(trade_count),
            last_trade_qty=int(trade_qty),
        )

        # Store mid for next return calculation only when valid.
        if mid > 0:
            self._prev_mid = mid
        self._last = fs
        return fs


# Backward-compatible alias used by existing components/tests.
class StreamingFeatureEngine(StreamingMarketFeatures):
    pass
