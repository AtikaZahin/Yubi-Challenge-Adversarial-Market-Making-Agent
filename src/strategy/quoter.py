from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import math

from src.engine.order_book import Side
from src.signals.features import FeatureSnapshot
from src.signals.toxicity import ToxicitySnapshot


@dataclass(slots=True)
class QuoteConfig:
    base_half_spread_ticks: int = 2
    min_half_spread_ticks: int = 1
    max_half_spread_ticks: int = 80
    gamma: float = 0.10
    gamma_toxicity_scale: float = 1.5
    horizon: float = 1.0
    vol_floor_ticks: float = 0.0  # 0 => adaptive/structural floor
    k_vol: float = 0.75
    k_tox: float = 2.0
    spread_scale: float = 6.0
    adverse_markout_buffer_ticks: float = 1.5
    toxicity_defensive_threshold: float = 0.75
    extreme_sweep_toxicity: float = 0.90
    defensive_size_factor: float = 0.5
    min_quote_qty: int = 1
    max_quote_qty: int = 10
    max_inventory: int = 20
    price_hysteresis_ticks: int = 1
    size_hysteresis: int = 1
    tick_size: int = 1
    post_only: bool = True

    def __post_init__(self) -> None:
        if self.min_half_spread_ticks <= 0 or self.base_half_spread_ticks <= 0:
            raise ValueError("half spreads must be positive")
        if self.max_half_spread_ticks < self.min_half_spread_ticks:
            raise ValueError("max_half_spread_ticks must be >= min_half_spread_ticks")
        if self.gamma < 0 or self.gamma_toxicity_scale < 0:
            raise ValueError("gamma values must be non-negative")
        if self.horizon <= 0 or not math.isfinite(float(self.horizon)):
            raise ValueError("horizon must be positive and finite")
        if self.vol_floor_ticks < 0 or not math.isfinite(float(self.vol_floor_ticks)):
            raise ValueError("vol_floor_ticks must be finite and non-negative")
        if self.min_quote_qty <= 0 or self.max_quote_qty < self.min_quote_qty:
            raise ValueError("invalid quote size bounds")
        if self.max_inventory <= 0:
            raise ValueError("max_inventory must be positive")
        if self.price_hysteresis_ticks < 0 or self.size_hysteresis < 0:
            raise ValueError("hysteresis must be non-negative")
        if self.tick_size <= 0:
            raise ValueError("tick_size must be positive")
        if not (0.0 < self.defensive_size_factor <= 1.0):
            raise ValueError("defensive_size_factor must be in (0,1]")
        if not (0.0 <= self.toxicity_defensive_threshold <= 1.0):
            raise ValueError("toxicity_defensive_threshold must be in [0,1]")
        if not (0.0 <= self.extreme_sweep_toxicity <= 1.0):
            raise ValueError("extreme_sweep_toxicity must be in [0,1]")


@dataclass(slots=True)
class QuoteIntent:
    side: str
    price_ticks: int
    qty: int
    post_only: bool = True
    reason: str = "quote"


@dataclass(slots=True)
class QuoteDecision:
    timestamp: int
    reservation_price_ticks: float
    target_bid_ticks: int
    target_ask_ticks: int
    bid_qty: int
    ask_qty: int
    bid: Optional[QuoteIntent]
    ask: Optional[QuoteIntent]
    toxicity_score: float = 0.0
    regime: str = "CALM"
    defensive_mode: bool = False
    reason: str = "ok"


class AdversarialMarketMaker:
    """Avellaneda-Stoikov inspired quoter with toxicity-adaptive controls."""

    def __init__(self, config: QuoteConfig | None = None) -> None:
        self.config = config or QuoteConfig()
        self._last_bid: Optional[QuoteIntent] = None
        self._last_ask: Optional[QuoteIntent] = None

    @property
    def last_bid(self) -> Optional[QuoteIntent]:
        return self._last_bid

    @property
    def last_ask(self) -> Optional[QuoteIntent]:
        return self._last_ask

    def reset(self) -> None:
        self._last_bid = None
        self._last_ask = None

    def _clamp_half_spread(self, half_spread: float) -> int:
        hs = int(math.ceil(max(float(self.config.min_half_spread_ticks), half_spread)))
        hs = min(hs, int(self.config.max_half_spread_ticks))
        return max(1, hs)

    def _round_price(self, price: float, side: str) -> int:
        tick = self.config.tick_size
        if side == Side.BUY:
            px = int(math.floor(price / tick) * tick)
        elif side == Side.SELL:
            px = int(math.ceil(price / tick) * tick)
        else:
            raise ValueError(f"invalid side: {side}")
        return max(tick, px)

    @staticmethod
    def _toxicity_value(toxicity: Optional[float | ToxicitySnapshot]) -> tuple[float, float, str, float, float, float]:
        if toxicity is None:
            return 0.0, 0.0, "CALM", 0.0, 0.0, 0.0
        if isinstance(toxicity, (int, float)):
            t = max(0.0, min(1.0, float(toxicity)))
            return t, 0.0, "CALM", 0.0, 0.0, 0.0
        t = max(0.0, min(1.0, float(getattr(toxicity, "toxicity_score", 0.0))))
        adverse = max(0.0, float(getattr(toxicity, "adverse_markout", 0.0)))
        regime = str(getattr(toxicity, "regime", "CALM"))
        flow = float(getattr(toxicity, "flow_toxicity", 0.0))
        sweep = float(getattr(toxicity, "sweep_intensity", 0.0))
        premium = float(getattr(toxicity, "adverse_selection_premium_ticks", 0.0))
        return t, adverse, regime, flow, sweep, premium

    def _effective_sigma(self, features: FeatureSnapshot) -> float:
        """Scale-free volatility estimate with structural tick floor."""
        sigma = max(
            float(getattr(features, "sigma_short", features.short_vol_ticks)),
            float(getattr(features, "sigma_long", features.medium_vol_ticks)),
            0.0,
        )
        structural = max(float(self.config.tick_size) * 0.25, float(self.config.vol_floor_ticks))
        spread = max(0.0, float(getattr(features, "spread_ticks", 0.0)))
        spread_floor = spread * 0.25
        return max(sigma, structural, spread_floor, 1e-9)

    def _compute_reservation_price(self, features: FeatureSnapshot, position: int, toxicity: Optional[float | ToxicitySnapshot]) -> float:
        micro = float(features.micro_price_ticks)
        if not math.isfinite(micro) or micro <= 0:
            micro = float(features.mid_price_ticks)
        if not math.isfinite(micro) or micro <= 0:
            micro = 1.0

        q = int(position)
        q_norm = max(-1.0, min(1.0, q / float(self.config.max_inventory)))
        sigma_eff = self._effective_sigma(features)
        spread = max(float(getattr(features, "spread_ticks", 0.0)), float(self.config.tick_size))
        tox_score, adverse_markout, regime, _, _, _ = self._toxicity_value(toxicity)
        # Scale-free risk aversion: rises with toxicity and with inventory pressure.
        # Super-linear near max inventory to force unwind when exposure is extreme.
        abs_q = abs(q_norm)
        inv_nl = abs_q + (abs_q ** 3) + max(0.0, (abs_q - 0.7) / 0.3) ** 2
        inv_pressure = 1.0 + 1.5 * inv_nl
        tox_pressure = 1.0 + float(self.config.gamma_toxicity_scale) * (tox_score * tox_score)
        gamma_eff = float(self.config.gamma) * tox_pressure * inv_pressure
        # Volatility term + spread-based urgency floor so inventory unwinds even in calm/low-vol.
        vol_term = gamma_eff * (sigma_eff * sigma_eff) * float(self.config.horizon)
        urgency_term = (0.20 + 0.45 * tox_score + 0.35 * adverse_markout + 0.50 * (abs_q ** 2)) * spread * abs_q
        if regime == "TOXIC_FLOW":
            urgency_term *= 1.15
        skew = math.copysign(vol_term + urgency_term, q_norm) if q_norm != 0 else 0.0
        return micro - skew

    def _adaptive_defensive_threshold(self, features: FeatureSnapshot) -> float:
        base = float(self.config.toxicity_defensive_threshold)
        shock = abs(float(getattr(features, "return_zscore", 0.0)))
        shock_norm = max(0.0, min(1.0, shock / 6.0))
        adaptive = base - 0.20 * shock_norm
        return max(0.45, min(0.90, adaptive))

    def _quote_sizes(self, position: int, toxicity: Optional[float | ToxicitySnapshot], features: FeatureSnapshot) -> tuple[int, int, bool, str]:
        q = int(position)
        q_norm = max(-1.0, min(1.0, q / float(self.config.max_inventory)))
        max_q = int(self.config.max_quote_qty)
        min_q = int(self.config.min_quote_qty)
        tox_score, adverse_markout, regime, flow_tox, sweep, _ = self._toxicity_value(toxicity)
        defensive_threshold = self._adaptive_defensive_threshold(features)
        defensive = tox_score >= defensive_threshold or regime == "TOXIC_FLOW" or adverse_markout >= 0.20
        depth_depletion = float(getattr(toxicity, "depth_depletion", 0.0)) if toxicity is not None else 0.0
        markout_ticks = float(getattr(toxicity, "markout_ewma_ticks", 0.0)) if toxicity is not None else 0.0

        # Non-linear inventory scaling: sizes skew more steeply as |q| approaches max.
        abs_q = abs(q_norm)
        inv_pressure = abs_q + 0.75 * (abs_q ** 3) + 0.75 * max(0.0, (abs_q - 0.65) / 0.35) ** 2
        signed_pressure = math.copysign(inv_pressure, q_norm) if q_norm != 0 else 0.0
        bid_scale = max(0.0, 1.0 - max(0.0, signed_pressure))
        ask_scale = max(0.0, 1.0 - max(0.0, -signed_pressure))
        if q > 0:
            ask_scale = min(1.0, ask_scale + 0.45 * inv_pressure)
            bid_scale *= max(0.05, 1.0 - 0.90 * inv_pressure)
        elif q < 0:
            bid_scale = min(1.0, bid_scale + 0.45 * inv_pressure)
            ask_scale *= max(0.05, 1.0 - 0.90 * inv_pressure)

        if defensive:
            bid_scale *= self.config.defensive_size_factor
            ask_scale *= self.config.defensive_size_factor
            # In defensive mode prefer smallest size to limit adverse selection.
            max_q_def = max(min_q, int(math.ceil(max_q * self.config.defensive_size_factor)))
        else:
            max_q_def = max_q

        bid_qty = min(max_q_def, max(min_q, int(round(max_q_def * max(0.0, bid_scale)))))
        ask_qty = min(max_q_def, max(min_q, int(round(max_q_def * max(0.0, ask_scale)))))

        if q >= self.config.max_inventory:
            bid_qty = 0
            ask_qty = max(min_q, max_q)
        elif q <= -self.config.max_inventory:
            bid_qty = max(min_q, max_q)
            ask_qty = 0

        reason = "ok"
        strong_flow = abs(flow_tox) >= 0.55 and (sweep >= 0.35 or depth_depletion >= 0.35)
        extreme = tox_score >= self.config.extreme_sweep_toxicity or (defensive and strong_flow)
        # Pull the side that would INCREASE adverse exposure.
        # flow_tox > 0 => aggressive buys dominate (price pressure up): our ASK gets lifted (adverse sell if stale).
        # flow_tox < 0 => aggressive sells dominate (price pressure down): our BID gets hit (adverse buy if stale).
        flow_dir = 0
        if flow_tox > 0.20 or (sweep > 0.30 and flow_tox > 0.05) or (depth_depletion > 0.45 and flow_tox > 0.05):
            flow_dir = 1
        elif flow_tox < -0.20 or (sweep > 0.30 and flow_tox < -0.05) or (depth_depletion > 0.45 and flow_tox < -0.05):
            flow_dir = -1
        # Depth depletion with directional imbalance is a sweep/spoof warning even before markout confirms.
        if flow_dir == 0 and depth_depletion > 0.55 and abs(flow_tox) > 0.10:
            flow_dir = 1 if flow_tox > 0 else -1

        if extreme or defensive or flow_dir != 0 or regime == "TOXIC_FLOW" or adverse_markout >= 0.20 or markout_ticks > 0.5:
            if flow_dir > 0:
                # Buy-sweep: ASK is vulnerable (can be lifted into toxic upside).
                # BID is non-vulnerable; keep it passive/active but not risk-increasing.
                if q > 0:
                    bid_qty = 0  # don't add to long
                    ask_qty = min(max_q_def, max(min_q, ask_qty))  # keep unwind ask
                    reason = "defensive_unwind_ask"
                elif q < 0:
                    bid_qty = min(max_q_def, max(min_q, bid_qty))  # cover short is safe in buy pressure
                    ask_qty = 0  # don't add short into buy pressure
                    reason = "defensive_pull_ask_keep_bid"
                else:
                    bid_qty = min(bid_qty, min_q)  # keep non-vulnerable side active but small
                    ask_qty = 0
                    reason = "defensive_pull_ask_keep_bid"
            elif flow_dir < 0:
                # Sell-sweep: BID vulnerable, ASK non-vulnerable.
                if q < 0:
                    ask_qty = 0  # don't add to short
                    bid_qty = min(max_q_def, max(min_q, bid_qty))  # keep unwind bid
                    reason = "defensive_unwind_bid"
                elif q > 0:
                    ask_qty = min(max_q_def, max(min_q, ask_qty))  # unwind long is safe
                    bid_qty = 0  # don't add long into sell pressure
                    reason = "defensive_pull_bid_keep_ask"
                else:
                    ask_qty = min(ask_qty, min_q)
                    bid_qty = 0
                    reason = "defensive_pull_bid_keep_ask"
            elif defensive or regime == "TOXIC_FLOW" or adverse_markout >= 0.20:
                # Defensive but no clear direction: quote smaller on both sides.
                bid_qty = min(bid_qty, min_q)
                ask_qty = min(ask_qty, min_q)
                reason = "defensive_small"

        # When inventory is large, avoid adding risk even in calm flow.
        abs_q = abs(q_norm)
        if abs_q > 0.6:
            if q > 0:
                bid_qty = 0 if abs_q > 0.85 else min(bid_qty, min_q)
                ask_qty = max(ask_qty, min_q)  # keep unwind side alive
            else:
                ask_qty = 0 if abs_q > 0.85 else min(ask_qty, min_q)
                bid_qty = max(bid_qty, min_q)
        # Super-linear unwind near hard cap.
        if abs_q >= 0.95:
            if q > 0:
                bid_qty = 0
                ask_qty = max(ask_qty, max(1, max_q_def // 2))
            elif q < 0:
                ask_qty = 0
                bid_qty = max(bid_qty, max(1, max_q_def // 2))

        # Adverse markout feedback: if recent realized spread is negative, shrink both sides.
        if markout_ticks > 0.25 and abs_q < 0.95:
            shrink = max(min_q, int(math.ceil(max_q_def * max(0.2, 1.0 - min(0.8, markout_ticks / 2.0)))))
            if q >= 0:
                bid_qty = min(bid_qty, shrink)
            if q <= 0:
                ask_qty = min(ask_qty, shrink)

        return bid_qty, ask_qty, defensive, reason

    def _apply_hysteresis(
        self,
        side: str,
        target_price: int,
        target_qty: int,
        *,
        half_spread_ticks: int,
        sigma_eff: float,
        toxicity_score: float,
        urgency: float = 0.0,
    ) -> tuple[int, int, bool]:
        prev = self._last_bid if side == Side.BUY else self._last_ask
        if prev is None:
            return target_price, target_qty, True
        # Volatility-scaled hysteresis: preserve FIFO queue priority during 1-tick noise.
        tick = max(1.0, float(self.config.tick_size))
        vol_ticks = max(0.0, float(sigma_eff) - (0.25 * tick))  # ignore structural floor
        vol_hyst = vol_ticks / max(tick, 0.5 * float(half_spread_ticks))
        adaptive_price_hyst = max(
            int(self.config.price_hysteresis_ticks),
            int(math.ceil(max(1.0, float(half_spread_ticks)) * (0.10 + 0.18 * min(1.5, vol_hyst) + 0.06 * max(0.0, min(1.0, toxicity_score))))),
        )
        # Do not churn quote size on tiny updates unless urgency is high.
        adaptive_size_hyst = max(
            int(self.config.size_hysteresis),
            int(math.ceil(max(1, self.config.max_quote_qty) * (0.10 + 0.10 * min(1.5, vol_hyst)))),
        )
        # When inventory is extreme, allow faster unwind updates.
        if urgency > 0.75:
            adaptive_price_hyst = max(int(self.config.price_hysteresis_ticks), adaptive_price_hyst // 2)
            adaptive_size_hyst = max(int(self.config.size_hysteresis), 1)
        price_delta = abs(int(target_price) - int(prev.price_ticks))
        qty_delta = abs(int(target_qty) - int(prev.qty))
        changed = (price_delta > adaptive_price_hyst) or (qty_delta > adaptive_size_hyst)
        if not changed:
            return prev.price_ticks, prev.qty, False
        return target_price, target_qty, True

    def compute_quotes(
        self,
        *,
        timestamp: int,
        features: FeatureSnapshot,
        position: int,
        toxicity: Optional[float | ToxicitySnapshot] = None,
    ) -> QuoteDecision:
        tox_score, adverse_markout, regime, flow_tox, sweep, premium = self._toxicity_value(toxicity)
        markout_ticks = float(getattr(toxicity, "markout_ewma_ticks", 0.0)) if toxicity is not None else 0.0
        fill_realized = float(getattr(toxicity, "fill_realized_spread_ewma_ticks", 0.0)) if toxicity is not None else 0.0
        depth_depletion = float(getattr(toxicity, "depth_depletion", 0.0)) if toxicity is not None else 0.0
        reservation = self._compute_reservation_price(features, position, toxicity)
        sigma_eff = self._effective_sigma(features)
        # Use raw volatility for premium (avoid double-counting structural floor).
        sigma_raw = max(
            float(getattr(features, "sigma_short", features.short_vol_ticks)),
            float(getattr(features, "sigma_long", features.medium_vol_ticks)),
            0.0,
        )
        imbalance = abs(float(getattr(features, "obi", features.top_imbalance)))
        adverse_buffer = max(0.0, float(premium), adverse_markout * float(self.config.adverse_markout_buffer_ticks))

        observed_spread = max(0.0, float(getattr(features, "spread_ticks", 0.0)))
        base_half = max(
            float(self.config.min_half_spread_ticks),
            observed_spread * 0.5 if observed_spread > 0 else float(self.config.base_half_spread_ticks),
        )
        tick = max(float(self.config.tick_size), 1e-9)
        # Scale-free spread: volatility and toxicity widen proportionally to local sigma/spread.
        vol_premium = float(self.config.k_vol) * sigma_raw
        tox_premium = float(self.config.k_tox) * (tox_score * tox_score) * float(self.config.spread_scale) * max(1.0, sigma_eff / tick)
        imbalance_premium = 0.25 * imbalance * max(tick, sigma_eff)
        half_spread = base_half + vol_premium + tox_premium + adverse_buffer + imbalance_premium
        # Online realized-spread / markout calibration.
        # Tighten only when realized spread is positive and markout is benign; widen when adverse.
        rs = float(getattr(toxicity, "realized_spread_ewma_ticks", 0.0)) if toxicity is not None else 0.0
        rs_norm = max(-1.0, min(1.0, rs / max(1.0, observed_spread if observed_spread > 0 else tick)))
        markout_norm = max(-1.0, min(1.0, markout_ticks / max(1.0, observed_spread if observed_spread > 0 else tick)))
        fill_norm = max(-1.0, min(1.0, fill_realized / max(1.0, observed_spread if observed_spread > 0 else tick)))
        if rs_norm < 0 or markout_norm > 0.15:
            spread_mult = 1.0 + min(1.2, 1.2 * max(0.0, -rs_norm) + 0.9 * max(0.0, markout_norm) + 0.35 * tox_score)
        else:
            # Tighten only when flow is clearly benign and recent fills captured edge.
            benign = max(0.0, 1.0 - 1.8 * tox_score - 1.2 * adverse_markout - 1.0 * max(0.0, markout_norm))
            capture = max(0.0, min(1.0, 0.5 * rs_norm + 0.5 * fill_norm))
            spread_mult = 1.0 - min(0.18, 0.22 * capture * benign)
        half_spread *= max(0.82, min(2.2, spread_mult))
        half_spread_ticks = self._clamp_half_spread(half_spread)

        raw_bid = reservation - half_spread_ticks
        raw_ask = reservation + half_spread_ticks

        q_norm = max(-1.0, min(1.0, int(position) / float(self.config.max_inventory)))
        abs_q = abs(q_norm)
        skew_ticks = (0.35 + 0.35 * (abs_q ** 2)) * abs_q * half_spread_ticks
        if q_norm > 0:
            raw_bid -= skew_ticks
            raw_ask -= skew_ticks * 0.5
        elif q_norm < 0:
            raw_bid += skew_ticks * 0.5
            raw_ask += skew_ticks

        bid_px = self._round_price(raw_bid, Side.BUY)
        ask_px = self._round_price(raw_ask, Side.SELL)

        defensive_threshold = self._adaptive_defensive_threshold(features)
        best_bid = getattr(features, "best_bid", None)
        best_ask = getattr(features, "best_ask", None)
        has_book = best_bid is not None and best_ask is not None and best_bid < best_ask
        mid = float(getattr(features, "mid_price_ticks", (best_bid + best_ask) / 2.0)) if has_book else float(getattr(features, "mid_price_ticks", reservation))
        # In calm regimes, keep quotes competitive near touch (scale-free: only when not defensive/toxic).
        calm_join = (
            tox_score < min(defensive_threshold, 0.55)
            and adverse_markout < 0.12
            and abs(flow_tox) < 0.38
            and sweep < 0.40
            and depth_depletion < 0.45
            and markout_ticks <= 0.10
            and regime != "TOXIC_FLOW"
        )
        obi = float(getattr(features, "obi", 0.0))
        if calm_join and observed_spread > 0 and has_book:
            max_dist = observed_spread
            # Inventory-reducing side joins touch; risk-increasing side stays at/passive of touch.
            if q_norm > 0:
                ask_px = min(ask_px, int(best_ask))  # reduce long
                bid_px = min(bid_px, int(best_bid) - max(1, int(tick)))  # avoid adding long
            elif q_norm < 0:
                bid_px = max(bid_px, int(best_bid))  # reduce short
                ask_px = max(ask_px, int(best_ask) + max(1, int(tick)))  # avoid adding short
            else:
                bid_px = max(bid_px, int(best_bid))
                ask_px = min(ask_px, int(best_ask))
            # Keep both sides within a spread of mid.
            bid_px = max(bid_px, int(math.floor((mid - max_dist) / tick) * tick))
            ask_px = min(ask_px, int(math.ceil((mid + max_dist) / tick) * tick))
        elif has_book:
            # Uncertain/toxic: asymmetric side-pulling.
            # Pull/widen the vulnerable side; keep non-vulnerable side active for mean-reverting flow.
            backoff = max(1, int(math.ceil(max(1.0, observed_spread) * (0.5 + 2.0 * max(tox_score, adverse_markout, min(1.0, abs(markout_ticks) / 2.0))))))
            buy_pressure = flow_tox > 0.15 or (regime == "TOXIC_FLOW" and flow_tox >= 0) or (obi > 0.35 and tox_score > 0.45) or (depth_depletion > 0.45 and flow_tox > 0.05)
            sell_pressure = flow_tox < -0.15 or (regime == "TOXIC_FLOW" and flow_tox <= 0) or (obi < -0.35 and tox_score > 0.45) or (depth_depletion > 0.45 and flow_tox < -0.05)
            if buy_pressure and not sell_pressure:
                # Vulnerable: ASK. Non-vulnerable: BID (can stay passive/competitive unless adding long).
                ask_px = max(ask_px, int(best_ask) + backoff)
                if q_norm >= 0.2:
                    bid_px = min(bid_px, int(best_bid) - max(1, backoff // 2))
                elif q_norm < -0.1:
                    bid_px = max(bid_px, int(best_bid))  # keep bid to cover short into buy pressure
            elif sell_pressure and not buy_pressure:
                bid_px = min(bid_px, int(best_bid) - backoff)
                if q_norm <= -0.2:
                    ask_px = max(ask_px, int(best_ask) + max(1, backoff // 2))
                elif q_norm > 0.1:
                    ask_px = min(ask_px, int(best_ask))  # keep ask to unwind long into sell pressure
            else:
                # Direction unclear but toxic: pull both sides back modestly.
                if regime == "TOXIC_FLOW" or tox_score >= defensive_threshold or markout_ticks > 0.2:
                    bid_px = min(bid_px, int(best_bid) - max(1, backoff // 2))
                    ask_px = max(ask_px, int(best_ask) + max(1, backoff // 2))
            # Inventory-unwind preference: join touch on reducing side, pull adding side.
            if q_norm > 0.1:
                ask_px = min(ask_px, int(best_ask))  # join touch to unload long
                if not sell_pressure:
                    bid_px = min(bid_px, int(best_bid) - max(1, int(tick)))  # do not add to long
            elif q_norm < -0.1:
                bid_px = max(bid_px, int(best_bid))
                if not buy_pressure:
                    ask_px = max(ask_px, int(best_ask) + max(1, int(tick)))

        min_gap = max(1, int(self.config.tick_size))
        if ask_px <= bid_px:
            mid_tick = int(round(reservation / self.config.tick_size)) * self.config.tick_size
            bid_px = max(self.config.tick_size, mid_tick - min_gap)
            ask_px = bid_px + min_gap

        bid_qty, ask_qty, defensive, reason = self._quote_sizes(position, toxicity, features)
        post_only = bool(self.config.post_only or defensive)

        bid_intent: Optional[QuoteIntent] = None
        ask_intent: Optional[QuoteIntent] = None

        urgency = abs_q
        bid_urgency = urgency if q_norm < 0 else 0.0  # short -> bid reduces risk
        ask_urgency = urgency if q_norm > 0 else 0.0  # long -> ask reduces risk
        if bid_qty > 0:
            px, qty, _ = self._apply_hysteresis(Side.BUY, bid_px, bid_qty, half_spread_ticks=half_spread_ticks, sigma_eff=sigma_eff, toxicity_score=tox_score, urgency=bid_urgency)
            bid_intent = QuoteIntent(side=Side.BUY, price_ticks=px, qty=qty, post_only=post_only, reason=reason)
            self._last_bid = bid_intent
        else:
            self._last_bid = None

        if ask_qty > 0:
            px, qty, _ = self._apply_hysteresis(Side.SELL, ask_px, ask_qty, half_spread_ticks=half_spread_ticks, sigma_eff=sigma_eff, toxicity_score=tox_score, urgency=ask_urgency)
            ask_intent = QuoteIntent(side=Side.SELL, price_ticks=px, qty=qty, post_only=post_only, reason=reason)
            self._last_ask = ask_intent
        else:
            self._last_ask = None

        if bid_intent is not None and ask_intent is not None and bid_intent.price_ticks >= ask_intent.price_ticks:
            # Widen symmetrically around reservation to preserve defensive backoff.
            mid_tick = int(round(reservation / self.config.tick_size)) * self.config.tick_size
            half_gap = max(min_gap, (ask_intent.price_ticks - bid_intent.price_ticks) // 2 + min_gap)
            bid_intent.price_ticks = max(self.config.tick_size, mid_tick - half_gap)
            ask_intent.price_ticks = bid_intent.price_ticks + max(min_gap, 2 * half_gap)
            self._last_bid = bid_intent
            self._last_ask = ask_intent

        return QuoteDecision(
            timestamp=timestamp,
            reservation_price_ticks=float(reservation),
            target_bid_ticks=bid_px,
            target_ask_ticks=ask_px,
            bid_qty=bid_qty,
            ask_qty=ask_qty,
            bid=bid_intent,
            ask=ask_intent,
            toxicity_score=tox_score,
            regime=regime,
            defensive_mode=defensive,
            reason=reason,
        )

    def desired_orders(self, decision: QuoteDecision) -> Dict[str, QuoteIntent]:
        out: Dict[str, QuoteIntent] = {}
        if decision.bid is not None:
            out[Side.BUY] = decision.bid
        if decision.ask is not None:
            out[Side.SELL] = decision.ask
        return out


# Backward-compatible alias.
class AvellanedaStoikovQuoter(AdversarialMarketMaker):
    pass
