from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List

import numpy as np

from src.engine.simulator import MarketSimulator, ScenarioConfig
from src.invariants import (
    check_finite_mapping,
    check_hard_inventory_ceiling,
    check_latency_bound,
    check_no_crossed_quotes,
    check_positive_integer_order,
    check_value_conservation,
)


def _run(cfg: ScenarioConfig):
    sim = MarketSimulator(cfg)
    res = sim.run(mode="fuzz")
    return sim, res


def _assert_sim_invariants(sim: MarketSimulator, res, *, max_p99_latency_us: float) -> None:
    book = sim.book.snapshot(sim.state.ts, depth_levels=10)
    check_no_crossed_quotes(book.best_bid, book.best_ask, context=f"{res.scenario}@{res.seed}")
    for o in sim.book.orders.values():
        check_positive_integer_order(o.price_ticks, o.qty, context=f"{res.scenario}@{res.seed}:{o.order_id}")

    cash = {aid: st.cash_ticks for aid, st in sim.ledger.agents.items()}
    inv = {aid: st.inventory for aid, st in sim.ledger.agents.items()}
    check_value_conservation(
        cash_by_agent=cash,
        inventory_by_agent=inv,
        mark_price_ticks=int(round(sim.book.mid_price_ticks() or sim.state.fundamental_ticks)),
        initial_total_cash_ticks=0,
        context=f"{res.scenario}@{res.seed}",
    )

    check_finite_mapping(asdict(res), context=f"result:{res.scenario}@{res.seed}")
    for agent in res.agents:
        aid = agent["agent_id"]
        inv_now = int(agent["inventory"])
        st = sim.ledger.ensure_agent(aid)
        check_hard_inventory_ceiling(
            inventory=inv_now,
            open_bid_qty=st.open_bid_qty,
            open_ask_qty=st.open_ask_qty,
            max_inventory=sim.cfg.max_inventory,
            context=f"{res.scenario}@{res.seed}:{aid}",
        )
        check_latency_bound(float(agent["latency_p99_us"]), max_p99_us=max_p99_latency_us, context=f"{res.scenario}@{res.seed}:{aid}")


def _random_stress_cfg(seed: int) -> ScenarioConfig:
    rng = np.random.default_rng(seed)
    # randomized but deterministic-per-seed scenario mix (adversarial + competing MMs)
    cfg = ScenarioConfig(
        name="fuzz_random",
        seed=seed,
        steps=int(rng.integers(120, 260)),
        initial_mid_ticks=10_000 + int(rng.integers(-100, 101)) * 5,
        tick_size=1,
        lot_size=1,
        noise_arrival_rate=float(rng.uniform(0.6, 1.8)),
        noise_market_prob=float(rng.uniform(0.10, 0.40)),
        noise_limit_offset_min=1,
        noise_limit_offset_max=int(rng.integers(4, 10)),
        noise_size_min=1,
        noise_size_max=int(rng.integers(3, 8)),
        informed_enabled=bool(rng.random() < 0.8),
        informed_prob=float(rng.uniform(0.10, 0.45)),
        informed_size_min=1,
        informed_size_max=int(rng.integers(4, 10)),
        informed_lookahead=int(rng.integers(1, 4)),
        informed_trigger_ticks=int(rng.integers(1, 4)),
        spoof_enabled=bool(rng.random() < 0.8),
        spoof_prob=float(rng.uniform(0.05, 0.35)),
        spoof_size=int(rng.integers(10, 40)),
        spoof_depth=int(rng.integers(1, 5)),
        spoof_cancel_delay=int(rng.integers(1, 4)),
        vol_sigma_ticks=float(rng.uniform(0.2, 3.5)),
        jump_prob=float(rng.uniform(0.0, 0.08)),
        jump_size_min=3,
        jump_size_max=int(rng.integers(8, 60)),
        regime_shift_prob=float(rng.uniform(0.0, 0.05)),
        liquidity_drought_prob=float(rng.uniform(0.0, 0.08)),
        liquidity_drought_mult=float(rng.uniform(0.1, 0.6)),
        include_naive_mm=True,
        include_inventory_mm=True,
        include_adaptive_mm=True,
        max_inventory=int(rng.integers(15, 50)),
        max_order_qty=int(rng.integers(3, 12)),
        quote_interval=int(rng.integers(1, 4)),
        check_runtime_invariants=True,
        max_p99_latency_us=2000.0,
    )
    return cfg


def test_fuzz_randomized_multiseed_invariants_hold() -> None:
    # Multi-seed fuzz: competing MMs + noise/informed/spoof + shocks/cancellations.
    for seed in range(1, 31):
        cfg = _random_stress_cfg(seed)
        sim, res = _run(cfg)
        _assert_sim_invariants(sim, res, max_p99_latency_us=cfg.max_p99_latency_us)


def test_adversarial_shock_sweeps_and_cancellations_invariants_hold() -> None:
    scenarios = [
        dict(name="toxic_informed", informed_enabled=True, spoof_enabled=False, jump_prob=0.03, vol_sigma_ticks=2.0),
        dict(name="spoof_and_sweep", informed_enabled=True, spoof_enabled=True, jump_prob=0.04, vol_sigma_ticks=2.5),
        dict(name="flash_crash", informed_enabled=True, spoof_enabled=True, jump_prob=0.08, vol_sigma_ticks=3.5, liquidity_drought_prob=0.08),
    ]
    for i, base in enumerate(scenarios):
        for seed in range(100 + i * 20, 110 + i * 20):
            cfg = ScenarioConfig(
                seed=seed,
                steps=220,
                check_runtime_invariants=True,
                include_naive_mm=True,
                include_inventory_mm=True,
                include_adaptive_mm=True,
                max_inventory=30,
                max_order_qty=6,
                max_p99_latency_us=2000.0,
                **base,
            )
            # intensify cancellations/sweeps
            cfg.noise_market_prob = 0.35
            cfg.spoof_prob = 0.35
            cfg.spoof_cancel_delay = 1
            cfg.informed_prob = 0.35
            sim, res = _run(cfg)
            _assert_sim_invariants(sim, res, max_p99_latency_us=cfg.max_p99_latency_us)


def test_deterministic_replay_under_fuzz() -> None:
    for seed in (7, 23, 101):
        cfg = _random_stress_cfg(seed)
        _, r1 = _run(cfg)
        _, r2 = _run(cfg)
        d1 = asdict(r1)
        d2 = asdict(r2)
        # trace is None by default; compare full result payloads
        assert d1 == d2
