from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict
from typing import Any, Dict, List

from src.engine.simulator import run_scenario, scenario_config, MarketSimulator


def _fmt(x: Any, digits: int = 2) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return str(x)
        return f"{x:.{digits}f}"
    return str(x)


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return xs[int(k)]
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def _mean(values: List[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def _median(values: List[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def run_ablation_benchmark(*, seed: int = 42, seeds: int = 20, steps: int | None = None) -> Dict[str, Any]:
    """Multi-seed ablation benchmark across deterministic adversarial scenarios."""
    scenario_names = ["calm", "high_vol", "toxic_informed", "spoof_and_sweep", "flash_crash", "tournament_mixed"]
    seed_list = [int(seed) + i for i in range(max(1, int(seeds)))]
    agents = ["mm_naive", "mm_inventory", "mm_adaptive"]
    labels = {
        "mm_naive": "NaiveSymmetricMM",
        "mm_inventory": "InventoryOnlyMM",
        "mm_adaptive": "AdversarialMarketMaker",
    }

    per_agent: Dict[str, Dict[str, List[float]]] = {
        a: {
            "pnl": [],
            "sharpe": [],
            "max_drawdown": [],
            "adverse_markouts": [],
            "realized_spread": [],
            "fill_ratio": [],
            "latency_p50_us": [],
            "latency_p95_us": [],
            "latency_p99_us": [],
            "total_volume": [],
        }
        for a in agents
    }
    scenario_rows: List[Dict[str, Any]] = []
    total_steps = 0
    t0 = time.perf_counter()
    for sc_name in scenario_names:
        for s in seed_list:
            cfg = scenario_config(sc_name, seed=s, steps=steps)
            cfg.check_runtime_invariants = True
            cfg.max_p99_latency_us = 2000.0
            sim = MarketSimulator(cfg)
            res = sim.run(mode="benchmark")
            total_steps += cfg.steps
            row_agents = []
            for a in res.agents:
                aid = str(a["agent_id"])
                if aid not in per_agent:
                    continue
                m = per_agent[aid]
                m["pnl"].append(float(a["pnl_total_ticks"]))
                m["sharpe"].append(float(a["sharpe_per_step"]))
                m["max_drawdown"].append(float(a["max_drawdown_ticks"]))
                m["adverse_markouts"].append(float(a["adverse_fills_count"]))
                m["realized_spread"].append(float(a.get("avg_realized_spread_ticks", 0.0) or 0.0))
                m["fill_ratio"].append(float(a["fill_ratio"]))
                m["latency_p50_us"].append(float(a["latency_p50_us"]))
                m["latency_p95_us"].append(float(a["latency_p95_us"]))
                m["latency_p99_us"].append(float(a["latency_p99_us"]))
                m["total_volume"].append(float(a["total_volume"]))
                row_agents.append({
                    "agent_id": aid,
                    "label": labels.get(aid, aid),
                    "pnl_total_ticks": float(a["pnl_total_ticks"]),
                    "max_drawdown_ticks": float(a["max_drawdown_ticks"]),
                    "adverse_fills_count": int(a["adverse_fills_count"]),
                })
            scenario_rows.append({
                "scenario": sc_name,
                "seed": s,
                "steps": cfg.steps,
                "agents": row_agents,
            })
    wall = max(1e-9, time.perf_counter() - t0)
    throughput = total_steps / wall

    summary: List[Dict[str, Any]] = []
    for aid in agents:
        m = per_agent[aid]
        summary.append({
            "agent_id": aid,
            "label": labels.get(aid, aid),
            "runs": len(m["pnl"]),
            "pnl_mean": _mean(m["pnl"]),
            "pnl_median": _median(m["pnl"]),
            "net_pnl_mean": _mean(m["pnl"]),
            "net_pnl_median": _median(m["pnl"]),
            "sharpe_mean": _mean(m["sharpe"]),
            "sharpe_median": _median(m["sharpe"]),
            "max_drawdown_mean": _mean(m["max_drawdown"]),
            "max_drawdown_median": _median(m["max_drawdown"]),
            "adverse_markouts_mean": _mean(m["adverse_markouts"]),
            "adverse_markouts_median": _median(m["adverse_markouts"]),
            "realized_spread_mean": _mean(m["realized_spread"]),
            "realized_spread_median": _median(m["realized_spread"]),
            "fill_ratio_mean": _mean(m["fill_ratio"]),
            "fill_ratio_median": _median(m["fill_ratio"]),
            "latency_p50_us_mean": _mean(m["latency_p50_us"]),
            "latency_p95_us_mean": _mean(m["latency_p95_us"]),
            "latency_p99_us_mean": _mean(m["latency_p99_us"]),
            "latency_p99_us_p95_across_runs": _percentile(m["latency_p99_us"], 95),
            "throughput_ticks_per_sec": throughput,
        })

    return {
        "mode": "benchmark",
        "benchmark_type": "multi_seed_ablation",
        "seeds": seed_list,
        "scenarios": scenario_names,
        "runs_per_agent": len(seed_list) * len(scenario_names),
        "total_steps": total_steps,
        "wall_time_seconds": wall,
        "throughput_ticks_per_sec": throughput,
        "summary": summary,
        "scenario_runs": scenario_rows,
    }


def _format_benchmark_table(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(
        f"ABLATION BENCHMARK seeds={payload.get('seeds')} scenarios={payload.get('scenarios')} runs/agent={payload.get('runs_per_agent')}"
    )
    lines.append(
        f"throughput={_fmt(payload.get('throughput_ticks_per_sec'), 1)} ticks/s wall={_fmt(payload.get('wall_time_seconds'), 3)}s total_steps={payload.get('total_steps')}"
    )
    lines.append("")
    header = (
        f"{'agent':<24} {'net_pnl_mean':>12} {'net_pnl_med':>11} {'sharpe':>8} {'dd_mean':>9} {'dd_med':>8} "
        f"{'realized_spread':>15} {'adv_mkout':>10} {'fill%':>7} {'p50us':>7} {'p95us':>7} {'p99us':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for row in payload.get("summary", []):
        lines.append(
            f"{str(row.get('label','')):<24} "
            f"{_fmt(row.get('net_pnl_mean')):>12} {_fmt(row.get('net_pnl_median')):>11} {_fmt(row.get('sharpe_mean'),4):>8} "
            f"{_fmt(row.get('max_drawdown_mean')):>9} {_fmt(row.get('max_drawdown_median')):>8} "
            f"{_fmt(row.get('realized_spread_mean')):>15} {_fmt(row.get('adverse_markouts_mean')):>10} {_fmt(100*float(row.get('fill_ratio_mean',0.0))):>7} "
            f"{_fmt(row.get('latency_p50_us_mean')):>7} {_fmt(row.get('latency_p95_us_mean')):>7} {_fmt(row.get('latency_p99_us_mean')):>7}"
        )
    return "\n".join(lines)


def _format_table(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    if payload.get("mode") == "benchmark" and payload.get("benchmark_type") == "multi_seed_ablation":
        return _format_benchmark_table(payload)
    if payload.get("mode") == "benchmark":
        lines.append(f"BENCHMARK seed={payload.get('seed')}")
        lines.append("scenario                 winner           pnl_total    max_dd   inv   fills")
        for sc in payload.get("scenarios", []):
            summ = sc.get("summary", {})
            winner = summ.get("winner") or "-"
            row = next((a for a in sc.get("agents", []) if a.get("agent_id") == winner), None)
            pnl = row.get("pnl_total_ticks") if row else None
            dd = row.get("max_drawdown_ticks") if row else None
            inv = row.get("inventory") if row else None
            fills = row.get("total_volume") if row else None
            lines.append(
                f"{sc.get('scenario',''):<24} {winner:<16} {str(pnl):>10} {str(dd):>8} {str(inv):>5} {str(fills):>7}"
            )
        lines.append("winner_counts: " + json.dumps(payload.get("winner_counts", {}), sort_keys=True))
        return "\n".join(lines)

    lines.append(
        f"MODE={payload.get('mode')} SCENARIO={payload.get('scenario')} SEED={payload.get('seed')} STEPS={payload.get('steps')}"
    )
    lines.append(
        f"mid={payload.get('final_mid_ticks')} fundamental={payload.get('final_fundamental_ticks')} last_trade={payload.get('last_trade_price_ticks')}"
    )
    lines.append("agent            kind              pnl_total   realized unreal   inv   max_dd  fill% maker%  p95us")
    for a in payload.get("agents", []):
        lines.append(
            f"{a.get('agent_id',''):<16} {a.get('kind',''):<17} "
            f"{float(a.get('pnl_total_ticks',0)):>10.2f} {float(a.get('pnl_realized_ticks',0)):>8.2f} {float(a.get('pnl_unrealized_ticks',0)):>6.2f} "
            f"{int(a.get('inventory',0)):>5} {float(a.get('max_drawdown_ticks',0)):>7.2f} "
            f"{100*float(a.get('fill_ratio',0)):>5.1f} {100*float(a.get('maker_fill_ratio',0)):>6.1f} "
            f"{float(a.get('latency_p95_us',0)):>7.2f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic market-making simulator")
    parser.add_argument("--mode", choices=["sample", "stress", "tournament", "benchmark"], default="sample")
    parser.add_argument("--scenario", default=None, help="Scenario preset (default depends on mode)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seeds", type=int, default=20, help="Number of deterministic seeds for multi-seed benchmark (benchmark mode)")
    parser.add_argument("--format", choices=["json", "table", "both"], default="json")
    args = parser.parse_args()

    if args.mode == "benchmark":
        payload = run_ablation_benchmark(seed=args.seed, seeds=args.seeds, steps=args.steps)
    else:
        scenario = args.scenario
        if scenario is None:
            scenario = {
                "sample": "calm",
                "stress": "toxic_informed",
                "tournament": "tournament_mixed",
            }[args.mode]
        steps = args.steps
        if steps is None:
            steps = {"sample": 300, "stress": 800, "tournament": 800}[args.mode]
        result = run_scenario(scenario, seed=args.seed, steps=steps, mode=args.mode)
        payload = asdict(result)

    if args.format in ("json", "both"):
        print(json.dumps(payload, sort_keys=True))
    if args.format in ("table", "both"):
        if args.format == "both":
            print()
        print(_format_table(payload))


if __name__ == "__main__":
    main()
