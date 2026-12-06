from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict
from typing import Any, Dict, List

from src.engine.simulator import run_scenario, scenario_config, MarketSimulator


SCENARIOS = ["calm", "high_vol", "toxic_informed", "spoof_and_sweep", "flash_crash", "tournament_mixed"]
AGENTS = ["mm_naive", "mm_inventory", "mm_adaptive"]
LABELS = {
    "mm_naive": "NaiveSymmetricMM",
    "mm_inventory": "InventoryOnlyMM",
    "mm_adaptive": "AdversarialMarketMaker",
}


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


def _std(values: List[float]) -> float:
    return float(statistics.pstdev(values)) if values else 0.0


def run_comparison(
    *,
    mode: str = "benchmark",
    seed: int = 42,
    seeds: int = 5,
    steps: int | None = None,
    scenarios: List[str] | None = None,
) -> Dict[str, Any]:
    """Multi-seed, multi-regime comparison across all MM agents."""
    scenario_names = list(scenarios) if scenarios else list(SCENARIOS)
    seed_list = [int(seed) + i for i in range(max(1, int(seeds)))]

    per_agent: Dict[str, Dict[str, List[float]]] = {
        a: {
            "pnl": [],
            "realized_spread": [],
            "quoted_spread": [],
            "adverse_markout_loss": [],
            "adverse_fills": [],
            "sharpe": [],
            "max_drawdown": [],
            "inventory_std": [],
            "fill_ratio": [],
            "latency_p50_us": [],
            "latency_p95_us": [],
            "latency_p99_us": [],
            "total_volume": [],
        }
        for a in AGENTS
    }
    per_scenario_agent: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    scenario_rows: List[Dict[str, Any]] = []
    total_steps = 0
    total_agent_decisions = 0
    t0 = time.perf_counter()
    for sc_name in scenario_names:
        per_scenario_agent.setdefault(sc_name, {a: {k: [] for k in per_agent[a].keys()} for a in AGENTS})
        for s in seed_list:
            cfg = scenario_config(sc_name, seed=s, steps=steps)
            cfg.check_runtime_invariants = True
            cfg.max_p99_latency_us = 2000.0
            sim = MarketSimulator(cfg)
            res = sim.run(mode=mode)
            total_steps += cfg.steps
            row_agents = []
            for a in res.agents:
                aid = str(a["agent_id"])
                if aid not in per_agent:
                    continue
                m = per_agent[aid]
                sm = per_scenario_agent[sc_name][aid]
                pnl = float(a["pnl_total_ticks"])
                realized = float(a.get("avg_realized_spread_ticks", 0.0) or 0.0)
                quoted = float(a.get("avg_quoted_spread_ticks", 0.0) or 0.0)
                adv_loss = float(a.get("avg_post_fill_adverse_markout_ticks", 0.0) or 0.0)
                adv_fills = float(a["adverse_fills_count"])
                sharpe = float(a["sharpe_per_step"])
                dd = float(a["max_drawdown_ticks"])
                inv_std = float(a.get("inventory_std", 0.0) or 0.0)
                fill_ratio = float(a["fill_ratio"])
                p50 = float(a["latency_p50_us"])
                p95 = float(a["latency_p95_us"])
                p99 = float(a["latency_p99_us"])
                vol = float(a["total_volume"])
                values = {
                    "pnl": pnl,
                    "realized_spread": realized,
                    "quoted_spread": quoted,
                    "adverse_markout_loss": adv_loss,
                    "adverse_fills": adv_fills,
                    "sharpe": sharpe,
                    "max_drawdown": dd,
                    "inventory_std": inv_std,
                    "fill_ratio": fill_ratio,
                    "latency_p50_us": p50,
                    "latency_p95_us": p95,
                    "latency_p99_us": p99,
                    "total_volume": vol,
                }
                for k, v in values.items():
                    m[k].append(v)
                    sm[k].append(v)
                total_agent_decisions += cfg.steps  # one decision opportunity per step per MM
                row_agents.append({
                    "agent_id": aid,
                    "label": LABELS.get(aid, aid),
                    "net_pnl_ticks": pnl,
                    "realized_spread_ticks": realized,
                    "quoted_spread_ticks": quoted,
                    "adverse_markout_loss_ticks": adv_loss,
                    "adverse_fills": int(adv_fills),
                    "sharpe_per_step": sharpe,
                    "max_drawdown_ticks": dd,
                    "inventory_std": inv_std,
                    "fill_ratio": fill_ratio,
                    "latency_p50_us": p50,
                    "latency_p95_us": p95,
                    "latency_p99_us": p99,
                })
            scenario_rows.append({
                "scenario": sc_name,
                "seed": s,
                "steps": cfg.steps,
                "agents": row_agents,
            })
    wall = max(1e-9, time.perf_counter() - t0)
    throughput = total_steps / wall
    decision_throughput = total_agent_decisions / wall

    def summarize(metric_map: Dict[str, List[float]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, vals in metric_map.items():
            out[f"{k}_mean"] = _mean(vals)
            out[f"{k}_median"] = _median(vals)
        out["runs"] = len(metric_map.get("pnl", []))
        return out

    summary: List[Dict[str, Any]] = []
    for aid in AGENTS:
        m = per_agent[aid]
        row = {
            "agent_id": aid,
            "label": LABELS.get(aid, aid),
            "runs": len(m["pnl"]),
            "net_pnl_mean": _mean(m["pnl"]),
            "net_pnl_median": _median(m["pnl"]),
            "realized_spread_mean": _mean(m["realized_spread"]),
            "realized_spread_median": _median(m["realized_spread"]),
            "quoted_spread_mean": _mean(m["quoted_spread"]),
            "quoted_spread_median": _median(m["quoted_spread"]),
            "adverse_markout_loss_mean": _mean(m["adverse_markout_loss"]),
            "adverse_markout_loss_median": _median(m["adverse_markout_loss"]),
            "adverse_fills_mean": _mean(m["adverse_fills"]),
            "adverse_fills_median": _median(m["adverse_fills"]),
            "sharpe_mean": _mean(m["sharpe"]),
            "sharpe_median": _median(m["sharpe"]),
            "max_drawdown_mean": _mean(m["max_drawdown"]),
            "max_drawdown_median": _median(m["max_drawdown"]),
            "inventory_std_mean": _mean(m["inventory_std"]),
            "inventory_std_median": _median(m["inventory_std"]),
            "fill_ratio_mean": _mean(m["fill_ratio"]),
            "fill_ratio_median": _median(m["fill_ratio"]),
            "latency_p50_us_mean": _mean(m["latency_p50_us"]),
            "latency_p95_us_mean": _mean(m["latency_p95_us"]),
            "latency_p99_us_mean": _mean(m["latency_p99_us"]),
            "latency_p99_us_p95_across_runs": _percentile(m["latency_p99_us"], 95),
            "throughput_ticks_per_sec": throughput,
            "decision_throughput_per_sec": decision_throughput,
        }
        summary.append(row)

    per_scenario_summary: List[Dict[str, Any]] = []
    for sc_name in scenario_names:
        sc_row: Dict[str, Any] = {"scenario": sc_name, "agents": []}
        for aid in AGENTS:
            sm = per_scenario_agent[sc_name][aid]
            sc_row["agents"].append({
                "agent_id": aid,
                "label": LABELS.get(aid, aid),
                **summarize(sm),
            })
        per_scenario_summary.append(sc_row)

    return {
        "mode": mode,
        "comparison_type": "multi_seed_multi_regime_ablation" if mode == "benchmark" else "multi_seed_multi_regime_tournament",
        "seeds": seed_list,
        "scenarios": scenario_names,
        "runs_per_agent": len(seed_list) * len(scenario_names),
        "total_steps": total_steps,
        "wall_time_seconds": wall,
        "throughput_ticks_per_sec": throughput,
        "decision_throughput_per_sec": decision_throughput,
        "summary": summary,
        "per_scenario_summary": per_scenario_summary,
        "scenario_runs": scenario_rows,
    }


def run_ablation_benchmark(*, seed: int = 42, seeds: int = 5, steps: int | None = None) -> Dict[str, Any]:
    return run_comparison(mode="benchmark", seed=seed, seeds=seeds, steps=steps, scenarios=SCENARIOS)


def run_tournament(*, seed: int = 42, seeds: int = 5, steps: int | None = None) -> Dict[str, Any]:
    return run_comparison(mode="tournament", seed=seed, seeds=seeds, steps=steps, scenarios=SCENARIOS)


def _format_benchmark_table(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    title = "TOURNAMENT" if payload.get("mode") == "tournament" else "BENCHMARK"
    lines.append(
        f"{title} seeds={payload.get('seeds')} scenarios={payload.get('scenarios')} runs/agent={payload.get('runs_per_agent')}"
    )
    lines.append(
        f"throughput={_fmt(payload.get('throughput_ticks_per_sec'), 1)} ticks/s  decisions={_fmt(payload.get('decision_throughput_per_sec'), 1)}/s  wall={_fmt(payload.get('wall_time_seconds'), 3)}s  total_steps={payload.get('total_steps')}"
    )
    lines.append("")
    header = (
        f"{'agent':<24} {'net_pnl_mean':>12} {'net_pnl_med':>11} {'sharpe':>8} {'dd_mean':>9} {'dd_med':>8} "
        f"{'inv_std':>8} {'realized':>9} {'quoted':>8} {'adv_mkout':>10} {'fill%':>7} {'p50us':>7} {'p95us':>7} {'p99us':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for row in payload.get("summary", []):
        lines.append(
            f"{str(row.get('label','')):<24} "
            f"{_fmt(row.get('net_pnl_mean')):>12} {_fmt(row.get('net_pnl_median')):>11} {_fmt(row.get('sharpe_mean'),4):>8} "
            f"{_fmt(row.get('max_drawdown_mean')):>9} {_fmt(row.get('max_drawdown_median')):>8} {_fmt(row.get('inventory_std_mean')):>8} "
            f"{_fmt(row.get('realized_spread_mean')):>9} {_fmt(row.get('quoted_spread_mean')):>8} {_fmt(row.get('adverse_markout_loss_mean')):>10} "
            f"{_fmt(100*float(row.get('fill_ratio_mean',0.0))):>7} "
            f"{_fmt(row.get('latency_p50_us_mean')):>7} {_fmt(row.get('latency_p95_us_mean')):>7} {_fmt(row.get('latency_p99_us_mean')):>7}"
        )

    lines.append("")
    lines.append("Per-scenario net PnL mean (ticks):")
    sc_header = f"{'scenario':<18}" + "".join(f"{LABELS[a][:14]:>16}" for a in AGENTS)
    lines.append(sc_header)
    lines.append("-" * len(sc_header))
    for sc in payload.get("per_scenario_summary", []):
        row = f"{str(sc.get('scenario','')):<18}"
        for a in sc.get("agents", []):
            row += f"{_fmt(a.get('pnl_mean')):>16}"
        lines.append(row)
    return "\n".join(lines)


def _format_table(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    if payload.get("mode") in ("benchmark", "tournament") and "summary" in payload and "per_scenario_summary" in payload:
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
    parser.add_argument("--seeds", type=int, default=5, help="Number of deterministic seeds for multi-seed benchmark/tournament")
    parser.add_argument("--format", choices=["json", "table", "both"], default=None)
    args = parser.parse_args()

    if args.mode == "benchmark":
        payload = run_ablation_benchmark(seed=args.seed, seeds=args.seeds, steps=args.steps)
    elif args.mode == "tournament":
        payload = run_tournament(seed=args.seed, seeds=args.seeds, steps=args.steps)
    else:
        scenario = args.scenario
        if scenario is None:
            scenario = {
                "sample": "calm",
                "stress": "toxic_informed",
            }[args.mode]
        steps = args.steps
        if steps is None:
            steps = {"sample": 300, "stress": 800}[args.mode]
        result = run_scenario(scenario, seed=args.seed, steps=steps, mode=args.mode)
        payload = asdict(result)

    fmt = args.format
    if fmt is None:
        fmt = "both" if args.mode in ("benchmark", "tournament") else "json"

    if fmt in ("json", "both"):
        print(json.dumps(payload, sort_keys=True))
    if fmt in ("table", "both"):
        if fmt == "both":
            print()
        print(_format_table(payload))


if __name__ == "__main__":
    main()
