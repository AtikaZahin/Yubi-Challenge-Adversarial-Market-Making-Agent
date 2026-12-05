from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from typing import Any, Dict, List

from src.engine.simulator import run_benchmark, run_scenario


def _format_table(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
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
    parser.add_argument("--format", choices=["json", "table", "both"], default="json")
    args = parser.parse_args()

    if args.mode == "benchmark":
        payload = run_benchmark(seed=args.seed, steps=args.steps)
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
