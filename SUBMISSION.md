Submission Header: Problem 3 - Adversarial Market-Making Agent
Candidate Name: <YOUR FULL NAME>
Institution & Roll Identifier: <YOUR COLLEGE | ROLL NUMBER>
GitHub Repository Link: <YOUR REPO URL>
Target Commit Hash: PENDING_FINAL_COMMIT

1. Problem Definition
Build a deterministic, adversarially robust market-making agent for a limit-order-book simulator that preserves capital under toxic flow, spoofing, and sweeps while quoting competitively in calm markets. The system must satisfy hard risk/consistency invariants (INV-1..INV-6), expose auditable telemetry, and outperform naive baselines on risk-adjusted PnL.

2. Solution Approach with usecase
Step flow: ingest LOB snapshot+trades -> update O(1) features/toxicity -> compute reservation+spread -> emit QuoteIntents -> RiskGuard clamps/rejects -> LOB post-only amend/replace -> ledger records fills/latency/PnL. Usecase (toxic_informed sweep): buy pressure raises flow/sweep/markout toxicity; quoter pulls/stales ASK, keeps unwind side, widens spread; RiskGuard enforces caps. Trade-offs: wider spread reduces adverse selection but lowers fill ratio; post-only preserves maker role/queue but may miss crosses; hysteresis cuts churn but slows reaction.

3. User Interface Design wherever applicable
CLI (`python -m src.main`): `--mode sample|stress|tournament|benchmark --seed N --steps N --format json|table|both`. Structured output reports per-agent PnL (realized/unrealized/total), Sharpe/step, max drawdown, inventory, fill/adverse counts, quoted/realized spread, and latency p50/p95/p99 (us), plus winner summary and full JSON for audit/replay.

4. System Architecture & Technical Approach
Modules: engine (FIFO int-tick LOB), signals, strategy, execution, invariants, simulator. Reservation: `r_t = micro - q_norm*gamma_eff*sigma_eff^2*H - urgency`, where `gamma_eff` scales with toxicity and inventory pressure; urgency adds spread-proportional mean reversion (adverse-markout/toxic aware). Spread: observed half-spread + k_vol*sigma + k_tox*tox^2*scale + adverse premium; defensive mode pulls flow-exposed side. O(1)/causal: EWMA/Welford for vol/imbalance/arrival; toxicity uses EWMA flow imbalance, sweep ratio, cancel/trade z-spike, fast-rise/slow-decay markout. Integer ticks avoid float rounding; FIFO gives deterministic price-time priority.

5. Invariants, Concurrency & Edge Conditions
INV-1: `best_bid < best_ask` (no crossed book). INV-2: `abs(inventory + pending_buy - pending_sell) <= max_inventory` hard-capped pre-trade. INV-3: positive-int, finite prices/qty/timestamps. INV-4: `sum(cash)+sum(inventory*mark)==initial_total_cash` (conservation). INV-5: same seed/config => identical trades/PnL hash. INV-6: decision latency p99 < 2000us (logical clock). Edge cases: post-only crossing, cancel/amend race-by-sequence, self-trade prevention, partial fills, drawdown halt, spoof cancel burst, flash/jump sweep, zero-vol cold start.

6. Empirical Benchmarks & Performance Metrics
Env: Python 3.12.2, Windows-11 10.0.26300-SP0, numpy 1.26.4, pytest 9.2.0. Command: `python -m src.main --mode benchmark --seed 42 --format both` (2200 ticks, 0.83s, ~2650 ticks/s). Latency (mm_adaptive): p50/p95/p99 = 1/1/1 us.

| scenario | agent | PnL | maxDD | Sharpe | adv | vol | inv |
|---|---|---:|---:|---:|---:|---:|---:|
| calm | naive | 2.0 | 4.0 | 0.0450 | 0 | 4 | 2 |
| calm | adaptive | -1.0 | 4.0 | 0.0061 | 0 | 3 | 1 |
| high_vol | naive | -9.0 | 13.0 | -0.0349 | 0 | 4 | -4 |
| high_vol | adaptive | -5.0 | 6.0 | -0.0500 | 0 | 1 | -1 |
| toxic_informed | naive | 24.0 | 185.0 | 0.0001 | 7 | 61 | 11 |
| toxic_informed | adaptive | -49.0 | 74.0 | 0.0142 | 0 | 38 | -2 |
| spoof_and_sweep | naive | -1553.0 | 2689.0 | -0.0479 | 11 | 288 | -14 |
| spoof_and_sweep | adaptive | -233.0 | 249.0 | -0.0531 | 1 | 134 | -4 |

Adaptive reduced adverse fills and drawdown vs Naive in toxic/spoof (0/1 vs 7/11; 74/249 vs 185/2689); inventory stayed within caps.

7. Trade-Off Analysis & Scalability Limits
Tighter spreads capture calm flow but increase adverse-selection loss under informed sweeps; toxicity/adverse backoff sacrifices fill ratio for survival. Frequent requotes improve price tracking but lose queue priority and add churn; hysteresis/size clamps reduce this. At 10x throughput Python object/GC overhead and dict/list book operations bottleneck; remediation: C++/Rust core, lock-free SPSC ring buffer for events, fixed-point integer structs, pooled orders, vectorized batch feature updates, and single-writer matching with immutable snapshots for readers.

8. AI Assistance Audit Log (Mandatory)
Tools: Kilo Code (implementation/debug), Gemini/Antigravity (not used in this run). Flaw: initial quoter used a calm-touch rule that joined bid even when long and lacked a fast toxicity path; in toxic_informed/spoof seeds it accumulated inventory and adverse fills (e.g. adverse 3.33 mean vs naive 2.73 in toxic test). Diagnosis: `pytest -v` failures in `tests/test_adversarial.py` plus seed trace showed high fill volume into one-sided flow and stale ASK/BID. Fix: added fast-rise markout/flow-sweep toxicity, spread-proportional inventory urgency, defensive pull of flow-exposed side + unwind-only sizing, and strict calm-join gate; re-ran `pytest -v` (97 passed) and benchmark.
