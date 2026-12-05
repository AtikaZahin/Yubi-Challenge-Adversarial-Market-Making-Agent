Submission Header: Problem 3 - Adversarial Market-Making Agent
Candidate Name: <YOUR FULL NAME>
Institution & Roll Identifier: <YOUR COLLEGE | ROLL NUMBER>
GitHub Repository Link: <YOUR REPO URL>
Target Commit Hash: PENDING_FINAL_COMMIT

1. Problem Definition
Build a deterministic, adversarially robust market-making agent for a limit-order-book simulator that preserves capital under toxic flow, spoofing, sweeps, and volatility shocks while quoting competitively in calm markets. The system must satisfy hard risk/consistency invariants (INV-1..INV-6), expose auditable telemetry, and outperform naive baselines on risk-adjusted PnL.

2. Solution Approach with usecase
Flow: ingest LOB snapshot+trades -> update O(1) features/toxicity -> compute reservation+spread -> emit QuoteIntents -> RiskGuard clamps/rejects -> FIFO LOB post-only amend/replace -> ledger records fills/latency/PnL. Usecase (spoof+sweep): spoof inflates imbalance then cancels; one-sided sweep/markout raises toxicity; quoter pulls/stales exposed side, widens spread, unwinds inventory; RiskGuard enforces caps. Trade-offs: wider spread cuts adverse selection but lowers fill ratio; post-only preserves maker queue but may miss crosses; hysteresis reduces churn but adds reaction lag.

3. User Interface Design wherever applicable
CLI: `python -m src.main --mode sample|stress|tournament|benchmark --seed N --seeds M --steps N --format json|table|both`. Output is structured JSON/table: per-agent PnL (realized/unrealized/total), Sharpe/step, max drawdown, inventory, fill/adverse counts, quoted/realized spread, latency p50/p95/p99 (us), throughput, and winner/ablation summary for audit/replay.

4. System Architecture & Technical Approach
Modules: engine (int-tick FIFO LOB), signals, strategy, execution, invariants, simulator. Reservation: `r_t = micro - q_norm*gamma_eff*sigma_eff^2*H - urgency`, where `gamma_eff` scales with toxicity+inventory pressure and urgency is spread-proportional mean reversion (adverse/toxic aware). Spread: observed half-spread + k_vol*sigma + k_tox*tox^2*scale + adverse premium; defensive mode pulls flow-exposed side. O(1)/causal signals: EWMA/Welford vol/imbalance/arrival; toxicity uses EWMA flow imbalance, one-sided sweep ratio, cancel/trade z-spike, fast-rise/slow-decay markout. Integer ticks avoid float rounding; FIFO gives deterministic price-time priority.

5. Invariants, Concurrency & Edge Conditions
INV-1: `best_bid < best_ask` (no crossed book). INV-2: `abs(inventory + pending_exposure) <= max_inventory` hard-capped pre-trade. INV-3: positive-int, finite prices/qty/timestamps. INV-4: `sum(cash)+sum(inventory*mark)==initial_total_cash` conservation. INV-5: same seed/config => identical replay. INV-6: decision latency p99 < 2000us (logical clock). Fuzz/adversarial tests cover competing MMs, cancels, sweeps, jumps/vol shocks, post-only crossing, self-trade prevention, partial fills, drawdown halt.

6. Empirical Benchmarks & Performance Metrics
Env: Python 3.12.2, Windows-11 10.0.26300-SP0, numpy 1.26.4, pytest 9.2.0. Real run: `python -m src.main --mode benchmark --seed 42 --seeds 5 --format table` (5 seeds x 4 scenarios = 20 runs/agent, 11000 ticks, 4.48s, 2456.2 ticks/s). Latency mean p50/p95/p99 (us): Naive 0/0/0, Inventory 0/0/0, Adversarial 1/1/1.

| agent | PnL mean/med | Sharpe | DD mean/med | adverse mean | fill% |
|---|---:|---:|---:|---:|---:|
| NaiveSymmetricMM | -447.20 / -2.50 | -0.0046 | 619.50 / 172.50 | 3.05 | 37.65 |
| InventoryOnlyMM | 14.55 / 0.00 | 0.0083 | 249.75 / 40.00 | 1.80 | 8.07 |
| AdversarialMarketMaker | -37.85 / -4.00 | 0.0072 | 90.40 / 19.00 | 0.15 | 1.25 |

AdversarialMarketMaker minimizes adverse markouts and drawdown with bounded p99 latency (fill-ratio trade-off).

7. Trade-Off Analysis & Scalability Limits
Tighter spreads capture calm flow but increase adverse-selection loss in informed sweeps; toxicity backoff sacrifices fill ratio for survival. Frequent requotes track price but lose queue priority and increase churn; hysteresis/size clamps reduce this. At 10x throughput Python object/GC and dict-book updates bottleneck; remediation: C++/Rust matching core, fixed-point integer structs, pooled orders, lock-free SPSC ring buffer for events, single-writer matcher with immutable snapshots, and vectorized/batched O(1) feature updates.

8. AI Assistance Audit Log (Mandatory)
Tools: Kilo Code (implementation/debug/tests/docs). Gemini/Antigravity: not used. Flaw: early quoter joined calm touch while long and toxicity rose too slowly; adversarial tests showed adverse-fill/drawdown leakage (toxic mean adverse 3.33 vs naive 2.73; spoof 1.73 vs 1.40) and inventory drift. Diagnosis: `pytest -v` failures in `tests/test_adversarial.py` plus seed traces/metrics. Fix: fast-rise markout + one-sided flow/sweep toxicity, spread-proportional inventory urgency, defensive pull of flow-exposed side with unwind-only sizing and strict calm-join gate; verified by `pytest -v` (100 passed) and multi-seed ablation benchmark.
