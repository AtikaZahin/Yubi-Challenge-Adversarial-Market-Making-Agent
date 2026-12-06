Submission Header: Problem 3 - Adversarial Market-Making Agent
Candidate Name: Atika Zahin
Institution & Roll Identifier: VIT | 23BCE7185
GitHub Repository Link: https://github.com/AtikaZahin/Yubi-Challenge-Adversarial-Market-Making-Agent
Target Commit Hash: <FINAL_40_CHAR_COMMIT_SHA>

1. Problem Definition
Market makers quote two-sided prices to capture spread while controlling inventory and adverse selection. Informed or spoofing flow can sweep stale quotes, creating negative post-fill markouts and inventory blow-ups. The goal is a deterministic, invariant-safe quoting agent that generalizes across calm, volatile, toxic, spoof/sweep, flash-crash, and tournament regimes without hardcoded price tables or seed logic.

2. Solution Approach with Usecase
Execution flow: (1) ingest deterministic LOB/trade/fill events (integer ticks/lots); (2) compute causal O(1) features (microprice, EWMA vol, imbalance) and toxicity from signed flow imbalance, sweep intensity/depth depletion, cancel/trade spikes, and signed post-fill markout plus realized-spread feedback; (3) compute Avellaneda–Stoikov reservation price with inventory/toxicity/markout pressure and a volatility-scaled spread; (4) apply calm touch-join for inventory-reducing side, directional side-pulling when one-sided sweep/spoof toxicity is detected, queue-priority hysteresis, and non-linear inventory skew/size near `max_inventory`; (5) enforce `RiskGuard` caps (inventory+pending exposure, size, collar, crossed quotes, drawdown) before book updates/ledger. Trade-off: prioritize net realized spread and bounded risk over raw fill volume.

3. User Interface Design
CLI: `python -m src.main --mode {sample,stress,tournament,benchmark} --seed <int> [--seeds N] [--format json|table|both]`. Benchmark/tournament print structured JSON plus a readable comparison table and exit 0.

4. System Architecture & Technical Approach
`engine/order_book.py`: FIFO price-time book, limit/market/cancel/amend, post-only, self-trade prevention. `signals/features.py`,`toxicity.py`: O(1) EWMA microstructure + multi-horizon adverse-markout/realized-spread/depth-depletion toxicity. `strategy/quoter.py`: reservation/skew/spread, anti-sweep side-pulling, hysteresis, non-linear unwind sizing. `strategy/risk_guard.py`: hard pre-trade gates and markout-aware exposure tightening. `execution/ledger.py`: cash/inventory/PnL, markouts, latency stats. `engine/simulator.py`: seeded deterministic scenarios and Naive/InventoryOnly/Adaptive ablation agents.

5. Invariants, Concurrency & Edge Conditions
INV-1 no crossed quotes (`bid<ask`); INV-2 hard inventory ceiling including pending/open exposure; INV-3 positive integer ticks/lots and finite values (no NaN/Inf); INV-4 cash+marked-inventory conservation; INV-5 deterministic replay for same seed/config; INV-6 sub-2ms p99 decision latency. Tested edges: empty/one-tick books, zero liquidity, cancels/amends, bursts, informed sweeps, spoof-and-sweep, volatility shocks, flash crashes, and multi-seed fuzz.

6. Empirical Benchmarks & Performance Metrics
Local run (Python 3.12.2, Win11, numpy==1.26.4, pytest==8.2.2): `python -m src.main --mode benchmark --seed 42` (5 seeds × 6 regimes = 30 runs/agent, 19000 ticks, 7.58s, 2508 ticks/s, 7524 decisions/s). Mean/median: Naive netPnL `-1392.93/-81.00`, Sharpe `-0.0128`, DD `1894.17/715.50`, inv std `9.36`, realized/quoted `1.50/3.31`, adverse-markout loss `0.35`, fill `40.04%`, p99 `0us`. InventoryOnly `-960.30/-155.50`, Sharpe `-0.0023`, DD `1259.27/277.50`, inv std `4.56`, `2.19/2.88`, adv loss `0.31`, fill `8.68%`, p99 `0us`. Adaptive `-219.00/-8.00`, Sharpe `-0.0104`, DD `278.10/87.50`, inv std `1.69`, `1.79/2.83`, adv loss `0.80`, fill `0.63%`, p99 `1us`. Per-scenario netPnL means (Naive/Inventory/Adaptive): calm `0.40/-1.20/1.00`, high_vol `61.40/122.00/3.20`, toxic `-782.00/-581.60/-85.20`, spoof_sweep `-764.40/403.20/43.00`, flash_crash `-3498.20/-4140.60/-687.00`, tournament `-3374.80/-1563.60/-589.00`. Adaptive has lowest DD/inventory variance and smallest toxic/crash losses.

7. Trade-Off Analysis & Scalability Limits
Tighter spreads improve calm fills but raise adverse-selection loss; adaptive widens/pulls vulnerable side when markout/toxicity/depth-depletion signals spike, accepting lower fill ratio. Queue-priority hysteresis avoids cancel/replace churn on 1-tick noise but can delay retreat; urgency overrides this near inventory limits. At 10x events/agents, Python object churn and per-step snapshot/walk costs dominate; remediation: incremental L2 deltas/ring buffers, cached per-agent exposure, numpy/struct arrays or Rust/C++ hot loops, and batched latency sampling.

8. AI Assistance Audit Log
Tools: Gemini, Kilo Code, Antigravity. Real flaw: while adding markout-aware risk tightening in `RiskGuard`, generated code called `math.ceil` but omitted `import math`; `pytest -v` failed immediately with `NameError: name 'math' is not defined` across adversarial/invariant/risk tests (74 failed, 26 passed). Diagnosis: ran full `pytest -v`, inspected traceback to `risk_guard.py` filter path. Fix: added `import math`, reran `pytest -v` to green (101 passed). Also validated behavior with `--mode sample --seed 7/42`, benchmark/tournament multi-seed runs, and invariant/fuzz suites to confirm no regression.
