Submission Header: Problem 3 - Adversarial Market-Making Agent
Candidate Name: Atika Zahin
Institution & Roll Identifier: VIT | 23BCE7185
GitHub Repository Link: https://github.com/AtikaZahin/Yubi-Challenge-Adversarial-Market-Making-Agent
Target Commit Hash: <FINAL_40_CHAR_COMMIT_SHA>

1. Problem Definition
Automated market-making (MM) requires continuously quoting competitive two-sided bid and ask prices to capture spread while controlling inventory risk, adverse selection, and toxic order flow. Informed counterparties sweep stale quotes ahead of price moves, causing negative post-trade markouts and inventory accumulation. The objective is a deterministic, invariant-enforcing quoting agent capable of generalising across stress regimes, out-of-sample seeds, and live head-to-head tournament matchups without hardcoded lookup tables.

2. Solution Approach with Usecase
Step-by-step execution flow:
1. Ingest deterministic market, book, trade, and fill events in integer ticks and lots.
2. Update causal O(1) streaming features (micro-price, short/long EWMA volatility, order-book imbalance) and compute a continuous toxicity score in [0, 1] from volume-bucketed flow imbalance, sweep/book-depletion intensity, cancellation bursts, and signed post-fill markouts.
3. Compute an inventory-skewed reservation price and dynamic spread, applying asymmetric quote skew, queue-aware hysteresis, or defensive one-sided/post-only quoting under high toxicity.
4. Pass proposed actions through `RiskGuard` and invariant checks before updating the order book and ledger.
Trade-off rationale: We prioritize realized spread net of markouts and strict risk bounds over aggressive raw fill count, trading occasional missed fills in toxic flow to avoid severe adverse-selection drawdowns.

3. User Interface Design
The system exposes a deterministic CLI (`python -m src.main --mode {sample,stress,tournament,benchmark} --seed <int>`) that runs simulations, prints structured JSON/summary telemetry (PnL, realized vs. quoted spread, adverse markouts, Sharpe, max drawdown, inventory stats, and p50/p95/p99 latencies), and exits cleanly with status code 0.

4. System Architecture & Technical Approach
Modules under `src/`:
- `engine/order_book.py` & `engine/simulator.py`: Price-time FIFO limit order book with integer ticks/lots, post-only and self-trade prevention, L1/L2 snapshots, and seeded synthetic/adversarial/tournament flow generators.
- `signals/features.py` & `signals/toxicity.py`: O(1) causal streaming estimators for micro-price, EWMA volatility, book imbalance, VPIN-style flow imbalance, book exhaustion, and multi-horizon post-fill markouts.
- `strategy/quoter.py` & `strategy/risk_guard.py`: Inventory-skewed reservation pricing (`r_t` shifted by inventory and toxicity-scaled risk aversion), dynamic spread and size modulation, hysteresis to preserve queue priority, and hard inventory/drawdown/price-band enforcement.
- `execution/ledger.py` & `invariants.py`: Position, cash, PnL, markout, latency, and runtime invariant verification.

5. Invariants, Concurrency & Edge Conditions
Guaranteed invariants:
- No crossed two-sided quotes (`bid_ticks < ask_ticks`).
- Hard inventory and open-exposure ceiling (`abs(inventory) + pending_exposure <= max_inventory`).
- Finite positive integer ticks/lots and zero `NaN`/`Inf` values across state, signals, quotes, and PnL.
- Cash plus marked inventory conservation across counterparties and bit-identical replay for identical seeds.
- Sub-2 ms p99 per-tick agent decision latency.
Tested edge cases and adversarial scenarios include empty/one-tick/crossed books, zero liquidity, bursty cancels/amends, informed sweeps, spoofing/sweeps, volatility shocks, flash crashes, and rival MM matchups.

6. Empirical Benchmarks & Performance Metrics
Evaluated locally in Python 3.11/3.12 with seeded `numpy.random.Generator` across `sample`, `stress`, `tournament`, and `benchmark` modes (`--seed 42` and multi-seed runs), completing end-to-end well under the 3-minute limit. Compared against `NaiveSymmetricMM` and `InventoryOnlyMM` ablations, the toxicity- and inventory-aware agent reduces adverse-selection markout exposure and contains drawdowns during informed and sweep regimes while maintaining low microsecond-level per-tick decision latency.

7. Trade-Off Analysis & Scalability Limits
Key trade-offs include tighter spreads/higher fill capture vs. adverse-selection exposure, and frequent quote refreshes vs. FIFO queue priority retention and order churn. At 10x event or agent scale, Python object/snapshot creation and single-threaded book loops become the primary bottleneck; remediation is incremental L2 delta updates, contiguous array/ring-buffer state, and moving matching/signal hot loops to Rust or C++.

8. AI Assistance Audit Log
Tools used: Gemini, Kilo Code, and Antigravity.
Flawed output & fix: Early AI-generated quoting/toxicity logic allowed unhedged inventory accumulation and insufficient defensive reaction during `toxic_informed` and `spoof_and_sweep` tests, causing failed adversarial assertions and negative unrealized PnL drift. Diagnosed via failing `pytest` adversarial checks and inventory/markout inspection, then fixed by tightening toxicity reactivity on adverse markouts and sweeps, adding asymmetric side-pulling/skew, and enforcing stricter inventory unwind and risk-guard bounds verified across `pytest -v`.