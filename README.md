# Adversarial Market-Making (LOB) — `AdversarialMarketMaker`

Deterministic, event-driven limit-order-book market-making simulator with an adversarially robust quoting agent (`AdversarialMarketMaker` / `AvellanedaStoikovQuoter`), hard pre-trade `RiskGuard`, streaming microstructure/toxicity signals, and runtime invariants (INV-1..INV-6). Pure Python, integer-tick accounting.

## System overview

- **Order book (`src/engine/order_book.py`)**: int-tick FIFO matching (price-time), limit/market, cancel/amend-replace, post-only, self-trade prevention.
- **Signals (`src/signals/features.py`, `src/signals/toxicity.py`)**: causal O(1) EWMA/Welford features (microprice, imbalance, vol, arrival) and toxicity (flow imbalance burst, sweep intensity, cancel/trade spike, adverse markout) with fast-rise/slow-decay regime scoring.
- **Strategy (`src/strategy/quoter.py`)**: Avellaneda–Stoikov reservation price `r_t = micro - q_norm*gamma_eff*sigma_eff^2*horizon` (inventory + toxicity + adverse-markout urgency), volatility/toxicity/adverse spread premium, inventory-reducing touch-join in calm, defensive pull/backoff on toxic one-sided flow, regime/size hysteresis.
- **Risk (`src/strategy/risk_guard.py`)**: hard caps (inventory incl. pending/open exposure, order size, price collar, crossed-quote guard, positive-int lots), deterministic buy-then-sell shrink/reject, drawdown circuit breaker.
- **Simulator (`src/engine/simulator.py`)**: seeded deterministic event loop (logical latency clock, no replay tables); agents: `mm_naive`, `mm_inventory` (ablation), `mm_adaptive` (full); scenarios: calm/high_vol/toxic_informed/spoof_and_sweep/flash_crash/tournament_mixed.
- **Invariants (`src/invariants.py`)**: INV-1 no crossed book, INV-2 hard inventory ceiling, INV-3 positive-int/finite, INV-4 value conservation, INV-5 deterministic replay, INV-6 latency bound.

## Architecture

```text
                         +---------------------------+
 scenario seed + cfg --->|   MarketSimulator (loop)  |---> JSON/table report
 (deterministic RNG)     |  logical clock + latency  |     (PnL, Sharpe, DD, p99)
                         +-------------+-------------+
                                       |
                 +---------------------+----------------------+
                 |                     |                      |
          +------v------+      +-------v--------+     +-------v-------+
          |  LOB (FIFO) |<---->|  MM agents     |     | Noise/Informed|
          | int ticks   | fills| naive/inventory|     | /Spoof agents |
          | post-only   |      | adaptive_mm    |     +---------------+
          +------+------+      +-------+--------+
                 |                     |
                 | book/trades          | snapshot + own fills
                 v                     v
          +------+------+      +-------+---------------------------+
          |   Ledger    |      | Features -> Toxicity -> Quoter    |
          | cash/inv/pnl|      | (O(1) EWMA/Welford)  (reservation |
          | latency/dd  |      |   adverse markout)    + spread)   |
          +------+------+      +-------+---------------------------+
                 ^                     | QuoteIntent(s)
                 |                     v
                 |              +------+------+
                 +--------------| RiskGuard   |  INV-1..INV-6 runtime checks
                   fills/limits | hard caps   |  (book/ledger/latency/consv)
                                +-------------+
```

## One-command execution (end-to-end < 3 minutes)

```bash
make run
# equivalent:
python -m src.main --mode sample --seed 7
```

Docker (build + run):

```bash
docker build -t yubi-mm . && docker run --rm yubi-mm
```

## Full test & invariant suite

```bash
make test
# verbose:
python -m pytest -v
```

Covers: order-book FIFO/post-only/cancel/amend, ledger PnL/conservation/lifecycle, feature/markout math, toxicity regimes, quoter/risk guard, INV-1..INV-6 runtime checks, adversarial spoof/sweep + toxic-informed survival.

## Multi-regime benchmarks

```bash
python -m src.main --mode benchmark --seed 42 --format both
python -m src.main --mode stress --seed 7
python -m src.main --mode tournament --seed 7 --format table
python -m src.main --mode sample --seed 42   # quick JSON smoke
```

Modes: `sample` (calm demo), `stress` (high_vol), `tournament` (mixed adversarial), `benchmark` (calm/high_vol/toxic_informed/spoof_and_sweep). All runs deterministic for a given seed; runtime invariants enabled.

## Real benchmark (seed=42, this machine)

Environment: Python 3.12.2, Windows-11 10.0.26300, `numpy==1.26.4`, `pytest==9.2.0`. Throughput: 2200 ticks / 0.83s ≈ **2650 ticks/sec** (benchmark mode, 4 scenarios).

| scenario | agent | pnl_total_ticks | max_dd_ticks | sharpe/step | adverse_fills | volume | inv | p99 latency us |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| calm | mm_naive | 2.00 | 4.00 | 0.0450 | 0 | 4 | 2 | 0 |
| calm | mm_inventory | -6.00 | 12.00 | 0.0073 | 0 | 3 | 3 | 0 |
| calm | **mm_adaptive** | -1.00 | 4.00 | 0.0061 | 0 | 3 | 1 | 1 |
| high_vol | mm_naive | -9.00 | 13.00 | -0.0349 | 0 | 4 | -4 | 0 |
| high_vol | **mm_inventory** | -2.00 | 4.00 | -0.0201 | 0 | 1 | -1 | 0 |
| high_vol | mm_adaptive | -5.00 | 6.00 | -0.0500 | 0 | 1 | -1 | 1 |
| toxic_informed | **mm_naive** | 24.00 | 185.00 | 0.0001 | 7 | 61 | 11 | 0 |
| toxic_informed | mm_inventory | -11.00 | 124.00 | -0.0427 | 2 | 102 | 4 | 0 |
| toxic_informed | mm_adaptive | -49.00 | 74.00 | 0.0142 | 0 | 38 | -2 | 1 |
| spoof_and_sweep | mm_naive | -1553.00 | 2689.00 | -0.0479 | 11 | 288 | -14 | 0 |
| spoof_and_sweep | **mm_inventory** | 106.00 | 378.00 | 0.0431 | 6 | 734 | -4 | 0 |
| spoof_and_sweep | mm_adaptive | -233.00 | 249.00 | -0.0531 | 1 | 134 | -4 | 1 |

Notes: adaptive MM keeps p99 decision latency at 1us (logical clock), enforces hard caps (max inv observed within limit), and shows lower adverse fills / lower drawdown than naive in toxic+spoof regimes in this run (adverse 0/1 vs 7/11; DD 74/249 vs 185/2689); benchmark winners vary by seed/regime (seed-42 winner counts: naive 2, inventory 2).

## Project layout

```text
src/
  engine/ (order_book.py, simulator.py)  execution/ (ledger.py)
  signals/ (features.py, toxicity.py)    strategy/ (quoter.py, risk_guard.py)
  invariants.py  main.py
tests/ (order_book, ledger, features/toxicity, quoter/risk, invariants, adversarial)
Dockerfile  Makefile  pyproject.toml  README.md  SUBMISSION.md
```
