# Adversarial Market-Making (LOB) — `AdversarialMarketMaker`

Deterministic, event-driven limit-order-book market-making simulator with an adversarially robust quoting agent (`AdversarialMarketMaker` / `AvellanedaStoikovQuoter`), hard pre-trade `RiskGuard`, streaming microstructure/toxicity signals, and runtime invariants (INV-1..INV-6). Pure Python, integer-tick accounting.

## System overview

- **Order book (`src/engine/order_book.py`)**: int-tick FIFO matching (price-time), limit/market, cancel/amend-replace, post-only, self-trade prevention.
- **Signals (`src/signals/features.py`, `src/signals/toxicity.py`)**: causal O(1) EWMA/Welford features (microprice, imbalance, vol, arrival) and toxicity (flow imbalance burst, sweep intensity, cancel/trade spike, adverse markout) with fast-rise/slow-decay regime scoring.
- **Strategy (`src/strategy/quoter.py`)**: Avellaneda–Stoikov reservation `r_t = micro - q_norm*gamma_eff*sigma_eff^2*H - urgency` (inventory/toxicity/adverse-markout mean reversion), volatility+toxicity+adverse spread premium, inventory-reducing touch-join in calm, defensive pull/backoff on toxic one-sided flow, regime/size hysteresis.
- **Risk (`src/strategy/risk_guard.py`)**: hard caps (inventory incl. pending/open exposure, order size, price collar, crossed-quote guard, positive-int lots), deterministic buy-then-sell shrink/reject, drawdown circuit breaker.
- **Simulator (`src/engine/simulator.py`)**: seeded deterministic event loop (logical latency clock, no replay tables); agents: `mm_naive` (`NaiveSymmetricMM`), `mm_inventory` (`InventoryOnlyMM` ablation), `mm_adaptive` (`AdversarialMarketMaker`); scenarios: calm/high_vol/toxic_informed/spoof_and_sweep/flash_crash/tournament_mixed.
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

## One-command execution (verified < 3 minutes)

```bash
make run
# exact equivalent:
python -m src.main --mode sample --seed 7
```

Docker (build + run, end-to-end < 3 minutes):

```bash
docker build -t yubi-mm . && docker run --rm yubi-mm
```

## Full test & invariant suite

```bash
make test
# verbose (includes fuzz/invariant/adversarial tests):
python -m pytest -v
```

Covers: order-book FIFO/post-only/cancel/amend, ledger PnL/conservation/lifecycle, feature/markout math, toxicity regimes, quoter/risk guard, INV-1..INV-6 runtime checks, adversarial spoof/sweep + toxic-informed survival, and multi-seed randomized fuzz stress (`tests/test_fuzz_invariants.py`: competing MMs, sweeps, cancellations, volatility shocks, deterministic replay).

## Multi-seed ablation benchmark

```bash
python -m src.main --mode benchmark --seed 42 --seeds 5 --format table
# JSON:
python -m src.main --mode benchmark --seed 42 --seeds 5 --format json
```

Compares `NaiveSymmetricMM`, `InventoryOnlyMM`, and `AdversarialMarketMaker` over deterministic seeds/scenarios with mean/median PnL, Sharpe, max drawdown, adverse markouts, fill ratio, p50/p95/p99 latency, and throughput.

## Real benchmark (5 seeds x 4 scenarios, this machine)

Environment: Python 3.12.2, Windows-11 10.0.26300, `numpy==1.26.4`, `pytest==9.2.0`. Command: `python -m src.main --mode benchmark --seed 42 --seeds 5 --format table` (11000 ticks, 4.48s, ~2456 ticks/s).

| agent | pnl_mean | pnl_median | sharpe_mean | dd_mean | dd_median | adverse_mean | fill% | p50/p95/p99 us |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NaiveSymmetricMM | -447.20 | -2.50 | -0.0046 | 619.50 | 172.50 | 3.05 | 37.65 | 0/0/0 |
| InventoryOnlyMM | 14.55 | 0.00 | 0.0083 | 249.75 | 40.00 | 1.80 | 8.07 | 0/0/0 |
| AdversarialMarketMaker | -37.85 | -4.00 | 0.0072 | 90.40 | 19.00 | 0.15 | 1.25 | 1/1/1 |

AdversarialMarketMaker shows the lowest mean/median drawdown and adverse markouts with bounded p99 latency; it trades off fill ratio for toxicity defense.

## Project layout

```text
src/
  engine/ (order_book.py, simulator.py)  execution/ (ledger.py)
  signals/ (features.py, toxicity.py)    strategy/ (quoter.py, risk_guard.py)
  invariants.py  main.py
tests/ (order_book, ledger, features/toxicity, quoter/risk, invariants, adversarial, fuzz)
Dockerfile  Makefile  pyproject.toml  requirements.txt  README.md  SUBMISSION.md
```
