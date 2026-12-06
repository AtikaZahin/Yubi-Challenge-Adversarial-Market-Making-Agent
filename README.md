# Adversarial Market-Making (LOB) — `AdversarialMarketMaker`

Deterministic, event-driven limit-order-book market-making simulator with an adversarially robust quoting agent (`AdversarialMarketMaker` / `AvellanedaStoikovQuoter`), hard pre-trade `RiskGuard`, streaming microstructure/toxicity signals, and runtime invariants (INV-1..INV-6). Pure Python, integer-tick accounting.

## End-to-end run command (< 3 minutes)

```bash
python -m src.main --mode sample --seed 7
```

This single command runs the deterministic sample simulation and prints structured JSON metrics (PnL, drawdown, fill ratio, latency). No external services or datasets required.

## Other verified commands

```bash
python -m src.main --mode benchmark --seed 42          # multi-seed ablation (JSON + table)
python -m src.main --mode tournament --seed 42         # multi-seed tournament (JSON + table)
python -m pytest -v                                     # full test/invariant suite
```

Docker (end-to-end):

```bash
docker build -t yubi-mm . && docker run --rm yubi-mm
```

## System overview

- **Order book (`src/engine/order_book.py`)**: int-tick FIFO matching (price-time), limit/market, cancel/amend-replace, post-only, self-trade prevention.
- **Signals (`src/signals/features.py`, `src/signals/toxicity.py`)**: causal O(1) EWMA features (microprice, imbalance, vol, arrival) and toxicity (flow imbalance burst, sweep intensity/depth depletion, cancel/trade spike, signed post-fill adverse markout, realized-spread feedback) with fast-rise/slow-decay scoring.
- **Strategy (`src/strategy/quoter.py`)**: Avellaneda–Stoikov reservation `r = micro - q*gamma_eff*sigma_eff^2*H - urgency` (inventory/toxicity/markout pressure), volatility+toxicity+adverse-spread premium, calm touch-join for inventory-reducing side, directional side-pulling on one-sided toxic sweeps/spoof signals, queue-priority hysteresis, non-linear inventory skew/size near max inventory.
- **Risk (`src/strategy/risk_guard.py`)**: hard caps (inventory incl. pending/open exposure, order size, price collar, crossed-quote guard, positive-int lots), deterministic shrink/reject, drawdown circuit breaker, markout/toxicity-aware exposure tightening.
- **Simulator (`src/engine/simulator.py`)**: seeded deterministic event loop (logical latency clock); agents: `mm_naive` (`NaiveSymmetricMM`), `mm_inventory` (`InventoryOnlyMM` ablation), `mm_adaptive` (`AdversarialMarketMaker`); scenarios: `calm`, `high_vol`, `toxic_informed`, `spoof_and_sweep`, `flash_crash`, `tournament_mixed`.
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
          | cash/inv/pnl|      | (O(1) EWMA)   (reservation/skew  |
          | latency/dd  |      |  markout/spread) + side-pulling)  |
          +------+------+      +-------+---------------------------+
                 ^                     | QuoteIntent(s)
                 |                     v
                 |              +------+------+
                 +--------------| RiskGuard   |  INV-1..INV-6 runtime checks
                   fills/limits | hard caps   |  (book/ledger/latency/consv)
                                +-------------+
```

## Reproducible benchmark (actual local run)

Command: `python -m src.main --mode benchmark --seed 42` (5 seeds × 6 regimes = 30 runs/agent, 19000 ticks, 7.58s, 2508 ticks/s, 7524 decisions/s). Environment: Python 3.12.2, Windows-11 10.0.26300, `numpy==1.26.4`, `pytest==8.2.2`.

| agent | net_pnl_mean | net_pnl_median | sharpe | dd_mean | dd_median | inv_std | realized/quoted | adv_markout_loss | fill% | p50/p95/p99 us |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NaiveSymmetricMM | -1392.93 | -81.00 | -0.0128 | 1894.17 | 715.50 | 9.36 | 1.50/3.31 | 0.35 | 40.04 | 0/0/0 |
| InventoryOnlyMM | -960.30 | -155.50 | -0.0023 | 1259.27 | 277.50 | 4.56 | 2.19/2.88 | 0.31 | 8.68 | 0/0/0 |
| AdversarialMarketMaker | -219.00 | -8.00 | -0.0104 | 278.10 | 87.50 | 1.69 | 1.79/2.83 | 0.80 | 0.63 | 1/1/1 |

Per-scenario net PnL mean (Naive / InventoryOnly / Adaptive): calm `0.40/-1.20/1.00`, high_vol `61.40/122.00/3.20`, toxic_informed `-782.00/-581.60/-85.20`, spoof_and_sweep `-764.40/403.20/43.00`, flash_crash `-3498.20/-4140.60/-687.00`, tournament_mixed `-3374.80/-1563.60/-589.00`. Adaptive gives the lowest mean/median drawdown and inventory variance and materially limits toxic/crash losses while keeping p99 decision latency at 1 us.

## Project layout

```text
src/
  engine/ (order_book.py, simulator.py)  execution/ (ledger.py)
  signals/ (features.py, toxicity.py)    strategy/ (quoter.py, risk_guard.py)
  invariants.py  main.py
tests/ (order_book, ledger, features/toxicity, quoter/risk, invariants, adversarial, fuzz)
Dockerfile  Makefile  pyproject.toml  requirements.txt  README.md  SUBMISSION.md
```
