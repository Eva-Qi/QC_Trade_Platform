# CLAUDE.md -- QC_Trade_Platform

## Project Overview

Standalone crypto trade simulation platform evolved from a QuantConnect-based HFT system.
Focuses on BTCUSD with order book simulation, walk-the-book slippage modeling, order flow
analysis, and ML-driven alpha generation using LightGBM.

Origin: Summer 2025 research project -- adaptive multi-component ML framework for
high-frequency cryptocurrency trading. See `docs/research/SummerProject_EvaQi_Aug15.pdf`.

## Architecture

```
Tick Data -> DataFeed -> EventBus -> [AlphaModel, OrderBook, RiskModel]
                                          |              |           |
                                      Signal         WalkTheBook  SL/TP
                                          |              |           |
                                          +-> Executor <-+     PortfolioTarget
                                                |
                                            Fill + P&L
```

- **Event-driven core engine** (`src/core/engine.py`) replaces QC's Algorithm Framework
- **Pluggable data feeds** (`src/data/base_feed.py` interface) -- Binance WS, Tardis.dev, CSV replay
- **L2 order book** with matching engine (`src/orderbook/`)
- **Walk-the-book** slippage simulation for realistic execution cost modeling
- **LightGBM alpha** with 17-dimensional tick features + 5-stage signal filtering pipeline
- **Dual P&L tracking** (gross/net with fee attribution)
- **Order flow analysis** -- OFI, VPIN, queue position modeling

## Directory Layout

```
src/
  core/       -- Engine, EventBus, Clock, type definitions
  data/       -- DataFeed implementations (Binance, Tardis, CSV)
  orderbook/  -- LimitOrderBook, MatchingEngine, WalkTheBook
  alpha/      -- LightGBM alpha model, feature engineering, signal filtering
  risk/       -- Stop-loss/take-profit, position tracking, trade logger
  execution/  -- Simulated executor, fee models
  analysis/   -- Order flow imbalance, VPIN, toxicity, queue modeling
  utils/      -- Logging, config loader, math utilities
  legacy_qc/  -- Original QuantConnect code (read-only reference)
```

## Key Technical Decisions

1. All monetary calculations use `Decimal` for precision
2. Event bus pattern decouples components (replaces QC Algorithm Framework)
3. Tick data normalized to internal `Tick` dataclass regardless of source
4. Order book uses `SortedDict` from `sortedcontainers` for O(log n) operations
5. All timestamps are UTC nanosecond-precision integers internally
6. Configuration via YAML files in `configs/`, loaded by `src/utils/config_loader.py`

## Code Conventions

- Python 3.11+, type hints required on all public APIs
- Abstract base classes in `base_*.py` files define interfaces
- Logging uses prefix convention: `[ENGINE]`, `[DATA]`, `[BOOK]`, `[ALPHA]`, `[RISK]`, `[EXEC]`
- Tests mirror `src/` structure under `tests/`
- Use `ruff` for linting, `mypy` for type checking

## Build & Run

```bash
pip install -e ".[dev]"
pytest tests/
python scripts/run_backtest.py --config configs/default.yaml
```

## Legacy Code Reference

Original QuantConnect code lives in `src/legacy_qc/` (read-only).

QC dependencies that were removed during migration:
- `from AlgorithmImports import *`
- `QCAlgorithm` base class -> `Engine`
- `Insight` / `InsightDirection` -> custom `Signal` dataclass
- `RollingWindow[Tick]` -> `collections.deque(maxlen=12000)`
- `PortfolioTarget` -> custom `TargetPosition`
- `BrokerageName.BITFINEX` -> YAML config
- `RiskManagementModel` -> `BaseRiskModel`

## Data Sources (Priority Order)

| Source | Type | Cost | Use Case |
|--------|------|------|----------|
| Binance WebSocket | Real-time | Free | Live trades + L2 depth |
| Binance Historical CSV | Offline | Free | Backtesting (data.binance.vision) |
| Tardis.dev | Historical | ~$50-100/mo | Full order book snapshots for walk-the-book |
| CCXT | Unified API lib | Free (OSS) | Multi-exchange abstraction |
| CoinGecko | Reference | Free/Paid | OHLCV, market cap |

## Critical Parameters (from research paper)

- **Fee rate**: 0.2% per side (0.4% round-trip on Bitfinex)
- **Optimal data window**: 30 days (Pearson r=0.046)
- **Delayed rebalance** outperforms immediate by 10x on net returns
- **Tick distribution**: 7.49% trade ticks / 92.51% quote ticks (Bitfinex)
- **LightGBM**: 50 estimators, lr=0.1, max_depth=4, 300-tick prediction horizon
- **Retraining trigger**: every 2000 predictions, min 1000 samples for initial
- **Signal filter**: top/bottom 2% quantile from 1000-prediction buffer
- **Risk**: 1% stop-loss, 3% take-profit (paper tested 0.6% SL / 4% TP)

## Development Roadmap (7 Levels)

- **L1**: Repo setup + file organization (DONE)
- **L2**: Data infrastructure -- Binance WS feed, Tardis historical, CSV replay, normalizer
- **L3**: Order book engine -- L2 book, matching engine, walk-the-book simulation
- **L4**: Order flow analysis -- OFI, VPIN, flow toxicity, queue modeling
- **L5**: Architecture redesign -- fully decouple from QuantConnect, event-driven
- **L6**: ML/Alpha enhancement -- expanded features, ensemble models, regime detection
- **L7**: Risk & execution -- dynamic SL/TP, TWAP/VWAP execution, Kelly sizing

## Known Issues / Tech Debt

- Pearson correlation is only 0.046 -- alpha signal is weak, prioritize execution quality
- Current system is single-asset (BTCUSD) only
- No proper order book simulation yet (legacy uses fill-at-mid assumption)
- Extremeness filter is disabled in legacy code (`ENABLE_EXTREMENESS_FILTER = False`)
- Legacy code mixes CNN naming with LightGBM implementation (class is `CNNAlphaModel` but uses LightGBM)
