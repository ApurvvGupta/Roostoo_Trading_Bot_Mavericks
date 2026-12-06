"""Tests for pluggable strategies, historical backtesting, walk-forward training, and API routes."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from fastapi.testclient import TestClient

from api_server import BotService, create_app
from backtest import BacktestConfig, load_candles_from_csv, run_backtest, simulate_strategy
from strategies import STRATEGY_REGISTRY, create_strategy, list_strategies
from trading_bot_v2 import BotConfig, TradingBotV2


def _synthetic_wave_candles(count: int = 160, base_price: float = 60000.0) -> list[dict]:
    candles = []
    for i in range(count):
        wave = math.sin(i / 6.0) * 600.0 + (i * 8.0)
        close = base_price + wave
        candles.append(
            {
                "time": 1_700_000_000_000 + i * 300_000,
                "open": close - 25.0,
                "high": close + 85.0,
                "low": close - 85.0,
                "close": round(close, 2),
                "volume": 120.0 + (i % 10),
            }
        )
    return candles


def test_all_registered_strategies_instantiate_and_evaluate():
    specs = list_strategies()
    assert len(specs) == len(STRATEGY_REGISTRY)
    candles = _synthetic_wave_candles(80)
    for spec in specs:
        strat = create_strategy(spec["id"])
        strat.warmup(candles[:40])
        out = strat.evaluate()
        assert out["ready"] is True
        assert out["signal"] in {"BUY", "SELL", "HOLD"}


def test_backtest_no_lookahead_and_benchmark_computed():
    candles = _synthetic_wave_candles(120)
    cfg = BacktestConfig(
        symbol="BTC/USD",
        strategy_id="ma_rsi_adx",
        interval="5m",
        initial_balance=100_000.0,
        optimize=False,
    )
    full = run_backtest(candles, cfg)
    assert full["candle_count"] == 120
    assert len(full["equity_curve"]) == 120
    assert full["metrics"]["benchmark_final_equity"] > 0

    # Zero look-ahead invariant: prefix run over first 80 bars must match
    # equity & trades over the first 80 bars of the 120-bar run identically.
    prefix = run_backtest(candles[:80], cfg)
    assert prefix["equity_curve"] == full["equity_curve"][:80]


@pytest.mark.parametrize(("last_price", "signal", "max_hold", "reason"), [
    (100.3, "HOLD", 144, "Trailing stop"),
    (101 * 0.995, "HOLD", 144, "Trailing stop"),
    (101.1, "SELL", 144, "Strategy SELL"),
    (101.1, "HOLD", 2, "Max hold"),
])
def test_backtest_exits_after_trailing_stop_arms(last_price, signal, max_hold, reason):
    closes = [100.0, 101.0, last_price] + [last_price] * 17
    candles = [
        {"time": 1700000000000 + i * 300000, "close": p, "high": p, "low": p}
        for i, p in enumerate(closes)
    ]
    strategy = Mock()
    strategy.evaluate.side_effect = [
        {"signal": action} for action in ["BUY", "HOLD", signal] + ["HOLD"] * 17
    ]
    config = BacktestConfig(slippage_bps=0, max_holding_bars=max_hold)
    with patch("backtest.create_strategy", return_value=strategy):
        result = simulate_strategy(candles, config)
    buy, sale = result["trades"]
    assert buy["bar_index"] == 0
    assert sale["bar_index"] == 2
    assert sale["price"] == pytest.approx(last_price)
    assert sale["reason"].startswith(reason)


@pytest.mark.parametrize(("fresh", "buy_bars"), [(False, [0, 1]), (True, [0, 4])])
def test_reentry_after_sale_on_persistent_buy(fresh, buy_bars):
    prices = [100, 103] + [103] * 18
    candles = [{"time": 1700000000000 + i * 300000, "close": p, "high": p, "low": p}
               for i, p in enumerate(prices)]
    signals = ["BUY", "BUY", "BUY", "HOLD", "BUY"] + ["HOLD"] * 15
    strategy = Mock()
    strategy.evaluate.side_effect = [{"signal": signal} for signal in signals]
    config = BacktestConfig(require_fresh_buy=fresh, use_pullback_filter=False, slippage_bps=0)
    with patch("backtest.create_strategy", return_value=strategy):
        result = simulate_strategy(candles, config)
    assert [t["bar_index"] for t in result["trades"] if t["action"] == "BUY"] == buy_bars


def test_walk_forward_train_and_out_of_sample_test():
    candles = _synthetic_wave_candles(180)
    cfg = BacktestConfig(
        symbol="BTC/USD",
        strategy_id="mean_reversion",
        interval="5m",
        initial_balance=100_000.0,
        train_ratio=0.7,
        optimize=True,
    )
    report = run_backtest(candles, cfg)
    assert report["optimized"] is True
    assert report["split_index"] == 126
    assert report["train_metrics"] is not None
    assert report["test_metrics"] is not None
    assert len(report["top_trials"]) >= 1
    assert set(report["chosen_params"].keys()) == set(
        STRATEGY_REGISTRY["mean_reversion"]["default_params"].keys()
    )


def test_load_candles_from_csv(tmp_path: Path):
    csv_path = tmp_path / "sample.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for i in range(45):
            c = 50000.0 + i * 10.0
            writer.writerow([f"2025-04-01T00:{i:02d}:00Z", c - 5, c + 10, c - 10, c, 100])

    candles = load_candles_from_csv(str(csv_path))
    assert len(candles) == 45
    assert candles[0]["close"] == 50000.0


class _BacktestMarketStub:
    def __init__(self):
        self.last_provider_used = "binance"
        self.last_latency_ms = 5.0
        self.last_error = None
        self._candles = _synthetic_wave_candles(160)

    def get_all_tickers(self, symbols=None, provider=None):
        return {}

    def get_klines(self, symbol: str, interval: str = "5m", limit: int = 300):
        return self._candles[:limit]


def test_backtest_and_strategy_api_endpoints(tmp_path: Path):
    cfg = BotConfig(trade_data_file=str(tmp_path / "td.json"), initial_balance=100_000.0)
    bot = TradingBotV2(config=cfg, market_client=_BacktestMarketStub(), load_persisted=False)
    client = TestClient(create_app(BotService(bot=bot)))

    res_list = client.get("/api/strategies")
    assert res_list.status_code == 200
    assert res_list.json()["active_strategy_id"] == "ma_rsi_adx"
    assert len(res_list.json()["strategies"]) == 4

    res_bt = client.post(
        "/api/backtest/run",
        json={
            "symbol": "BTC/USD",
            "strategy_id": "hackathon_scalper",
            "interval": "5m",
            "limit": 160,
            "require_fresh_buy": True,
            "initial_balance": 100000,
            "optimize": True,
        },
    )
    assert res_bt.status_code == 200
    body = res_bt.json()
    assert body["optimized"] is True
    assert body["require_fresh_buy"] is True
    assert body["test_metrics"] is not None
    assert len(body["equity_curve"]) == 160

    res_sel = client.post(
        "/api/strategy/select",
        json={"strategy_id": "mean_reversion", "params": {"window": 20}},
    )
    assert res_sel.status_code == 200
    assert res_sel.json()["active_strategy_id"] == "mean_reversion"
