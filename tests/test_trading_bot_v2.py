"""Unit and integration-mock tests for trading_bot_v2.py."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from trading_bot_v2 import (
    COMMISSION_RATE,
    CRYPTOS,
    RISK_FREE_RATE,
    TIMEZONE,
    BinanceMarketDataClient,
    BotConfig,
    CoinGeckoMarketDataClient,
    CompositeMarketDataClient,
    MovingAverageCrossoverStrategy,
    RiskManager,
    RoostooAPIClient,
    TradingBotV2,
    calculate_adx,
    calculate_rsi,
)


class FakeMarketClient:
    def __init__(self, quotes: dict[str, dict], candles_by_symbol: dict[str, list[dict]] | None = None):
        self.quotes = quotes
        self.candles_by_symbol = candles_by_symbol or {}
        self.last_provider_used = "binance"
        self.last_latency_ms = 12.5
        self.last_error = None

    def get_all_tickers(self, symbols=None, provider=None):
        if symbols is None:
            return dict(self.quotes)
        return {s: self.quotes[s] for s in symbols if s in self.quotes}

    def get_klines(self, symbol: str, interval: str = "1m", limit: int = 30):
        return self.candles_by_symbol.get(symbol, [])[:limit]


def _make_candles(closes: list[float], spread: float = 1.0) -> list[dict]:
    return [
        {
            "time": 1700000000000 + i * 60000,
            "open": c - 0.2,
            "high": c + spread,
            "low": c - spread,
            "close": c,
            "volume": 100.0 + i,
        }
        for i, c in enumerate(closes)
    ]


def test_original_hackathon_file_preserved():
    orig = Path(__file__).resolve().parent.parent / "Trading_bot.py"
    assert orig.exists()
    content = orig.read_text(encoding="utf-8")
    assert "mock-api.roostoo.com/v3" in content


def test_rsi_and_adx_edge_cases():
    assert calculate_rsi([100.0] * 5, period=14) == 50.0
    assert calculate_rsi([100.0] * 16, period=14) == 50.0
    assert calculate_rsi([100.0 + i for i in range(16)], period=14) == 100.0

    # Length == period * 2 (14) previously caused IndexError; now returns 0.0 safely
    flat = [100.0] * 14
    assert calculate_adx(flat, flat, flat, period=7) == 0.0

    # Flat series with sufficient length should return 0.0 without NaN
    flat_long = [100.0] * 20
    adx_flat = calculate_adx(flat_long, flat_long, flat_long, period=7)
    assert adx_flat == 0.0

    # Strong uptrend produces positive ADX <= 100
    closes = [100.0 + i * 2.0 for i in range(25)]
    highs = [c + 1.0 for c in closes]
    lows = [c - 1.0 for c in closes]
    adx_trend = calculate_adx(highs, lows, closes, period=7)
    assert 0.0 < adx_trend <= 100.0


def test_strategy_signals_buy_sell_hold():
    strat = MovingAverageCrossoverStrategy(short_window=5, long_window=15, rsi_period=14, adx_period=7)
    # Insufficient warmup -> HOLD
    strat.update_price(100.0, 101.0, 99.0)
    assert strat.generate_signal() == "HOLD"

    # Strong steady uptrend -> BUY
    up_candles = _make_candles([100.0 + i * 1.5 for i in range(25)], spread=0.8)
    strat.warmup(up_candles)
    ev_up = strat.evaluate()
    assert ev_up["ready"] is True
    assert ev_up["signal"] == "BUY"

    # Strong steady downtrend -> SELL
    down_candles = _make_candles([200.0 - i * 1.5 for i in range(25)], spread=0.8)
    strat.warmup(down_candles)
    ev_down = strat.evaluate()
    assert ev_down["ready"] is True
    assert ev_down["signal"] == "SELL"


def test_risk_manager_sharpe_ratio():
    assert RISK_FREE_RATE > 0
    rm = RiskManager()
    assert rm.calculate_sharpe_ratio() == 0.0
    rm.update_portfolio(50000.0)
    rm.update_portfolio(50000.0)
    assert rm.calculate_sharpe_ratio() == 0.0
    rm.update_portfolio(50500.0)
    assert rm.calculate_sharpe_ratio() > 0.0


def test_bot_partial_prices_and_timezone_position_age(tmp_path: Path):
    cfg = BotConfig(
        trade_data_file=str(tmp_path / "trade_data.json"),
        initial_balance=50000.0,
        execution_mode="paper",
    )
    quotes = {
        "BTC/USD": {"symbol": "BTC/USD", "name": "Bitcoin", "price": 60000.0, "high": 60500.0, "low": 59500.0, "change_pct": 1.0, "volume": 1000.0, "provider": "binance", "timestamp": datetime.now(TIMEZONE).isoformat()},
        "ETH/USD": {"symbol": "ETH/USD", "name": "Ethereum", "price": 2000.0, "high": 2050.0, "low": 1950.0, "change_pct": 1.0, "volume": 1000.0, "provider": "binance", "timestamp": datetime.now(TIMEZONE).isoformat()},
    }
    candles = {
        "BTC/USD": _make_candles([59000.0 + i * 50.0 for i in range(25)], spread=40.0),
        "ETH/USD": _make_candles([1950.0 + i * 2.0 for i in range(25)], spread=1.5),
    }
    bot = TradingBotV2(config=cfg, market_client=FakeMarketClient(quotes, candles), load_persisted=False)

    # Partial quote set must not crash update_portfolio_value
    summary = bot.run_once(warmup_if_needed=True, persist=True)
    assert summary["portfolio_value"] > 0
    assert (tmp_path / "trade_data.json").exists()

    # Legacy naive BUY timestamp must not raise TypeError in _position_age
    bot.entry_prices["BTC/USD"] = 60000.0
    naive_time = (datetime.now(TIMEZONE) - timedelta(hours=13)).strftime("%Y-%m-%d %H:%M:%S")
    bot.trade_log.append({"timestamp": naive_time, "symbol": "BTC/USD", "action": "BUY", "price": 60000.0, "amount": 0.1})
    assert bot._position_age("BTC/USD") > 3600 * 12


def test_bot_executes_buy_and_profit_exit(tmp_path: Path):
    cfg = BotConfig(trade_data_file=str(tmp_path / "td.json"), initial_balance=10000.0)
    # Create historical prices slightly above current price so pullback filter (price < mean) allows entry
    candles = {"BTC/USD": _make_candles([100.0 + i * 2.0 for i in range(25)], spread=0.5)}
    quotes = {
        "BTC/USD": {"symbol": "BTC/USD", "name": "Bitcoin", "price": 120.0, "high": 121.0, "low": 119.0, "change_pct": 2.0, "volume": 100.0, "provider": "binance", "timestamp": datetime.now(TIMEZONE).isoformat()},
    }
    bot = TradingBotV2(config=cfg, market_client=FakeMarketClient(quotes, candles), load_persisted=False)
    bot.warmup_strategies()
    # Execute buy directly when signal is BUY and price < mean
    bot.historical_prices["BTC/USD"] = [150.0] * 10
    trade = bot.execute_trade("BTC/USD", "BUY", 100.0)
    assert trade is not None
    assert trade["action"] == "BUY"
    qty = bot.holdings["BTC/USD"]
    assert qty > 0
    expected_cash = 10000.0 - qty * 100.0 * (1 + COMMISSION_RATE)
    assert bot.cash == pytest.approx(expected_cash)

    # Price rallies +5% -> triggers profit target exit
    exit_trade = bot.execute_trade("BTC/USD", "HOLD", 105.0)
    assert exit_trade is not None
    assert exit_trade["action"] == "SELL"
    assert "Profit target reached" in exit_trade["exit_reason"]
    assert bot.holdings["BTC/USD"] == 0.0


def test_armed_trailing_stop_survives_restart_and_exits_on_reversal(tmp_path: Path):
    cfg = BotConfig(trade_data_file=str(tmp_path / "state.json"), initial_balance=10000)
    bot = TradingBotV2(config=cfg)
    symbol = "BTC/USD"
    assert bot.execute_trade(symbol, "BUY", 100)["action"] == "BUY"
    for price in (100.5, 101.0, 101.1, 100.9):
        bot.latest_prices[symbol] = price
        assert bot.execute_trade(symbol, "HOLD", price) is None
        if price == 100.5:
            assert bot.trailing_stops[symbol] is None
    assert bot.trailing_stops[symbol] == pytest.approx(101.1 * 0.995)
    bot.save_trade_data()

    restarted = TradingBotV2(config=cfg)
    assert restarted.trailing_stops[symbol] == bot.trailing_stops[symbol]
    restarted.latest_prices[symbol] = 100.3
    sale = restarted.execute_trade(symbol, "HOLD", 100.3)
    assert sale["exit_reason"].startswith("Trailing stop")
    assert restarted.holdings[symbol] == 0
    assert restarted.trailing_stops[symbol] is None


def test_fresh_buy_after_exit_is_per_symbol_and_survives_restart(tmp_path):
    cfg = BotConfig(require_fresh_buy=True, trade_data_file=str(tmp_path / "state.json"))
    bot = TradingBotV2(cfg)
    symbol = "BTC/USD"
    assert bot.execute_trade(symbol, "BUY", 100)["action"] == "BUY"
    assert bot.execute_trade(symbol, "BUY", 103)["action"] == "SELL"
    bot.save_trade_data()
    bot = TradingBotV2(cfg)
    assert bot.execute_trade("ETH/USD", "BUY", 100)["action"] == "BUY"
    bot.execute_trade(symbol, "HOLD", 101, signal_ready=False)
    assert bot.execute_trade(symbol, "BUY", 101) is None
    bot.execute_trade(symbol, "HOLD", 101)
    assert bot.execute_trade(symbol, "BUY", 101)["action"] == "BUY"


def test_provider_clients_inject_api_keys_when_configured():
    class DummyResp:
        def __init__(self, data):
            self._data = data
        def raise_for_status(self):
            return None
        def json(self):
            return self._data

    class DummySession:
        def __init__(self, payload):
            self.payload = payload
            self.calls = []
        def get(self, url, params=None, headers=None, timeout=None):
            self.calls.append((url, params, headers))
            return DummyResp(self.payload)

    b_sess = DummySession([{"symbol": "BTCUSDT", "lastPrice": "60000", "highPrice": "61000", "lowPrice": "59000", "priceChangePercent": "1.5", "quoteVolume": "100000"}])
    b_client = BinanceMarketDataClient(api_key="test-binance-key", session=b_sess)
    b_out = b_client.get_all_tickers(["BTC/USD"])
    assert b_out["BTC/USD"]["price"] == 60000.0
    assert b_sess.calls[0][2]["X-MBX-APIKEY"] == "test-binance-key"

    cg_sess = DummySession({"bitcoin": {"usd": 60100, "usd_24h_change": 1.2, "usd_24h_vol": 999}})
    cg_client = CoinGeckoMarketDataClient(api_key="test-cg-key", is_pro=False, session=cg_sess)
    cg_out = cg_client.get_all_tickers(["BTC/USD"])
    assert cg_out["BTC/USD"]["price"] == 60100.0
    assert cg_sess.calls[0][2]["x-cg-demo-api-key"] == "test-cg-key"

    r_sess = DummySession({"Success": True, "Data": {"BTC/USD": {"LastPrice": 59900, "MaxBid": 59899, "MinAsk": 59901, "Change": -0.01, "UnitTradeValue": 12345}}})
    r_client = RoostooAPIClient(session=r_sess)
    r_out = r_client.get_all_tickers(["BTC/USD"])
    assert r_out["BTC/USD"]["high"] == 59901.0
    assert r_out["BTC/USD"]["low"] == 59899.0

    # Composite falls back when primary fails
    class BrokenClient:
        def get_all_tickers(self, symbols=None):
            raise RuntimeError("boom")
    comp = CompositeMarketDataClient(BotConfig(), binance_client=BrokenClient(), coingecko_client=cg_client, roostoo_client=r_client)
    fb_out = comp.get_all_tickers(["BTC/USD"])
    assert comp.last_provider_used == "coingecko"
    assert fb_out["BTC/USD"]["price"] == 60100.0
    assert len(CRYPTOS) == 8
