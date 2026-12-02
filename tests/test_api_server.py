"""FastAPI endpoint tests for api_server.py."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

from api_server import BotService, create_app
from trading_bot_v2 import TIMEZONE, BotConfig, TradingBotV2


class StubMarketClient:
    def __init__(self):
        self.last_provider_used = "binance"
        self.last_latency_ms = 9.4
        self.last_error = None

    def get_all_tickers(self, symbols=None, provider=None):
        used = provider or "binance"
        self.last_provider_used = used
        now = datetime.now(TIMEZONE).isoformat()
        data = {
            "BTC/USD": {"symbol": "BTC/USD", "name": "Bitcoin", "price": 60000.0, "high": 60500.0, "low": 59500.0, "change_pct": 1.25, "volume": 500000.0, "provider": used, "timestamp": now},
            "ETH/USD": {"symbol": "ETH/USD", "name": "Ethereum", "price": 1700.0, "high": 1720.0, "low": 1680.0, "change_pct": -0.5, "volume": 200000.0, "provider": used, "timestamp": now},
        }
        if symbols is None:
            return data
        return {s: data[s] for s in symbols if s in data}

    def get_klines(self, symbol: str, interval: str = "1m", limit: int = 30):
        base = 60000.0 if symbol == "BTC/USD" else 1700.0
        return [
            {
                "time": 1700000000000 + i * 60000,
                "open": base + i - 0.5,
                "high": base + i + 1.0,
                "low": base + i - 1.0,
                "close": base + i,
                "volume": 50.0 + i,
            }
            for i in range(min(limit, 25))
        ]


def _build_client(tmp_path: Path) -> TestClient:
    cfg = BotConfig(trade_data_file=str(tmp_path / "td.json"), initial_balance=50000.0)
    bot = TradingBotV2(config=cfg, market_client=StubMarketClient(), load_persisted=False)
    app = create_app(BotService(bot=bot))
    return TestClient(app)


def test_health_strategy_and_market_endpoints(tmp_path: Path):
    client = _build_client(tmp_path)

    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["bot_version"] == "2.0"
    assert set(body["key_status"].keys()) == {"binance_api_key", "coingecko_api_key", "roostoo_keys"}

    strat = client.get("/api/strategy")
    assert strat.status_code == 200
    assert strat.json()["short_window"] == 5

    mkt = client.get("/api/market")
    assert mkt.status_code == 200
    assert mkt.json()["provider_used"] == "binance"
    assert len(mkt.json()["pairs"]) == 8


def test_klines_step_portfolio_and_reset(tmp_path: Path):
    client = _build_client(tmp_path)

    kl = client.get("/api/klines/BTC-USD?interval=1m&limit=20")
    assert kl.status_code == 200
    candles = kl.json()["candles"]
    assert len(candles) == 20
    assert candles[-1]["ma5"] is not None
    assert candles[-1]["ma15"] is not None

    bad_kl = client.get("/api/klines/DOGE-USD")
    assert bad_kl.status_code == 404

    step = client.post("/api/bot/step")
    assert step.status_code == 200
    assert step.json()["portfolio_value"] > 0

    port = client.get("/api/portfolio")
    assert port.status_code == 200
    assert len(port.json()["equity_curve"]) >= 1

    reset = client.post("/api/bot/reset")
    assert reset.status_code == 200
    assert reset.json()["total_equity"] == 50000.0
    assert reset.json()["total_trades"] == 0

    switched = client.post("/api/provider", json={"provider": "coingecko"})
    assert switched.status_code == 200
    assert switched.json()["provider"] == "coingecko"

    bad_provider = client.post("/api/provider", json={"provider": "invalid"})
    assert bad_provider.status_code == 422

