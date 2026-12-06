"""FastAPI backend serving live market data, bot controls, and React dashboard assets."""

from __future__ import annotations

import copy
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backtest import BacktestConfig, run_backtest
from strategies import STRATEGY_REGISTRY, create_strategy, list_strategies
from trading_bot_v2 import (
    CRYPTO_BY_SYMBOL,
    CRYPTOS,
    MAX_HOLDING_PERIOD,
    PROFIT_THRESHOLD,
    STOP_LOSS_THRESHOLD,
    TRAILING_STOP_ACTIVATION,
    TRAILING_STOP_PERCENTAGE,
    BotConfig,
    TradingBotV2,
    calculate_rsi,
)

logger = logging.getLogger("api_server")


class AutoRunRequest(BaseModel):
    interval_sec: int = Field(default=15, ge=3, le=300)


class ProviderSwitchRequest(BaseModel):
    provider: str = Field(pattern="^(binance|coingecko|roostoo)$")


class StrategySelectRequest(BaseModel):
    strategy_id: str
    params: dict[str, Any] = Field(default_factory=dict)


class BacktestRunRequest(BaseModel):
    symbol: str = "BTC/USD"
    strategy_id: str = "ma_rsi_adx"
    interval: str = Field(default="5m", pattern="^(1m|5m|15m|1h|4h)$")
    limit: int = Field(default=300, ge=40, le=1000)
    initial_balance: float = Field(default=100_000.0, gt=0)
    commission_rate: float = Field(default=0.001, ge=0, le=0.05)
    slippage_bps: float = Field(default=5.0, ge=0, le=200)
    train_ratio: float = Field(default=0.7, ge=0.5, le=0.85)
    optimize: bool = False
    use_pullback_filter: bool = True
    require_fresh_buy: bool | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class BotService:
    """Thread-safe lifecycle and state manager around TradingBotV2."""

    def __init__(self, bot: TradingBotV2 | None = None):
        self.bot = bot or TradingBotV2()
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.auto_running = False
        self.auto_interval_sec = self.bot.config.trading_interval
        self.last_cycle_error: str | None = None
        self.last_cycle_at: str | None = None
        self.active_strategy_id: str = "ma_rsi_adx"
        self.active_strategy_params: dict[str, Any] = dict(
            STRATEGY_REGISTRY["ma_rsi_adx"]["default_params"]
        )

    def get_health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "bot_version": "2.0",
                "provider": self.bot.config.market_data_provider,
                "last_provider_used": self.bot.market_client.last_provider_used,
                "execution_mode": self.bot.config.execution_mode,
                "warmed_up": self.bot.warmed_up,
                "auto_running": self.auto_running,
                "auto_interval_sec": self.auto_interval_sec,
                "last_cycle_at": self.last_cycle_at,
                "last_cycle_error": self.last_cycle_error,
                "active_strategy_id": self.active_strategy_id,
                "key_status": self.bot.config.key_status(),
            }

    def get_strategy_config(self) -> dict[str, Any]:
        return {
            "active_strategy_id": self.active_strategy_id,
            "active_strategy_params": self.active_strategy_params,
            "require_fresh_buy": self.bot.config.require_fresh_buy,
            "short_window": 5,
            "long_window": 15,
            "rsi_period": 14,
            "rsi_buy_threshold": 47,
            "rsi_sell_threshold": 53,
            "adx_period": 7,
            "adx_threshold": 15,
            "profit_target_pct": round(PROFIT_THRESHOLD * 100, 2),
            "stop_loss_pct": round(STOP_LOSS_THRESHOLD * 100, 2),
            "trailing_stop_activation_pct": round(TRAILING_STOP_ACTIVATION * 100, 2),
            "trailing_stop_pct": round(TRAILING_STOP_PERCENTAGE * 100, 2),
            "max_holding_hours": round(MAX_HOLDING_PERIOD / 3600, 1),
            "tracked_pairs": [c["symbol"] for c in CRYPTOS],
        }

    def list_available_strategies(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_strategy_id": self.active_strategy_id,
                "active_strategy_params": self.active_strategy_params,
                "strategies": list_strategies(),
            }

    def select_strategy(self, strategy_id: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if strategy_id not in STRATEGY_REGISTRY:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy_id}")
        with self._lock:
            merged_params = {**STRATEGY_REGISTRY[strategy_id]["default_params"], **(params or {})}
            for crypto in CRYPTOS:
                sym = crypto["symbol"]
                old = self.bot.strategies[sym]
                new_strat = create_strategy(strategy_id, merged_params)
                new_strat.prices = list(old.prices[-new_strat.max_len :])
                new_strat.highs = list(old.highs[-new_strat.max_len :])
                new_strat.lows = list(old.lows[-new_strat.max_len :])
                self.bot.strategies[sym] = new_strat
                self.bot.last_signals[sym] = new_strat.evaluate()
            self.active_strategy_id = strategy_id
            self.active_strategy_params = merged_params
            return self.list_available_strategies()

    def run_historical_backtest(self, req: BacktestRunRequest) -> dict[str, Any]:
        if req.symbol not in CRYPTO_BY_SYMBOL:
            raise HTTPException(status_code=404, detail=f"Unknown trading pair: {req.symbol}")
        if req.strategy_id not in STRATEGY_REGISTRY:
            raise HTTPException(status_code=404, detail=f"Unknown strategy: {req.strategy_id}")
        try:
            candles = self.bot.market_client.get_klines(
                req.symbol, interval=req.interval, limit=req.limit
            )
        except (requests.RequestException, ValueError, KeyError) as exc:
            raise HTTPException(status_code=502, detail=f"Failed to fetch historical candles: {exc}") from exc

        cfg = BacktestConfig(
            symbol=req.symbol,
            strategy_id=req.strategy_id,
            interval=req.interval,
            limit=req.limit,
            initial_balance=req.initial_balance,
            commission_rate=req.commission_rate,
            slippage_bps=req.slippage_bps,
            train_ratio=req.train_ratio,
            optimize=req.optimize,
            use_pullback_filter=req.use_pullback_filter,
            require_fresh_buy=self.bot.config.require_fresh_buy if req.require_fresh_buy is None else req.require_fresh_buy,
            params=req.params,
        )
        try:
            return run_backtest(candles, cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def get_market_snapshot(self, provider: str | None = None) -> dict[str, Any]:
        with self._lock:
            if not self.bot.warmed_up:
                self.bot.warmup_strategies()

            quotes = self.bot.market_client.get_all_tickers(
                symbols=[c["symbol"] for c in CRYPTOS],
                provider=provider,
            )
            if not quotes:
                raise HTTPException(
                    status_code=502,
                    detail=f"Unable to fetch market quotes: {self.bot.market_client.last_error}",
                )

            rows: list[dict[str, Any]] = []
            for crypto in CRYPTOS:
                sym = crypto["symbol"]
                q = quotes.get(sym)
                if q:
                    self.bot.latest_prices[sym] = float(q["price"])
                    self.bot.latest_quotes[sym] = q
                sig = self.bot.last_signals.get(sym)
                if sig is None and q:
                    strat = copy.deepcopy(self.bot.strategies[sym])
                    strat.update_price(float(q["price"]), float(q.get("high", q["price"])), float(q.get("low", q["price"])))
                    sig = strat.evaluate()
                rows.append(
                    {
                        "symbol": sym,
                        "name": crypto["name"],
                        "weight": crypto["weight"],
                        "price": q["price"] if q else self.bot.latest_prices.get(sym),
                        "high": q["high"] if q else None,
                        "low": q["low"] if q else None,
                        "change_pct": q["change_pct"] if q else None,
                        "volume": q["volume"] if q else None,
                        "provider": q["provider"] if q else "unavailable",
                        "timestamp": q["timestamp"] if q else None,
                        "signal": sig or {"signal": "HOLD", "ready": False},
                    }
                )

            return {
                "provider_used": self.bot.market_client.last_provider_used,
                "latency_ms": self.bot.market_client.last_latency_ms,
                "pairs": rows,
            }

    def get_klines_with_indicators(
        self, symbol: str, interval: str = "1m", limit: int = 40
    ) -> dict[str, Any]:
        if symbol not in CRYPTO_BY_SYMBOL:
            raise HTTPException(status_code=404, detail=f"Unknown trading pair: {symbol}")
        try:
            candles = self.bot.market_client.get_klines(symbol, interval=interval, limit=limit)
        except (requests.RequestException, ValueError, KeyError) as exc:
            raise HTTPException(status_code=502, detail=f"Failed to load klines: {exc}") from exc

        closes: list[float] = []
        enriched: list[dict[str, Any]] = []
        for c in candles:
            closes.append(float(c["close"]))
            ma5 = round(float(np.mean(closes[-5:])), 6) if len(closes) >= 5 else None
            ma15 = round(float(np.mean(closes[-15:])), 6) if len(closes) >= 15 else None
            rsi14 = round(calculate_rsi(closes, 14), 2) if len(closes) >= 15 else None
            enriched.append({**c, "ma5": ma5, "ma15": ma15, "rsi14": rsi14})

        return {
            "symbol": symbol,
            "interval": interval,
            "candles": enriched,
        }

    def step_once(self) -> dict[str, Any]:
        with self._lock:
            try:
                result = self.bot.run_once(warmup_if_needed=True, persist=True)
                self.last_cycle_at = result["timestamp"]
                self.last_cycle_error = None
                return result
            except (requests.RequestException, RuntimeError, ValueError, KeyError) as exc:
                self.last_cycle_error = str(exc)
                raise HTTPException(status_code=502, detail=str(exc)) from exc

    def get_portfolio(self) -> dict[str, Any]:
        with self._lock:
            return self.bot.get_portfolio_snapshot()

    def reset_portfolio(self) -> dict[str, Any]:
        with self._lock:
            self.bot.reset_state()
            return self.bot.get_portfolio_snapshot()

    def set_provider(self, provider: str) -> dict[str, Any]:
        with self._lock:
            self.bot.config.market_data_provider = provider
            return self.get_health()

    def get_roostoo_status(self) -> dict[str, Any]:
        client = self.bot.roostoo_client
        result: dict[str, Any] = {
            "base_url": client.base_url,
            "auth_configured": client.auth_configured,
            "exchange_running": None,
            "total_pairs": 0,
            "supported_bot_pairs": [],
            "unsupported_bot_pairs": [],
            "wallet_summary": None,
        }
        try:
            info = client.get_exchange_info()
            pairs = info.get("TradePairs", {})
            result["exchange_running"] = bool(info.get("IsRunning"))
            result["total_pairs"] = len(pairs)
            for c in CRYPTOS:
                sym = c["symbol"]
                if pairs.get(sym, {}).get("CanTrade"):
                    result["supported_bot_pairs"].append(sym)
                else:
                    result["unsupported_bot_pairs"].append(sym)
        except (requests.RequestException, ValueError) as exc:
            result["exchange_error"] = str(exc)

        if client.auth_configured:
            try:
                bal = client.get_balance()
                spot = bal.get("SpotWallet", {})
                result["wallet_summary"] = {
                    "success": bool(bal.get("Success")),
                    "usd_free": float(spot.get("USD", {}).get("Free", 0.0)),
                }
            except (requests.RequestException, ValueError, KeyError) as exc:
                result["balance_error"] = str(exc)
        return result

    def _auto_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.step_once()
            except HTTPException as exc:
                logger.warning("Auto cycle HTTP error: %s", exc.detail)
            except RuntimeError as exc:
                logger.warning("Auto cycle runtime error: %s", exc)
            if self._stop_event.wait(self.auto_interval_sec):
                break

    def start_auto(self, interval_sec: int = 15) -> dict[str, Any]:
        with self._lock:
            self.auto_interval_sec = interval_sec
            if self.auto_running and self._thread and self._thread.is_alive():
                return self.get_health()
            self._stop_event.clear()
            self.auto_running = True
            self._thread = threading.Thread(target=self._auto_loop, daemon=True, name="bot-runner")
            self._thread.start()
            return self.get_health()

    def stop_auto(self) -> dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            self.auto_running = False
            thread = self._thread
            self._thread = None
        if thread and thread.is_alive():
            thread.join(timeout=2.0)
        return self.get_health()


def create_app(service: BotService | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    bot_service = service or BotService(TradingBotV2(BotConfig.from_env()))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        bot_service.stop_auto()

    app = FastAPI(
        title="Roostoo Mavericks Algorithmic Trading API",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.service = bot_service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return bot_service.get_health()

    @app.get("/api/strategy")
    def strategy_config() -> dict[str, Any]:
        return bot_service.get_strategy_config()

    @app.get("/api/strategies")
    def list_all_strategies() -> dict[str, Any]:
        return bot_service.list_available_strategies()

    @app.post("/api/strategy/select")
    def select_strategy(body: StrategySelectRequest) -> dict[str, Any]:
        return bot_service.select_strategy(body.strategy_id, body.params)

    @app.post("/api/backtest/run")
    def run_backtest_endpoint(body: BacktestRunRequest) -> dict[str, Any]:
        return bot_service.run_historical_backtest(body)

    @app.get("/api/market")
    def market(provider: str | None = Query(default=None, pattern="^(binance|coingecko|roostoo)$")) -> dict[str, Any]:
        return bot_service.get_market_snapshot(provider=provider)

    @app.get("/api/klines/{symbol_slug}")
    def klines(
        symbol_slug: str,
        interval: str = Query(default="1m", pattern="^(1m|5m|15m|1h|4h)$"),
        limit: int = Query(default=40, ge=15, le=200),
    ) -> dict[str, Any]:
        symbol = symbol_slug.replace("-", "/").upper()
        return bot_service.get_klines_with_indicators(symbol=symbol, interval=interval, limit=limit)

    @app.get("/api/portfolio")
    def portfolio() -> dict[str, Any]:
        return bot_service.get_portfolio()

    @app.post("/api/bot/step")
    def bot_step() -> dict[str, Any]:
        return bot_service.step_once()

    @app.post("/api/bot/start")
    def bot_start(body: AutoRunRequest | None = None) -> dict[str, Any]:
        interval = body.interval_sec if body else bot_service.bot.config.trading_interval
        return bot_service.start_auto(interval_sec=interval)

    @app.post("/api/bot/stop")
    def bot_stop() -> dict[str, Any]:
        return bot_service.stop_auto()

    @app.post("/api/bot/reset")
    def bot_reset() -> dict[str, Any]:
        return bot_service.reset_portfolio()

    @app.post("/api/provider")
    def switch_provider(body: ProviderSwitchRequest) -> dict[str, Any]:
        return bot_service.set_provider(body.provider)

    @app.get("/api/roostoo/status")
    def roostoo_status() -> dict[str, Any]:
        return bot_service.get_roostoo_status()

    dist_dir = Path(__file__).parent / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found")
            candidate = dist_dir / full_path
            if full_path and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()
