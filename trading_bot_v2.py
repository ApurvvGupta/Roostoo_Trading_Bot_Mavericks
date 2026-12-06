"""Updated Algorithmic Trading Bot (v2).

Keeps the original hackathon submission (`Trading_bot.py`) untouched in the
repository while fixing syntax/runtime issues, removing hardcoded secrets,
adding live Binance/CoinGecko market data + OHLCV candle warmup, and exposing
clean single-cycle execution and state snapshots for the FastAPI/React UI.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytz
import requests
from dotenv import load_dotenv

load_dotenv()

TIMEZONE = pytz.timezone("Asia/Kolkata")


class TzFormatter(logging.Formatter):
    """Logging formatter anchored to Asia/Kolkata timezone."""

    def __init__(self, fmt: str | None = None, datefmt: str | None = None, timezone=TIMEZONE):
        super().__init__(fmt, datefmt)
        self.timezone = timezone

    def converter(self, timestamp: float):
        return datetime.fromtimestamp(timestamp, tz=self.timezone)

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        dt = self.converter(record.created)
        return dt.strftime(datefmt) if datefmt else dt.isoformat()


logger = logging.getLogger("trading_bot_v2")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(
        TzFormatter(fmt="%(asctime)s %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


CRYPTOS: list[dict[str, Any]] = [
    {
        "symbol": "ETH/USD",
        "name": "Ethereum",
        "weight": 0.25,
        "binance_symbol": "ETHUSDT",
        "coingecko_id": "ethereum",
        "step_size": 0.01,
    },
    {
        "symbol": "BTC/USD",
        "name": "Bitcoin",
        "weight": 0.30,
        "binance_symbol": "BTCUSDT",
        "coingecko_id": "bitcoin",
        "step_size": 0.001,
    },
    {
        "symbol": "AVAX/USD",
        "name": "Avalanche",
        "weight": 0.02,
        "binance_symbol": "AVAXUSDT",
        "coingecko_id": "avalanche-2",
        "step_size": 0.1,
    },
    {
        "symbol": "LINK/USD",
        "name": "Chainlink",
        "weight": 0.10,
        "binance_symbol": "LINKUSDT",
        "coingecko_id": "chainlink",
        "step_size": 0.1,
    },
    {
        "symbol": "GALA/USD",
        "name": "GALA",
        "weight": 0.02,
        "binance_symbol": "GALAUSDT",
        "coingecko_id": "gala",
        "step_size": 1.0,
    },
    {
        "symbol": "USTC/USD",
        "name": "TerraClassicUSD",
        "weight": 0.20,
        "binance_symbol": "USTCUSDT",
        "coingecko_id": "terrausd",
        "step_size": 1.0,
    },
    {
        "symbol": "SOL/USD",
        "name": "Solana",
        "weight": 0.02,
        "binance_symbol": "SOLUSDT",
        "coingecko_id": "solana",
        "step_size": 0.01,
    },
    {
        "symbol": "EPIC/USD",
        "name": "Epic Chain",
        "weight": 0.05,
        "binance_symbol": "EPICUSDT",
        "coingecko_id": "epic-chain",
        "step_size": 1.0,
    },
]

CRYPTO_BY_SYMBOL: dict[str, dict[str, Any]] = {c["symbol"]: c for c in CRYPTOS}
STEP_SIZES: dict[str, float] = {c["symbol"]: c["step_size"] for c in CRYPTOS}

COMMISSION_RATE = 0.001
PROFIT_THRESHOLD = 0.012 + 2 * COMMISSION_RATE
STOP_LOSS_THRESHOLD = -0.006 + 2 * COMMISSION_RATE
TRAILING_STOP_ACTIVATION = 0.008
TRAILING_STOP_PERCENTAGE = 0.005
MAX_HOLDING_PERIOD = 3600 * 12
RISK_FREE_RATE = 0.02 / 365


@dataclass
class BotConfig:
    """Runtime configuration loaded from environment variables."""

    market_data_provider: str = "binance"
    binance_base_url: str = "https://data-api.binance.vision/api/v3"
    binance_api_key: str = ""
    coingecko_base_url: str = "https://api.coingecko.com/api/v3"
    coingecko_api_key: str = ""
    coingecko_pro: bool = False
    execution_mode: str = "paper"
    roostoo_base_url: str = "https://mock-api.roostoo.com/v3"
    roostoo_api_key: str = ""
    roostoo_secret_key: str = ""
    initial_balance: float = 50000.0
    trading_interval: int = 15
    run_duration: int = 3600
    trade_data_file: str = "trade_data.json"
    warmup_interval: str = "1m"
    warmup_limit: int = 30
    request_timeout: int = 10
    require_fresh_buy: bool = False

    @classmethod
    def from_env(cls) -> BotConfig:
        load_dotenv(override=False)
        return cls(
            market_data_provider=os.getenv("MARKET_DATA_PROVIDER", "binance").strip().lower(),
            binance_base_url=os.getenv("BINANCE_BASE_URL", "https://data-api.binance.vision/api/v3").rstrip("/"),
            binance_api_key=os.getenv("BINANCE_API_KEY", "").strip(),
            coingecko_base_url=os.getenv("COINGECKO_BASE_URL", "https://api.coingecko.com/api/v3").rstrip("/"),
            coingecko_api_key=os.getenv("COINGECKO_API_KEY", "").strip(),
            coingecko_pro=os.getenv("COINGECKO_PRO", "false").strip().lower() == "true",
            execution_mode=os.getenv("EXECUTION_MODE", "paper").strip().lower(),
            roostoo_base_url=os.getenv("ROOSTOO_BASE_URL", "https://mock-api.roostoo.com/v3").rstrip("/"),
            roostoo_api_key=os.getenv("ROOSTOO_API_KEY", "").strip(),
            roostoo_secret_key=os.getenv("ROOSTOO_SECRET_KEY", "").strip(),
            initial_balance=float(os.getenv("INITIAL_BALANCE", "50000")),
            trading_interval=int(os.getenv("TRADING_INTERVAL", "15")),
            run_duration=int(os.getenv("RUN_DURATION", "3600")),
            trade_data_file=os.getenv("TRADE_DATA_FILE", "trade_data.json"),
            warmup_interval=os.getenv("WARMUP_INTERVAL", "1m"),
            warmup_limit=int(os.getenv("WARMUP_LIMIT", "30")),
            require_fresh_buy=os.getenv("REQUIRE_FRESH_BUY", "false").strip().lower() == "true",
        )

    def key_status(self) -> dict[str, bool]:
        """Return strictly boolean flags indicating configured credentials."""
        return {
            "binance_api_key": bool(self.binance_api_key),
            "coingecko_api_key": bool(self.coingecko_api_key),
            "roostoo_keys": bool(self.roostoo_api_key and self.roostoo_secret_key),
        }


def calculate_rsi(prices: list[float], period: int = 14) -> float:
    """Compute Relative Strength Index safely for flat or short series."""
    if len(prices) < period + 1:
        return 50.0
    deltas = np.diff(prices[-(period + 1) :])
    gains = float(deltas[deltas > 0].sum()) / period
    losses = float(-deltas[deltas < 0].sum()) / period
    if losses == 0.0 and gains == 0.0:
        return 50.0
    if losses == 0.0:
        return 100.0
    rs = gains / losses
    return float(100.0 - (100.0 / (1.0 + rs)))


def calculate_adx(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    period: int = 14,
) -> float:
    """Compute Average Directional Index safely without division-by-zero or OOB indexing."""
    min_required = period * 2 + 1
    if (
        len(closes) < min_required
        or len(highs) != len(closes)
        or len(lows) != len(closes)
    ):
        return 0.0

    tr_list: list[float] = []
    plus_dm: list[float] = []
    minus_dm: list[float] = []

    for i in range(1, len(closes)):
        high = float(highs[i])
        low = float(lows[i])
        prev_close = float(closes[i - 1])
        prev_high = float(highs[i - 1])
        prev_low = float(lows[i - 1])

        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        tr_list.append(tr)

        up_move = high - prev_high
        down_move = prev_low - low
        plus_dm.append(up_move if up_move > down_move and up_move > 0 else 0.0)
        minus_dm.append(down_move if down_move > up_move and down_move > 0 else 0.0)

    n = len(tr_list)
    tr14 = np.zeros(n, dtype=float)
    plus_dm14 = np.zeros(n, dtype=float)
    minus_dm14 = np.zeros(n, dtype=float)

    tr14[period - 1] = sum(tr_list[:period])
    plus_dm14[period - 1] = sum(plus_dm[:period])
    minus_dm14[period - 1] = sum(minus_dm[:period])

    for i in range(period, n):
        tr14[i] = tr14[i - 1] - (tr14[i - 1] / period) + tr_list[i]
        plus_dm14[i] = plus_dm14[i - 1] - (plus_dm14[i - 1] / period) + plus_dm[i]
        minus_dm14[i] = minus_dm14[i - 1] - (minus_dm14[i - 1] / period) + minus_dm[i]

    plus_di14 = np.divide(100.0 * plus_dm14, tr14, out=np.zeros_like(tr14), where=tr14 != 0)
    minus_di14 = np.divide(100.0 * minus_dm14, tr14, out=np.zeros_like(tr14), where=tr14 != 0)
    di_sum = plus_di14 + minus_di14
    dx = np.divide(
        100.0 * np.abs(plus_di14 - minus_di14),
        di_sum,
        out=np.zeros_like(di_sum),
        where=di_sum != 0,
    )

    adx = np.zeros(n, dtype=float)
    start_idx = period * 2 - 1
    adx[start_idx] = float(np.mean(dx[period - 1 : start_idx + 1]))
    for i in range(start_idx + 1, n):
        adx[i] = ((adx[i - 1] * (period - 1)) + dx[i]) / period
    return float(adx[-1])


class BinanceMarketDataClient:
    """Fetches real-time 24h tickers and OHLCV klines from Binance public/API endpoints."""

    def __init__(
        self,
        base_url: str = "https://data-api.binance.vision/api/v3",
        api_key: str = "",
        timeout: int = 10,
        session: requests.Session | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.session = session or requests.Session()

    def _headers(self) -> dict[str, str]:
        return {"X-MBX-APIKEY": self.api_key} if self.api_key else {}

    def get_all_tickers(self, symbols: list[str] | None = None) -> dict[str, dict[str, Any]]:
        target_symbols = symbols or [c["symbol"] for c in CRYPTOS]
        binance_to_pair = {
            CRYPTO_BY_SYMBOL[s]["binance_symbol"]: s
            for s in target_symbols
            if s in CRYPTO_BY_SYMBOL
        }
        if not binance_to_pair:
            return {}

        encoded_syms = json.dumps(list(binance_to_pair.keys()), separators=(",", ":"))
        resp = self.session.get(
            f"{self.base_url}/ticker/24hr",
            params={"symbols": encoded_syms},
            headers=self._headers(),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        now_iso = datetime.now(TIMEZONE).isoformat()
        results: dict[str, dict[str, Any]] = {}
        for item in payload:
            pair = binance_to_pair.get(item.get("symbol"))
            if not pair:
                continue
            results[pair] = {
                "symbol": pair,
                "name": CRYPTO_BY_SYMBOL[pair]["name"],
                "price": float(item["lastPrice"]),
                "high": float(item["highPrice"]),
                "low": float(item["lowPrice"]),
                "change_pct": float(item["priceChangePercent"]),
                "volume": float(item["quoteVolume"]),
                "provider": "binance",
                "timestamp": now_iso,
            }
        return results

    def get_klines(self, symbol: str, interval: str = "1m", limit: int = 30) -> list[dict[str, Any]]:
        meta = CRYPTO_BY_SYMBOL.get(symbol)
        if not meta:
            raise ValueError(f"Unsupported symbol: {symbol}")
        resp = self.session.get(
            f"{self.base_url}/klines",
            params={"symbol": meta["binance_symbol"], "interval": interval, "limit": limit},
            headers=self._headers(),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        raw = resp.json()
        candles: list[dict[str, Any]] = []
        for row in raw:
            candles.append(
                {
                    "time": int(row[0]),
                    "open": float(row[1]),
                    "high": float(row[2]),
                    "low": float(row[3]),
                    "close": float(row[4]),
                    "volume": float(row[5]),
                }
            )
        return candles


class CoinGeckoMarketDataClient:
    """Fetches real-time spot prices and 24h changes from CoinGecko API."""

    def __init__(
        self,
        base_url: str = "https://api.coingecko.com/api/v3",
        api_key: str = "",
        is_pro: bool = False,
        timeout: int = 10,
        session: requests.Session | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.is_pro = is_pro
        self.timeout = timeout
        self.session = session or requests.Session()

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            return {}
        header_name = "x-cg-pro-api-key" if self.is_pro else "x-cg-demo-api-key"
        return {header_name: self.api_key}

    def get_all_tickers(self, symbols: list[str] | None = None) -> dict[str, dict[str, Any]]:
        target_symbols = symbols or [c["symbol"] for c in CRYPTOS]
        id_to_pair = {
            CRYPTO_BY_SYMBOL[s]["coingecko_id"]: s
            for s in target_symbols
            if s in CRYPTO_BY_SYMBOL
        }
        if not id_to_pair:
            return {}

        resp = self.session.get(
            f"{self.base_url}/simple/price",
            params={
                "ids": ",".join(id_to_pair.keys()),
                "vs_currencies": "usd",
                "include_24hr_change": "true",
                "include_24hr_vol": "true",
            },
            headers=self._headers(),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        now_iso = datetime.now(TIMEZONE).isoformat()
        results: dict[str, dict[str, Any]] = {}
        for cg_id, pair in id_to_pair.items():
            entry = payload.get(cg_id)
            if not entry or "usd" not in entry:
                continue
            price = float(entry["usd"])
            results[pair] = {
                "symbol": pair,
                "name": CRYPTO_BY_SYMBOL[pair]["name"],
                "price": price,
                "high": price,
                "low": price,
                "change_pct": float(entry.get("usd_24h_change") or 0.0),
                "volume": float(entry.get("usd_24h_vol") or 0.0),
                "provider": "coingecko",
                "timestamp": now_iso,
            }
        return results


class RoostooAPIClient:
    """Client for Roostoo exchange API (mock/paper execution and market tickers)."""

    def __init__(
        self,
        api_key: str = "",
        secret_key: str = "",
        base_url: str = "https://mock-api.roostoo.com/v3",
        timeout: int = 10,
        session: requests.Session | None = None,
    ):
        self.api_key = api_key
        self.secret_key = secret_key.encode() if secret_key else b""
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()

    @property
    def auth_configured(self) -> bool:
        return bool(self.api_key and self.secret_key)

    def _get_timestamp(self) -> str:
        return str(int(time.time() * 1000))

    def _sign(self, params: dict[str, Any]) -> tuple[str, str]:
        sorted_items = sorted(params.items())
        query_string = "&".join(f"{k}={v}" for k, v in sorted_items)
        signature = hmac.new(self.secret_key, query_string.encode(), hashlib.sha256).hexdigest()
        return signature, query_string

    def _headers(self, params: dict[str, Any], is_signed: bool = False) -> dict[str, str]:
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        if is_signed:
            if not self.auth_configured:
                raise RuntimeError("Roostoo API keys are not configured in environment.")
            signature, _ = self._sign(params)
            headers["RST-API-KEY"] = self.api_key
            headers["MSG-SIGNATURE"] = signature
        return headers

    def get_exchange_info(self) -> dict[str, Any]:
        resp = self.session.get(f"{self.base_url}/exchangeInfo", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def get_ticker(self, pair: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"timestamp": self._get_timestamp()}
        if pair:
            params["pair"] = pair
        resp = self.session.get(
            f"{self.base_url}/ticker",
            params=params,
            headers=self._headers(params, is_signed=False),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def get_all_tickers(self, symbols: list[str] | None = None) -> dict[str, dict[str, Any]]:
        target_symbols = set(symbols or [c["symbol"] for c in CRYPTOS])
        payload = self.get_ticker(pair=None)
        if not payload or not payload.get("Success"):
            return {}
        data = payload.get("Data", {})
        now_iso = datetime.now(TIMEZONE).isoformat()
        results: dict[str, dict[str, Any]] = {}
        for pair, item in data.items():
            if pair not in target_symbols:
                continue
            last_price = float(item["LastPrice"])
            results[pair] = {
                "symbol": pair,
                "name": CRYPTO_BY_SYMBOL.get(pair, {}).get("name", pair),
                "price": last_price,
                "high": float(item.get("High") or item.get("MinAsk") or last_price),
                "low": float(item.get("Low") or item.get("MaxBid") or last_price),
                "change_pct": float(item.get("Change", 0.0)) * 100.0,
                "volume": float(item.get("UnitTradeValue", 0.0)),
                "provider": "roostoo",
                "timestamp": now_iso,
            }
        return results

    def get_balance(self) -> dict[str, Any]:
        params = {"timestamp": self._get_timestamp()}
        headers = self._headers(params, is_signed=True)
        resp = self.session.get(
            f"{self.base_url}/balance",
            params=params,
            headers=headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def place_order(self, symbol: str, quantity: float, order_type: str) -> dict[str, Any]:
        params = {
            "pair": symbol,
            "quantity": quantity,
            "side": "BUY" if order_type.lower() == "buy" else "SELL",
            "type": "MARKET",
            "timestamp": self._get_timestamp(),
        }
        headers = self._headers(params, is_signed=True)
        resp = self.session.post(
            f"{self.base_url}/place_order",
            data=params,
            headers=headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()


class CompositeMarketDataClient:
    """Routes market data requests to primary provider with deterministic fallbacks."""

    def __init__(
        self,
        config: BotConfig,
        binance_client: BinanceMarketDataClient | None = None,
        coingecko_client: CoinGeckoMarketDataClient | None = None,
        roostoo_client: RoostooAPIClient | None = None,
    ):
        self.config = config
        self.binance = binance_client or BinanceMarketDataClient(
            base_url=config.binance_base_url,
            api_key=config.binance_api_key,
            timeout=config.request_timeout,
        )
        self.coingecko = coingecko_client or CoinGeckoMarketDataClient(
            base_url=config.coingecko_base_url,
            api_key=config.coingecko_api_key,
            is_pro=config.coingecko_pro,
            timeout=config.request_timeout,
        )
        self.roostoo = roostoo_client or RoostooAPIClient(
            api_key=config.roostoo_api_key,
            secret_key=config.roostoo_secret_key,
            base_url=config.roostoo_base_url,
            timeout=config.request_timeout,
        )
        self.last_provider_used: str = config.market_data_provider
        self.last_latency_ms: float = 0.0
        self.last_error: str | None = None

    def _provider_order(self, override: str | None = None) -> list[tuple[str, Any]]:
        preferred = (override or self.config.market_data_provider).lower()
        mapping = {
            "binance": self.binance,
            "coingecko": self.coingecko,
            "roostoo": self.roostoo,
        }
        order = [preferred] + [p for p in ("binance", "coingecko", "roostoo") if p != preferred]
        return [(name, mapping[name]) for name in order if name in mapping]

    def get_all_tickers(
        self, symbols: list[str] | None = None, provider: str | None = None
    ) -> dict[str, dict[str, Any]]:
        start = time.perf_counter()
        errors: list[str] = []
        for name, client in self._provider_order(provider):
            try:
                quotes = client.get_all_tickers(symbols=symbols)
                if quotes:
                    self.last_provider_used = name
                    self.last_latency_ms = round((time.perf_counter() - start) * 1000, 2)
                    self.last_error = None
                    return quotes
                errors.append(f"{name}: empty response")
            except (requests.RequestException, KeyError, ValueError, TypeError, RuntimeError) as exc:
                errors.append(f"{name}: {exc}")
                logger.warning("Provider %s failed: %s", name, exc)

        self.last_latency_ms = round((time.perf_counter() - start) * 1000, 2)
        self.last_error = "; ".join(errors)
        return {}

    def get_klines(self, symbol: str, interval: str = "1m", limit: int = 30) -> list[dict[str, Any]]:
        return self.binance.get_klines(symbol=symbol, interval=interval, limit=limit)


class MovingAverageCrossoverStrategy:
    """MA(5/15) + RSI(14) + ADX(7) signal engine."""

    def __init__(
        self,
        short_window: int = 5,
        long_window: int = 15,
        rsi_period: int = 14,
        adx_period: int = 7,
        rsi_buy: float = 47.0,
        rsi_sell: float = 53.0,
        adx_threshold: float = 15.0,
    ):
        self.short_window = short_window
        self.long_window = long_window
        self.rsi_period = rsi_period
        self.adx_period = adx_period
        self.rsi_buy = rsi_buy
        self.rsi_sell = rsi_sell
        self.adx_threshold = adx_threshold
        self.max_len = max(self.long_window, self.rsi_period + 1, self.adx_period * 2 + 1, 30)
        self.prices: list[float] = []
        self.highs: list[float] = []
        self.lows: list[float] = []

    def warmup(self, candles: list[dict[str, Any]]) -> None:
        self.prices.clear()
        self.highs.clear()
        self.lows.clear()
        for c in candles[-self.max_len :]:
            self.update_price(float(c["close"]), float(c["high"]), float(c["low"]))

    def update_price(self, price: float, high: float | None = None, low: float | None = None) -> None:
        self.prices.append(float(price))
        self.highs.append(float(high if high is not None else price))
        self.lows.append(float(low if low is not None else price))

        if len(self.prices) > self.max_len:
            self.prices.pop(0)
        if len(self.highs) > self.max_len:
            self.highs.pop(0)
        if len(self.lows) > self.max_len:
            self.lows.pop(0)

    def evaluate(self) -> dict[str, Any]:
        min_samples = max(self.long_window, self.rsi_period + 1, self.adx_period * 2 + 1)
        if len(self.prices) < min_samples:
            return {
                "signal": "HOLD",
                "short_ma": float(np.mean(self.prices[-self.short_window :])) if self.prices else None,
                "long_ma": float(np.mean(self.prices[-self.long_window :])) if self.prices else None,
                "rsi": calculate_rsi(self.prices, self.rsi_period) if len(self.prices) >= self.rsi_period + 1 else None,
                "adx": None,
                "samples": len(self.prices),
                "required_samples": min_samples,
                "ready": False,
            }

        short_ma = float(np.mean(self.prices[-self.short_window :]))
        long_ma = float(np.mean(self.prices[-self.long_window :]))
        rsi = calculate_rsi(self.prices, self.rsi_period)
        adx = calculate_adx(self.highs, self.lows, self.prices, self.adx_period)

        if short_ma > long_ma and rsi > self.rsi_buy and adx > self.adx_threshold:
            signal = "BUY"
        elif short_ma < long_ma and rsi < self.rsi_sell and adx > self.adx_threshold:
            signal = "SELL"
        else:
            signal = "HOLD"

        return {
            "signal": signal,
            "short_ma": round(short_ma, 6),
            "long_ma": round(long_ma, 6),
            "rsi": round(rsi, 2),
            "adx": round(adx, 2),
            "samples": len(self.prices),
            "required_samples": min_samples,
            "ready": True,
        }

    def generate_signal(self) -> str:
        return self.evaluate()["signal"]


class RiskManager:
    """Tracks portfolio equity series and computes Sharpe ratio."""

    def __init__(self, risk_free_rate: float = RISK_FREE_RATE):
        self.risk_free_rate = risk_free_rate
        self.portfolio_values: list[float] = []

    def update_portfolio(self, value: float) -> None:
        self.portfolio_values.append(float(value))

    def calculate_sharpe_ratio(self) -> float:
        if len(self.portfolio_values) < 2:
            return 0.0
        arr = np.asarray(self.portfolio_values, dtype=float)
        prev = arr[:-1]
        if np.any(prev <= 0):
            return 0.0
        returns = np.diff(arr) / prev
        excess_returns = returns - self.risk_free_rate
        std_return = float(np.std(excess_returns))
        if std_return == 0.0:
            return 0.0
        return float(np.mean(excess_returns) / std_return)


def update_trailing_stop(
    previous_stop: float | None, entry: float, price: float, activation: float, distance: float
) -> float | None:
    """Arm on a qualifying gain and keep the highest stop until the position closes."""
    if entry <= 0 or price < entry * (1.0 + activation):
        return previous_stop
    candidate = price * (1.0 - distance)
    return candidate if previous_stop is None else max(previous_stop, candidate)


def _quantize_step(amount: float, step_size: float) -> float:
    """Floor an order amount to an exact exchange step size without float drift."""
    if amount <= 0 or step_size <= 0:
        return 0.0
    d_amt = Decimal(str(amount))
    d_step = Decimal(str(step_size))
    return float((d_amt // d_step) * d_step)


def _parse_timestamp(raw_ts: str) -> datetime:
    """Parse ISO or legacy timestamp and always return a TIMEZONE-aware datetime."""
    dt = (
        datetime.fromisoformat(raw_ts)
        if "T" in raw_ts
        else datetime.strptime(raw_ts, "%Y-%m-%d %H:%M:%S")
    )
    if dt.tzinfo is None:
        return TIMEZONE.localize(dt)
    return dt.astimezone(TIMEZONE)


class TradingBotV2:
    """Fixed and enhanced trading bot supporting live market data and paper/Roostoo execution."""

    def __init__(
        self,
        config: BotConfig | None = None,
        market_client: CompositeMarketDataClient | None = None,
        roostoo_client: RoostooAPIClient | None = None,
        load_persisted: bool = True,
    ):
        self.config = config or BotConfig.from_env()
        self.roostoo_client = roostoo_client or RoostooAPIClient(
            api_key=self.config.roostoo_api_key,
            secret_key=self.config.roostoo_secret_key,
            base_url=self.config.roostoo_base_url,
            timeout=self.config.request_timeout,
        )
        self.market_client = market_client or CompositeMarketDataClient(
            config=self.config,
            roostoo_client=self.roostoo_client,
        )

        self.cash: float = float(self.config.initial_balance)
        self.holdings: dict[str, float] = {c["symbol"]: 0.0 for c in CRYPTOS}
        self.trade_log: list[dict[str, Any]] = []
        self.waiting_for_buy_reset: set[str] = set()
        self.strategies: dict[str, MovingAverageCrossoverStrategy] = {
            c["symbol"]: MovingAverageCrossoverStrategy() for c in CRYPTOS
        }
        self.risk_manager = RiskManager()
        self.entry_prices: dict[str, float] = {c["symbol"]: 0.0 for c in CRYPTOS}
        self.historical_prices: dict[str, list[float]] = {c["symbol"]: [] for c in CRYPTOS}
        self.latest_prices: dict[str, float] = {}
        self.latest_quotes: dict[str, dict[str, Any]] = {}
        self.last_signals: dict[str, dict[str, Any]] = {}
        self.equity_curve: list[dict[str, Any]] = []
        self.trailing_stops: dict[str, float | None] = {c["symbol"]: None for c in CRYPTOS}
        self.warmed_up: bool = False
        self.active_symbols: list[str] = [c["symbol"] for c in CRYPTOS]

        if self.config.execution_mode == "roostoo" and self.roostoo_client.auth_configured:
            self._filter_supported_roostoo_pairs()
            self.sync_holdings()

        if load_persisted:
            self.load_trade_data()

    def _filter_supported_roostoo_pairs(self) -> None:
        try:
            info = self.roostoo_client.get_exchange_info()
            pairs = info.get("TradePairs", {})
            supported = [
                c["symbol"]
                for c in CRYPTOS
                if pairs.get(c["symbol"], {}).get("CanTrade") is True
            ]
            if supported:
                self.active_symbols = supported
        except (requests.RequestException, ValueError, KeyError) as exc:
            logger.warning("Could not fetch Roostoo exchangeInfo: %s", exc)

    def sync_holdings(self) -> None:
        if not self.roostoo_client.auth_configured:
            return
        try:
            balance_data = self.roostoo_client.get_balance()
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            logger.error("Failed to fetch Roostoo balance: %s", exc)
            return

        if not balance_data or not balance_data.get("Success"):
            return

        wallet = balance_data.get("SpotWallet", {})
        if "USD" in wallet:
            self.cash = max(0.0, float(wallet["USD"].get("Free", self.cash)))
        for symbol in self.active_symbols:
            coin = symbol.split("/")[0]
            if coin in wallet:
                self.holdings[symbol] = max(0.0, float(wallet[coin].get("Free", 0.0)))

    def load_trade_data(self) -> None:
        path = Path(self.config.trade_data_file)
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Failed to load %s: %s", path, exc)
            return

        self.cash = float(data.get("cash", self.config.initial_balance))
        for sym, val in data.get("holdings", {}).items():
            if sym in self.holdings:
                self.holdings[sym] = float(val)
        self.trade_log = list(data.get("trade_log", []))
        if self.config.require_fresh_buy:
            self.waiting_for_buy_reset = set(data.get("waiting_for_buy_reset", [])) & self.holdings.keys()
        for sym, stop in data.get("trailing_stops", {}).items():
            if self.holdings.get(sym, 0) > 0 and isinstance(stop, (int, float)) and 0 < stop < float("inf"):
                self.trailing_stops[sym] = float(stop)
        for sym, val in data.get("entry_prices", {}).items():
            if sym in self.entry_prices:
                self.entry_prices[sym] = float(val)
        self.latest_prices = {k: float(v) for k, v in data.get("latest_prices", {}).items()}
        for sym, vals in data.get("historical_prices", {}).items():
            if sym in self.historical_prices:
                self.historical_prices[sym] = [float(x) for x in vals]
        self.equity_curve = list(data.get("equity_curve", []))
        for point in self.equity_curve:
            if "equity" in point:
                self.risk_manager.update_portfolio(float(point["equity"]))

    def save_trade_data(self) -> None:
        path = Path(self.config.trade_data_file)
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cash": self.cash,
            "holdings": self.holdings,
            "trade_log": self.trade_log,
            "waiting_for_buy_reset": sorted(self.waiting_for_buy_reset),
            "entry_prices": self.entry_prices,
            "trailing_stops": self.trailing_stops,
            "latest_prices": self.latest_prices,
            "historical_prices": self.historical_prices,
            "equity_curve": self.equity_curve[-500:],
        }
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(path)

    def reset_state(self) -> None:
        self.cash = float(self.config.initial_balance)
        self.holdings = {c["symbol"]: 0.0 for c in CRYPTOS}
        self.trade_log = []
        self.waiting_for_buy_reset.clear()
        self.entry_prices = {c["symbol"]: 0.0 for c in CRYPTOS}
        self.trailing_stops = {c["symbol"]: None for c in CRYPTOS}
        self.equity_curve = []
        self.risk_manager = RiskManager()
        self.save_trade_data()

    def warmup_strategies(
        self,
        interval: str | None = None,
        limit: int | None = None,
    ) -> dict[str, int]:
        iv = interval or self.config.warmup_interval
        lim = limit or self.config.warmup_limit
        counts: dict[str, int] = {}
        for symbol in self.active_symbols:
            try:
                candles = self.market_client.get_klines(symbol, interval=iv, limit=lim)
                if candles:
                    self.strategies[symbol].warmup(candles)
                    self.historical_prices[symbol] = [float(c["close"]) for c in candles][-100:]
                    counts[symbol] = len(candles)
                else:
                    counts[symbol] = 0
            except (requests.RequestException, ValueError, KeyError) as exc:
                logger.warning("Warmup failed for %s: %s", symbol, exc)
                counts[symbol] = 0
        self.warmed_up = True
        return counts

    def update_portfolio_value(self, prices: dict[str, float]) -> float:
        portfolio_value = self.cash
        for crypto in CRYPTOS:
            sym = crypto["symbol"]
            price = prices.get(sym, self.latest_prices.get(sym, 0.0))
            portfolio_value += self.holdings[sym] * price
        self.risk_manager.update_portfolio(portfolio_value)
        return float(portfolio_value)

    def _calculate_adjusted_pl(self, entry_price: float, exit_price: float) -> float:
        if entry_price <= 0:
            return 0.0
        net_exit = exit_price * (1.0 - COMMISSION_RATE)
        net_entry = entry_price * (1.0 + COMMISSION_RATE)
        return (net_exit - net_entry) / net_entry

    def _position_age(self, symbol: str) -> float:
        if self.entry_prices[symbol] <= 0:
            return 0.0
        for trade in reversed(self.trade_log):
            if trade.get("symbol") == symbol and trade.get("action") == "BUY":
                buy_time = _parse_timestamp(trade["timestamp"])
                return (datetime.now(TIMEZONE) - buy_time).total_seconds()
        return 0.0

    def _needs_rebalancing(self, symbol: str, current_price: float) -> bool:
        current_value = self.holdings[symbol] * current_price
        portfolio_value = self.cash + sum(
            self.holdings[c["symbol"]] * self.latest_prices.get(c["symbol"], 0.0)
            for c in CRYPTOS
        )
        if portfolio_value <= 0:
            return False
        target_allocation = CRYPTO_BY_SYMBOL[symbol]["weight"]
        current_allocation = current_value / portfolio_value
        return abs(current_allocation - target_allocation) > 0.05

    def _check_exit_conditions(self, symbol: str, current_price: float, entry_price: float) -> str | None:
        adjusted_pl = self._calculate_adjusted_pl(entry_price, current_price)

        if adjusted_pl <= STOP_LOSS_THRESHOLD:
            return f"Stop loss triggered ({adjusted_pl:.2%} <= {STOP_LOSS_THRESHOLD:.2%})"
        if adjusted_pl >= PROFIT_THRESHOLD:
            return f"Profit target reached ({adjusted_pl:.2%} >= {PROFIT_THRESHOLD:.2%})"

        stop = update_trailing_stop(
            self.trailing_stops[symbol], entry_price, current_price, TRAILING_STOP_ACTIVATION, TRAILING_STOP_PERCENTAGE
        )
        self.trailing_stops[symbol] = stop
        if stop is not None and current_price <= stop:
            return f"Trailing stop triggered at {stop:.4f}"

        if self._position_age(symbol) > MAX_HOLDING_PERIOD:
            return f"Max holding period exceeded ({MAX_HOLDING_PERIOD / 3600:.1f}h)"

        if self._needs_rebalancing(symbol, current_price):
            return "Portfolio rebalancing required"

        return None

    def _place_execution_order(self, symbol: str, quantity: float, side: str) -> bool:
        if self.config.execution_mode == "roostoo":
            order = self.roostoo_client.place_order(symbol, quantity, side)
            return bool(order and order.get("Success"))
        return True

    def _execute_buy(self, symbol: str, price: float, trade_amount: float) -> dict[str, Any] | None:
        total_cost = trade_amount * price * (1.0 + COMMISSION_RATE)
        if self.cash < total_cost or trade_amount <= 0:
            return None

        if not self._place_execution_order(symbol, trade_amount, "buy"):
            return None

        prev_qty = self.holdings[symbol]
        prev_entry = self.entry_prices[symbol]
        new_qty = prev_qty + trade_amount
        if prev_qty > 0 and prev_entry > 0:
            self.entry_prices[symbol] = ((prev_qty * prev_entry) + (trade_amount * price)) / new_qty
        else:
            self.entry_prices[symbol] = price

        self.holdings[symbol] = new_qty
        self.cash -= total_cost
        trade_entry = {
            "timestamp": datetime.now(TIMEZONE).isoformat(),
            "symbol": symbol,
            "action": "BUY",
            "price": price,
            "amount": trade_amount,
            "commission": trade_amount * price * COMMISSION_RATE,
            "remaining_balance": self.cash,
            "reason": "MA/RSI/ADX Entry",
        }
        self.trade_log.append(trade_entry)
        logger.info("Executed BUY %.4f %s at %.4f", trade_amount, symbol, price)
        return trade_entry

    def _execute_smart_exit(self, symbol: str, price: float, reason: str) -> dict[str, Any] | None:
        step_size = STEP_SIZES.get(symbol, 0.01)
        sell_amount = _quantize_step(self.holdings[symbol], step_size)
        if sell_amount <= 0:
            return None
        if not self._place_execution_order(symbol, sell_amount, "sell"):
            return None

        sale_value = sell_amount * price
        commission = sale_value * COMMISSION_RATE
        self.cash += sale_value - commission
        self.holdings[symbol] = max(0.0, round(self.holdings[symbol] - sell_amount, 8))
        if self.holdings[symbol] < step_size:
            self.holdings[symbol] = 0.0
            self.entry_prices[symbol] = 0.0
            self.trailing_stops[symbol] = None

        trade_entry = {
            "timestamp": datetime.now(TIMEZONE).isoformat(),
            "symbol": symbol,
            "action": "SELL",
            "price": price,
            "amount": sell_amount,
            "commission": commission,
            "remaining_balance": self.cash,
            "exit_reason": reason,
        }
        self.trade_log.append(trade_entry)
        logger.info("Executed SELL %.4f %s at %.4f (%s)", sell_amount, symbol, price, reason)
        return trade_entry

    def execute_trade(
        self, symbol: str, signal: str, price: float, *, signal_ready: bool = True
    ) -> dict[str, Any] | None:
        current_holdings = self.holdings[symbol]
        entry_price = self.entry_prices[symbol]
        if signal_ready and signal != "BUY":
            self.waiting_for_buy_reset.discard(symbol)

        if current_holdings > 0:
            exit_reason = self._check_exit_conditions(symbol, price, entry_price)
            if exit_reason:
                trade = self._execute_smart_exit(symbol, price, exit_reason)
                if trade and self.holdings[symbol] == 0 and self.config.require_fresh_buy and signal == "BUY":
                    self.waiting_for_buy_reset.add(symbol)
                return trade
            if signal == "SELL":
                return self._execute_smart_exit(symbol, price, "Strategy SELL crossover signal")

        if symbol in self.waiting_for_buy_reset:
            return None

        weight = CRYPTO_BY_SYMBOL[symbol]["weight"]
        step_size = STEP_SIZES.get(symbol, 0.01)
        raw_amount = (self.cash * weight) / price if price > 0 else 0.0
        trade_amount = max(_quantize_step(raw_amount, step_size), step_size)

        if signal == "BUY" and self.cash >= trade_amount * price * (1.0 + COMMISSION_RATE):
            hist = self.historical_prices[symbol]
            if hist and price >= float(np.mean(hist)):
                return None
            return self._execute_buy(symbol, price, trade_amount)
        return None

    def run_once(self, warmup_if_needed: bool = True, persist: bool = True) -> dict[str, Any]:
        """Execute a single evaluation & trading cycle across active pairs."""
        if warmup_if_needed and not self.warmed_up:
            self.warmup_strategies()

        quotes = self.market_client.get_all_tickers(symbols=self.active_symbols)
        if not quotes:
            raise RuntimeError(
                f"Failed to fetch market data from any provider: {self.market_client.last_error}"
            )

        self.latest_quotes = quotes
        cycle_prices: dict[str, float] = {}
        executed_trades: list[dict[str, Any]] = []

        for symbol in self.active_symbols:
            quote = quotes.get(symbol)
            if not quote:
                continue
            price = float(quote["price"])
            high = float(quote.get("high", price))
            low = float(quote.get("low", price))
            cycle_prices[symbol] = price
            self.latest_prices[symbol] = price

            self.strategies[symbol].update_price(price, high, low)
            eval_info = self.strategies[symbol].evaluate()
            self.last_signals[symbol] = eval_info

            self.historical_prices[symbol].append(price)
            if len(self.historical_prices[symbol]) > 100:
                self.historical_prices[symbol].pop(0)

            trade = self.execute_trade(symbol, eval_info["signal"], price, signal_ready=eval_info["ready"])
            if trade:
                executed_trades.append(trade)

        portfolio_value = self.update_portfolio_value(cycle_prices)
        sharpe_ratio = self.risk_manager.calculate_sharpe_ratio()
        now_iso = datetime.now(TIMEZONE).isoformat()
        self.equity_curve.append({"timestamp": now_iso, "equity": round(portfolio_value, 2)})
        if len(self.equity_curve) > 500:
            self.equity_curve = self.equity_curve[-500:]

        if persist:
            self.save_trade_data()

        return {
            "timestamp": now_iso,
            "provider": self.market_client.last_provider_used,
            "latency_ms": self.market_client.last_latency_ms,
            "portfolio_value": round(portfolio_value, 2),
            "cash": round(self.cash, 2),
            "sharpe_ratio": round(sharpe_ratio, 4),
            "executed_trades": executed_trades,
            "signals": self.last_signals,
        }

    def get_portfolio_snapshot(self) -> dict[str, Any]:
        positions: list[dict[str, Any]] = []
        invested_value = 0.0
        for crypto in CRYPTOS:
            sym = crypto["symbol"]
            qty = self.holdings[sym]
            current_price = self.latest_prices.get(sym, 0.0)
            market_value = qty * current_price
            invested_value += market_value
            entry = self.entry_prices[sym]
            pnl_pct = self._calculate_adjusted_pl(entry, current_price) * 100 if qty > 0 and entry > 0 else 0.0
            positions.append(
                {
                    "symbol": sym,
                    "name": crypto["name"],
                    "weight": crypto["weight"],
                    "quantity": round(qty, 6),
                    "entry_price": round(entry, 6),
                    "current_price": round(current_price, 6),
                    "market_value": round(market_value, 2),
                    "unrealized_pnl_pct": round(pnl_pct, 2),
                    "trailing_stop": self.trailing_stops[sym],
                }
            )

        total_equity = self.cash + invested_value
        initial = float(self.config.initial_balance)
        total_pnl = total_equity - initial
        total_pnl_pct = (total_pnl / initial * 100.0) if initial > 0 else 0.0

        return {
            "execution_mode": self.config.execution_mode,
            "provider": self.market_client.last_provider_used,
            "initial_balance": round(initial, 2),
            "cash": round(self.cash, 2),
            "invested_value": round(invested_value, 2),
            "total_equity": round(total_equity, 2),
            "total_pnl": round(total_pnl, 2),
            "total_pnl_pct": round(total_pnl_pct, 2),
            "sharpe_ratio": round(self.risk_manager.calculate_sharpe_ratio(), 4),
            "total_trades": len(self.trade_log),
            "positions": positions,
            "trade_log": list(reversed(self.trade_log[-100:])),
            "equity_curve": self.equity_curve[-100:],
            "key_status": self.config.key_status(),
        }

    def run(self, duration_sec: int | None = None, max_cycles: int | None = None) -> None:
        logger.info(
            "Starting TradingBotV2 (provider=%s, execution=%s)...",
            self.config.market_data_provider,
            self.config.execution_mode,
        )
        start_time = time.time()
        cycles = 0
        while True:
            if duration_sec and (time.time() - start_time) >= duration_sec:
                break
            if max_cycles and cycles >= max_cycles:
                break
            try:
                summary = self.run_once(warmup_if_needed=True, persist=True)
                logger.info(
                    "Cycle %d | Provider: %s | Equity: $%.2f | Sharpe: %.4f | Trades: %d",
                    cycles + 1,
                    summary["provider"],
                    summary["portfolio_value"],
                    summary["sharpe_ratio"],
                    len(summary["executed_trades"]),
                )
            except (requests.RequestException, RuntimeError, ValueError, KeyError) as exc:
                logger.error("Cycle error: %s", exc)
            cycles += 1
            if max_cycles and cycles >= max_cycles:
                break
            time.sleep(self.config.trading_interval)


def main() -> None:
    parser = argparse.ArgumentParser(description="Roostoo Mavericks Algorithmic Trading Bot v2")
    parser.add_argument("--once", action="store_true", help="Run a single warmup + evaluation cycle")
    parser.add_argument("--duration", type=int, default=None, help="Run duration in seconds")
    parser.add_argument("--max-cycles", type=int, default=None, help="Maximum polling cycles")
    args = parser.parse_args()

    bot = TradingBotV2()
    if args.once:
        summary = bot.run_once(warmup_if_needed=True, persist=True)
        print(json.dumps(summary, indent=2))
    else:
        bot.run(duration_sec=args.duration or bot.config.run_duration, max_cycles=args.max_cycles)


if __name__ == "__main__":
    main()
