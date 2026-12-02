"""Pluggable strategy registry and additional quantitative strategies."""

from __future__ import annotations

from typing import Any

import numpy as np

from trading_bot_v2 import MovingAverageCrossoverStrategy, calculate_adx, calculate_rsi


def calculate_ema(prices: list[float], period: int) -> float:
    """Compute Exponential Moving Average on the trailing window."""
    if not prices:
        return 0.0
    if len(prices) < period:
        return float(np.mean(prices))
    alpha = 2.0 / (period + 1.0)
    ema = float(np.mean(prices[:period]))
    for p in prices[period:]:
        ema = alpha * float(p) + (1.0 - alpha) * ema
    return float(ema)


def calculate_atr(
    highs: list[float], lows: list[float], closes: list[float], period: int = 14
) -> float:
    """Compute Average True Range over the last `period` bars."""
    if len(closes) < 2 or len(highs) != len(closes) or len(lows) != len(closes):
        return 0.0
    trs: list[float] = []
    for i in range(1, len(closes)):
        hi = float(highs[i])
        lo = float(lows[i])
        prev_c = float(closes[i - 1])
        trs.append(max(hi - lo, abs(hi - prev_c), abs(lo - prev_c)))
    window = trs[-period:]
    return float(np.mean(window)) if window else 0.0


class BaseBarStrategy:
    """Shared OHLC buffer management for bar-by-bar strategies."""

    def __init__(self, max_len: int = 60):
        self.max_len = max_len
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
        raise NotImplementedError

    def generate_signal(self) -> str:
        return self.evaluate()["signal"]


class ScalpingRsiMaStrategy(BaseBarStrategy):
    """Port of the hackathon backtest scalper: RSI oversold/overbought gated by MA trend."""

    def __init__(
        self,
        rsi_window: int = 14,
        ma_window: int = 20,
        oversold: float = 35.0,
        overbought: float = 65.0,
    ):
        super().__init__(max_len=max(ma_window, rsi_window + 1, 60))
        self.rsi_window = rsi_window
        self.ma_window = ma_window
        self.oversold = oversold
        self.overbought = overbought

    def evaluate(self) -> dict[str, Any]:
        req = max(self.ma_window, self.rsi_window + 1)
        if len(self.prices) < req:
            return {
                "signal": "HOLD",
                "short_ma": self.prices[-1] if self.prices else None,
                "long_ma": None,
                "rsi": None,
                "adx": None,
                "samples": len(self.prices),
                "required_samples": req,
                "ready": False,
            }

        price = self.prices[-1]
        ma = float(np.mean(self.prices[-self.ma_window :]))
        rsi = calculate_rsi(self.prices, self.rsi_window)

        if rsi < self.oversold and price > ma:
            signal = "BUY"
        elif rsi > self.overbought and price < ma:
            signal = "SELL"
        else:
            signal = "HOLD"

        return {
            "signal": signal,
            "short_ma": round(price, 6),
            "long_ma": round(ma, 6),
            "rsi": round(rsi, 2),
            "adx": None,
            "samples": len(self.prices),
            "required_samples": req,
            "ready": True,
        }


class BollingerMeanReversionStrategy(BaseBarStrategy):
    """Mean reversion using Bollinger Bands (mean ± k*std) and RSI confirmation."""

    def __init__(
        self,
        window: int = 20,
        num_std: float = 2.0,
        rsi_period: int = 14,
        rsi_oversold: float = 40.0,
        rsi_overbought: float = 65.0,
    ):
        super().__init__(max_len=max(window, rsi_period + 1, 60))
        self.window = window
        self.num_std = num_std
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought

    def evaluate(self) -> dict[str, Any]:
        req = max(self.window, self.rsi_period + 1)
        if len(self.prices) < req:
            return {
                "signal": "HOLD",
                "short_ma": None,
                "long_ma": None,
                "rsi": None,
                "adx": None,
                "samples": len(self.prices),
                "required_samples": req,
                "ready": False,
            }

        slice_prices = self.prices[-self.window :]
        mid = float(np.mean(slice_prices))
        std = float(np.std(slice_prices))
        lower = mid - self.num_std * std
        upper = mid + self.num_std * std
        price = self.prices[-1]
        rsi = calculate_rsi(self.prices, self.rsi_period)

        if price <= lower and rsi <= self.rsi_oversold:
            signal = "BUY"
        elif price >= upper or (price >= mid and rsi >= self.rsi_overbought):
            signal = "SELL"
        else:
            signal = "HOLD"

        return {
            "signal": signal,
            "short_ma": round(lower, 6),
            "long_ma": round(mid, 6),
            "rsi": round(rsi, 2),
            "adx": None,
            "samples": len(self.prices),
            "required_samples": req,
            "ready": True,
        }


class EmaAtrBreakoutStrategy(BaseBarStrategy):
    """Trend breakout using EMA crossover filtered by ADX and positive ATR."""

    def __init__(
        self,
        fast_ema: int = 8,
        slow_ema: int = 21,
        adx_period: int = 7,
        adx_threshold: float = 18.0,
        atr_period: int = 14,
    ):
        super().__init__(max_len=max(slow_ema * 2, adx_period * 2 + 1, atr_period + 1, 60))
        self.fast_ema = fast_ema
        self.slow_ema = slow_ema
        self.adx_period = adx_period
        self.adx_threshold = adx_threshold
        self.atr_period = atr_period

    def evaluate(self) -> dict[str, Any]:
        req = max(self.slow_ema, self.adx_period * 2 + 1, self.atr_period + 1)
        if len(self.prices) < req:
            return {
                "signal": "HOLD",
                "short_ma": None,
                "long_ma": None,
                "rsi": None,
                "adx": None,
                "samples": len(self.prices),
                "required_samples": req,
                "ready": False,
            }

        ema_fast = calculate_ema(self.prices, self.fast_ema)
        ema_slow = calculate_ema(self.prices, self.slow_ema)
        adx = calculate_adx(self.highs, self.lows, self.prices, self.adx_period)
        atr = calculate_atr(self.highs, self.lows, self.prices, self.atr_period)

        if ema_fast > ema_slow and adx > self.adx_threshold and atr > 0:
            signal = "BUY"
        elif ema_fast < ema_slow and adx > self.adx_threshold:
            signal = "SELL"
        else:
            signal = "HOLD"

        return {
            "signal": signal,
            "short_ma": round(ema_fast, 6),
            "long_ma": round(ema_slow, 6),
            "rsi": round(calculate_rsi(self.prices, 14), 2),
            "adx": round(adx, 2),
            "samples": len(self.prices),
            "required_samples": req,
            "ready": True,
        }


STRATEGY_REGISTRY: dict[str, dict[str, Any]] = {
    "ma_rsi_adx": {
        "id": "ma_rsi_adx",
        "name": "MA Crossover + RSI + ADX (Hackathon)",
        "category": "Trend Following",
        "description": "Original Mavericks strategy: SMA(5/15) crossover confirmed by RSI(14) and ADX(7) trend filter.",
        "cls": MovingAverageCrossoverStrategy,
        "default_params": {
            "short_window": 5,
            "long_window": 15,
            "rsi_buy": 47,
            "adx_threshold": 15,
        },
        "param_grid": [
            {"short_window": sw, "long_window": lw, "rsi_buy": rb, "adx_threshold": adx}
            for sw in (3, 5, 8)
            for lw in (12, 15, 21)
            for rb in (45, 47, 52)
            for adx in (15, 20)
            if sw < lw
        ][:18],
    },
    "hackathon_scalper": {
        "id": "hackathon_scalper",
        "name": "RSI + MA Scalper (Hackathon Backtest)",
        "category": "Pullback Scalping",
        "description": "Port of hackathon backtest.py: enters when RSI dips below oversold while price remains above MA.",
        "cls": ScalpingRsiMaStrategy,
        "default_params": {
            "rsi_window": 14,
            "ma_window": 20,
            "oversold": 35,
            "overbought": 65,
        },
        "param_grid": [
            {"rsi_window": 14, "ma_window": mw, "oversold": os_v, "overbought": ob_v}
            for mw in (15, 20, 35)
            for os_v in (30, 35, 42)
            for ob_v in (65, 70)
        ][:18],
    },
    "mean_reversion": {
        "id": "mean_reversion",
        "name": "Bollinger Mean Reversion",
        "category": "Mean Reversion",
        "description": "Buys statistical oversold touches at lower Bollinger Band with RSI confirmation; exits at mean/upper band.",
        "cls": BollingerMeanReversionStrategy,
        "default_params": {
            "window": 20,
            "num_std": 2.0,
            "rsi_oversold": 40,
            "rsi_overbought": 65,
        },
        "param_grid": [
            {"window": w, "num_std": sd, "rsi_oversold": ro, "rsi_overbought": 65}
            for w in (15, 20)
            for sd in (1.5, 2.0, 2.5)
            for ro in (35, 40, 45)
        ],
    },
    "ema_atr_breakout": {
        "id": "ema_atr_breakout",
        "name": "EMA + ATR Trend Breakout",
        "category": "Momentum Breakout",
        "description": "Fast/slow EMA crossover gated by ADX trend strength and non-zero ATR volatility.",
        "cls": EmaAtrBreakoutStrategy,
        "default_params": {
            "fast_ema": 8,
            "slow_ema": 21,
            "adx_threshold": 18,
        },
        "param_grid": [
            {"fast_ema": fe, "slow_ema": se, "adx_threshold": adx}
            for fe in (5, 8, 12)
            for se in (18, 21, 30)
            for adx in (15, 20)
            if fe < se
        ],
    },
}


def list_strategies() -> list[dict[str, Any]]:
    """Return serializable metadata for all registered strategies."""
    return [
        {
            "id": item["id"],
            "name": item["name"],
            "category": item["category"],
            "description": item["description"],
            "default_params": dict(item["default_params"]),
        }
        for item in STRATEGY_REGISTRY.values()
    ]


def create_strategy(strategy_id: str, params: dict[str, Any] | None = None) -> Any:
    """Instantiate a registered strategy with optional parameter overrides."""
    spec = STRATEGY_REGISTRY.get(strategy_id)
    if not spec:
        raise ValueError(f"Unknown strategy: {strategy_id}")
    merged = dict(spec["default_params"])
    if params:
        for k, v in params.items():
            if k in merged:
                merged[k] = v
    return spec["cls"](**merged)
