"""Historical OHLCV backtesting and walk-forward strategy training engine."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from strategies import STRATEGY_REGISTRY, create_strategy
from trading_bot_v2 import (
    COMMISSION_RATE,
    CRYPTO_BY_SYMBOL,
    PROFIT_THRESHOLD,
    STOP_LOSS_THRESHOLD,
    TIMEZONE,
    TRAILING_STOP_ACTIVATION,
    TRAILING_STOP_PERCENTAGE,
    BinanceMarketDataClient,
    BotConfig,
    _quantize_step,
    update_trailing_stop,
)

BARS_PER_YEAR: dict[str, int] = {
    "1m": 525_600,
    "5m": 105_120,
    "15m": 35_040,
    "1h": 8_760,
    "4h": 2_190,
    "1d": 365,
}


@dataclass
class BacktestConfig:
    """Configuration controlling historical replay, costs, and walk-forward training."""

    symbol: str = "BTC/USD"
    strategy_id: str = "ma_rsi_adx"
    interval: str = "5m"
    limit: int = 300
    initial_balance: float = 100_000.0
    commission_rate: float = COMMISSION_RATE
    slippage_bps: float = 5.0
    allocation_weight: float | None = None
    step_size: float | None = None
    profit_threshold: float = PROFIT_THRESHOLD
    stop_loss_threshold: float = STOP_LOSS_THRESHOLD
    trailing_activation: float = TRAILING_STOP_ACTIVATION
    trailing_distance: float = TRAILING_STOP_PERCENTAGE
    max_holding_bars: int = 144
    use_pullback_filter: bool = True
    train_ratio: float = 0.7
    optimize: bool = False
    params: dict[str, Any] = field(default_factory=dict)
    require_fresh_buy: bool = False


def load_candles_from_csv(csv_path: str) -> list[dict[str, Any]]:
    """Load OHLCV candles from a CSV file (compatible with hackathon bitcoin.csv)."""
    candles: list[dict[str, Any]] = []
    with open(csv_path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            norm = {k.strip().lower(): v for k, v in row.items() if k}
            close = float(norm["close"])
            high = float(norm.get("high") or close)
            low = float(norm.get("low") or close)
            open_p = float(norm.get("open") or close)
            volume = float(norm.get("volume") or 0.0)
            ts_raw = norm.get("timestamp") or norm.get("time") or norm.get("date")
            if ts_raw:
                try:
                    ts_ms = int(float(ts_raw))
                    if ts_ms < 10_000_000_000:
                        ts_ms *= 1000
                except ValueError:
                    dt = datetime.fromisoformat(ts_raw)
                    ts_ms = int(dt.timestamp() * 1000)
            else:
                ts_ms = 1_700_000_000_000 + idx * 60_000
            candles.append(
                {
                    "time": ts_ms,
                    "open": open_p,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                }
            )
    return candles


def _format_bar_time(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=TIMEZONE).isoformat()


def compute_backtest_metrics(
    equity_curve: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    initial_balance: float,
    interval: str = "5m",
) -> dict[str, Any]:
    """Compute return, benchmark alpha, annualized Sharpe, drawdown, and trade quality stats."""
    if not equity_curve:
        return {
            "final_equity": round(initial_balance, 2),
            "total_return_pct": 0.0,
            "benchmark_final_equity": round(initial_balance, 2),
            "benchmark_return_pct": 0.0,
            "alpha_pct": 0.0,
            "annualized_sharpe": 0.0,
            "max_drawdown_pct": 0.0,
            "total_trades": 0,
            "closed_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "total_commission": 0.0,
        }

    equities = np.asarray([p["equity"] for p in equity_curve], dtype=float)
    benchmarks = np.asarray([p["benchmark_equity"] for p in equity_curve], dtype=float)

    final_eq = float(equities[-1])
    bench_final = float(benchmarks[-1])
    total_ret = ((final_eq - initial_balance) / initial_balance) * 100.0 if initial_balance > 0 else 0.0
    bench_ret = ((bench_final - initial_balance) / initial_balance) * 100.0 if initial_balance > 0 else 0.0

    # Annualized Sharpe
    sharpe = 0.0
    if len(equities) >= 2:
        prev = equities[:-1]
        valid = prev > 0
        if np.all(valid):
            rets = np.diff(equities) / prev
            rf_per_bar = 0.02 / BARS_PER_YEAR.get(interval, 105_120)
            excess = rets - rf_per_bar
            std = float(np.std(excess))
            if std > 0:
                bars = BARS_PER_YEAR.get(interval, 105_120)
                sharpe = float((np.mean(excess) / std) * np.sqrt(bars))

    # Max Drawdown
    peaks = np.maximum.accumulate(equities)
    drawdowns = np.where(peaks > 0, (peaks - equities) / peaks * 100.0, 0.0)
    max_dd = float(np.max(drawdowns)) if len(drawdowns) else 0.0

    sells = [t for t in trades if t["action"] == "SELL"]
    wins = [t["net_pnl"] for t in sells if t.get("net_pnl", 0.0) > 0]
    losses = [abs(t["net_pnl"]) for t in sells if t.get("net_pnl", 0.0) < 0]
    win_rate = (len(wins) / len(sells) * 100.0) if sells else 0.0
    gross_win = sum(wins)
    gross_loss = sum(losses)
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (round(gross_win, 2) if gross_win > 0 else 0.0)
    total_comm = sum(float(t.get("commission", 0.0)) for t in trades)

    return {
        "final_equity": round(final_eq, 2),
        "total_return_pct": round(total_ret, 2),
        "benchmark_final_equity": round(bench_final, 2),
        "benchmark_return_pct": round(bench_ret, 2),
        "alpha_pct": round(total_ret - bench_ret, 2),
        "annualized_sharpe": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "total_trades": len(trades),
        "closed_trades": len(sells),
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": round(float(profit_factor), 2),
        "total_commission": round(total_comm, 2),
    }


def simulate_strategy(
    candles: list[dict[str, Any]],
    config: BacktestConfig,
    params: dict[str, Any] | None = None,
    eval_start_index: int = 0,
) -> dict[str, Any]:
    """Run deterministic bar-by-bar simulation with zero look-ahead bias."""
    if len(candles) < 20:
        raise ValueError("At least 20 candles are required to run a backtest.")

    meta = CRYPTO_BY_SYMBOL.get(config.symbol, {"weight": 0.5, "step_size": 0.001})
    weight = float(config.allocation_weight if config.allocation_weight is not None else meta["weight"])
    step_size = float(config.step_size if config.step_size is not None else meta["step_size"])
    slippage = config.slippage_bps / 10_000.0
    comm = config.commission_rate

    strategy = create_strategy(config.strategy_id, params or config.params)

    cash = float(config.initial_balance)
    holdings = 0.0
    entry_price = 0.0
    entry_bar = -1
    entry_cost_total = 0.0
    trailing_stop: float | None = None
    waiting_for_buy_reset = False
    recent_closes: list[float] = []

    equity_curve: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    benchmark_entry_price: float | None = None
    peak_equity = float(config.initial_balance)

    for idx, bar in enumerate(candles):
        close = float(bar["close"])
        high = float(bar["high"])
        low = float(bar["low"])

        strategy.update_price(close, high, low)
        recent_closes.append(close)
        if len(recent_closes) > 100:
            recent_closes.pop(0)

        eval_out = strategy.evaluate()
        signal = eval_out["signal"]

        # Warmup-only bars prior to evaluation start index (for OOS test window)
        if idx < eval_start_index:
            continue
        if eval_out.get("ready", True) and signal != "BUY":
            waiting_for_buy_reset = False

        if benchmark_entry_price is None:
            benchmark_entry_price = close

        if holdings > 0:
            trailing_stop = update_trailing_stop(
                trailing_stop, entry_price, close, config.trailing_activation, config.trailing_distance
            )
            net_exit = close * (1.0 - comm)
            net_entry = entry_price * (1.0 + comm)
            adj_pl = (net_exit - net_entry) / net_entry if net_entry > 0 else 0.0

            exit_reason: str | None = None
            if adj_pl <= config.stop_loss_threshold:
                exit_reason = f"Stop loss ({adj_pl * 100:.2f}%)"
            elif adj_pl >= config.profit_threshold:
                exit_reason = f"Profit target ({adj_pl * 100:.2f}%)"
            elif trailing_stop is not None and close <= trailing_stop:
                exit_reason = f"Trailing stop ({trailing_stop:.4f})"
            elif (idx - entry_bar) >= config.max_holding_bars:
                exit_reason = f"Max hold ({config.max_holding_bars} bars)"
            elif signal == "SELL":
                exit_reason = "Strategy SELL signal"

            if exit_reason:
                fill_price = close * (1.0 - slippage)
                sell_qty = _quantize_step(holdings, step_size)
                if sell_qty > 0:
                    gross = sell_qty * fill_price
                    fee = gross * comm
                    proceeds = gross - fee
                    cash += proceeds
                    net_pnl = proceeds - entry_cost_total
                    pnl_pct = (net_pnl / entry_cost_total * 100.0) if entry_cost_total > 0 else 0.0
                    trades.append(
                        {
                            "bar_index": idx,
                            "timestamp": _format_bar_time(int(bar["time"])),
                            "action": "SELL",
                            "symbol": config.symbol,
                            "price": round(fill_price, 6),
                            "amount": sell_qty,
                            "commission": round(fee, 4),
                            "net_pnl": round(net_pnl, 2),
                            "pnl_pct": round(pnl_pct, 2),
                            "cash_after": round(cash, 2),
                            "reason": exit_reason,
                        }
                    )
                    holdings = max(0.0, holdings - sell_qty)
                    if holdings < step_size:
                        holdings = 0.0
                        entry_price = 0.0
                        entry_bar = -1
                        entry_cost_total = 0.0
                        trailing_stop = None
                        waiting_for_buy_reset = config.require_fresh_buy and signal == "BUY"

        if holdings == 0 and signal == "BUY" and not waiting_for_buy_reset:
            pullback_ok = (
                True
                if (not config.use_pullback_filter or config.strategy_id != "ma_rsi_adx" or len(recent_closes) <= 1)
                else close < float(np.mean(recent_closes[:-1]))
            )
            if pullback_ok:
                fill_price = close * (1.0 + slippage)
                raw_amt = (cash * weight) / fill_price if fill_price > 0 else 0.0
                buy_qty = max(_quantize_step(raw_amt, step_size), step_size)
                gross = buy_qty * fill_price
                fee = gross * comm
                total_cost = gross + fee
                if cash >= total_cost and buy_qty > 0:
                    cash -= total_cost
                    holdings = buy_qty
                    entry_price = fill_price
                    entry_bar = idx
                    entry_cost_total = total_cost
                    trailing_stop = None
                    trades.append(
                        {
                            "bar_index": idx,
                            "timestamp": _format_bar_time(int(bar["time"])),
                            "action": "BUY",
                            "symbol": config.symbol,
                            "price": round(fill_price, 6),
                            "amount": buy_qty,
                            "commission": round(fee, 4),
                            "net_pnl": 0.0,
                            "pnl_pct": 0.0,
                            "cash_after": round(cash, 2),
                            "reason": f"{config.strategy_id} BUY signal",
                        }
                    )

        equity = cash + holdings * close
        peak_equity = max(peak_equity, equity)
        dd_pct = ((peak_equity - equity) / peak_equity * 100.0) if peak_equity > 0 else 0.0
        bench_equity = (
            config.initial_balance * (close / benchmark_entry_price)
            if benchmark_entry_price and benchmark_entry_price > 0
            else config.initial_balance
        )
        equity_curve.append(
            {
                "bar_index": idx,
                "timestamp": _format_bar_time(int(bar["time"])),
                "equity": round(equity, 2),
                "benchmark_equity": round(bench_equity, 2),
                "drawdown_pct": round(dd_pct, 2),
                "close": close,
            }
        )

    metrics = compute_backtest_metrics(
        equity_curve=equity_curve,
        trades=trades,
        initial_balance=config.initial_balance,
        interval=config.interval,
    )
    return {
        "metrics": metrics,
        "equity_curve": equity_curve,
        "trades": trades,
        "params": params or dict(STRATEGY_REGISTRY[config.strategy_id]["default_params"]),
    }


def _score_trial(metrics: dict[str, Any]) -> float:
    activity_bonus = 0.0 if metrics["total_trades"] > 0 else -1000.0
    return (
        activity_bonus
        + float(metrics["total_return_pct"])
        - 0.35 * float(metrics["max_drawdown_pct"])
        + 1.5 * float(metrics["annualized_sharpe"])
    )


def run_backtest(candles: list[dict[str, Any]], config: BacktestConfig) -> dict[str, Any]:
    """Run standard backtest or walk-forward train/test optimization on OHLCV candles."""
    if config.strategy_id not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy: {config.strategy_id}")
    if len(candles) < 40:
        raise ValueError("At least 40 historical candles are required.")

    spec = STRATEGY_REGISTRY[config.strategy_id]
    split_idx = max(25, min(len(candles) - 15, round(len(candles) * config.train_ratio)))

    if not config.optimize:
        chosen = {**spec["default_params"], **config.params}
        full_res = simulate_strategy(candles, config, params=chosen, eval_start_index=0)
        return {
            "symbol": config.symbol,
            "strategy_id": config.strategy_id,
            "strategy_name": spec["name"],
            "interval": config.interval,
            "candle_count": len(candles),
            "optimized": False,
            "require_fresh_buy": config.require_fresh_buy,
            "chosen_params": chosen,
            "split_index": None,
            "split_timestamp": None,
            "metrics": full_res["metrics"],
            "train_metrics": None,
            "test_metrics": None,
            "top_trials": [],
            "equity_curve": full_res["equity_curve"],
            "trades": list(reversed(full_res["trades"])),
        }

    # Walk-forward parameter search strictly inside the Train split
    train_candles = candles[:split_idx]
    grid = spec["param_grid"]
    trials: list[dict[str, Any]] = []
    for candidate in grid:
        res = simulate_strategy(train_candles, config, params=candidate, eval_start_index=0)
        m = res["metrics"]
        trials.append(
            {
                "params": candidate,
                "score": round(_score_trial(m), 3),
                "train_return_pct": m["total_return_pct"],
                "train_sharpe": m["annualized_sharpe"],
                "train_max_dd_pct": m["max_drawdown_pct"],
                "train_trades": m["total_trades"],
            }
        )

    trials.sort(key=lambda t: t["score"], reverse=True)
    best_params = dict(trials[0]["params"])

    # Frozen out-of-sample evaluation on unseen Test split (warmed up strictly from prior bars)
    train_eval = simulate_strategy(train_candles, config, params=best_params, eval_start_index=0)
    test_eval = simulate_strategy(candles, config, params=best_params, eval_start_index=split_idx)
    full_eval = simulate_strategy(candles, config, params=best_params, eval_start_index=0)

    return {
        "symbol": config.symbol,
        "strategy_id": config.strategy_id,
        "strategy_name": spec["name"],
        "interval": config.interval,
        "candle_count": len(candles),
        "optimized": True,
        "require_fresh_buy": config.require_fresh_buy,
        "train_ratio": config.train_ratio,
        "chosen_params": best_params,
        "split_index": split_idx,
        "split_timestamp": _format_bar_time(int(candles[split_idx]["time"])),
        "metrics": full_eval["metrics"],
        "train_metrics": train_eval["metrics"],
        "test_metrics": test_eval["metrics"],
        "top_trials": trials[:6],
        "equity_curve": full_eval["equity_curve"],
        "trades": list(reversed(full_eval["trades"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Mavericks Historical Strategy Backtester")
    parser.add_argument("--symbol", default="BTC/USD", help="Pair to backtest (e.g., BTC/USD)")
    parser.add_argument("--strategy", default="ma_rsi_adx", choices=list(STRATEGY_REGISTRY.keys()))
    parser.add_argument("--interval", default="5m", choices=list(BARS_PER_YEAR.keys()))
    parser.add_argument("--limit", type=int, default=300, help="Number of historical Binance candles")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Starting virtual USD capital")
    parser.add_argument("--require-fresh-buy", action="store_true", help="After selling into a BUY signal, wait for it to clear before re-entry")
    parser.add_argument("--max-holding-bars", type=int, default=144, help="Maximum holding time in bars (144 five-minute bars = 12 hours)")
    parser.add_argument("--optimize", action="store_true", help="Enable walk-forward train/test optimization")
    parser.add_argument("--csv", default=None, help="Optional local OHLCV CSV path instead of live Binance klines")
    args = parser.parse_args()
    if args.max_holding_bars < 1:
        parser.error("--max-holding-bars must be positive")

    if args.csv:
        candles = load_candles_from_csv(args.csv)
    else:
        bot_cfg = BotConfig.from_env()
        client = BinanceMarketDataClient(
            base_url=bot_cfg.binance_base_url,
            api_key=bot_cfg.binance_api_key,
            timeout=bot_cfg.request_timeout,
        )
        candles = client.get_klines(args.symbol, interval=args.interval, limit=args.limit)

    cfg = BacktestConfig(
        symbol=args.symbol,
        strategy_id=args.strategy,
        interval=args.interval,
        limit=len(candles),
        initial_balance=args.capital,
        require_fresh_buy=args.require_fresh_buy,
        max_holding_bars=args.max_holding_bars,
        optimize=args.optimize,
    )
    report = run_backtest(candles, cfg)
    compact = {k: v for k, v in report.items() if k not in {"equity_curve", "trades"}}
    compact["recent_trades"] = report["trades"][:5]
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
