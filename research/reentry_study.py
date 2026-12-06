"""Replay paired default/fresh-BUY strategies on complete Binance five-minute spot archives."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

from backtest import BacktestConfig, run_backtest
from strategies import STRATEGY_REGISTRY


def load_bars(archives, pair):
    bars = []
    for path in sorted(archives):
        if not path.name.startswith(pair.replace("/USD", "USDT") + "-5m-"):
            raise ValueError(f"Expected a five-minute archive for {pair}: {path}")
        with ZipFile(path) as archive, archive.open(path.stem + ".csv") as raw:
            for row in csv.reader(io.TextIOWrapper(raw)):
                ts = int(row[0])
                if ts >= 10**15:
                    ts //= 1000
                if bars and ts != bars[-1]["time"] + 300_000:
                    raise ValueError(f"Missing or duplicated candle at {ts}")
                bars.append(dict(time=ts, open=float(row[1]), high=float(row[2]),
                                 low=float(row[3]), close=float(row[4]), volume=float(row[5])))
    if not bars:
        raise ValueError("No candles found.")
    return bars


def aggregate(bars, minutes):
    count = minutes // 5
    width = minutes * 60_000
    result = []
    for i in range(0, len(bars), count):
        group = bars[i:i + count]
        if group[0]["time"] % width or len(group) != count:
            raise ValueError("Choose whole UTC days to build complete candles.")
        result.append(dict(time=group[0]["time"], open=group[0]["open"], close=group[-1]["close"],
                           high=max(b["high"] for b in group), low=min(b["low"] for b in group),
                           volume=sum(b["volume"] for b in group)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=["BTC/USD", "ETH/USD"], required=True)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    bars = load_bars(args.archives, args.pair)
    rows = []
    for minutes, interval in [(5, "5m"), (15, "15m"), (60, "1h"), (240, "4h")]:
        candles = aggregate(bars, minutes)
        for strategy in STRATEGY_REGISTRY:
            for fresh in (False, True):
                config = BacktestConfig(symbol=args.pair, strategy_id=strategy, interval=interval,
                                        max_holding_bars=720 // minutes, require_fresh_buy=fresh)
                result = run_backtest(candles, config)
                trades = list(reversed(result["trades"]))
                same_bar = sum(a["action"] == "SELL" and b["action"] == "BUY" and
                               a["bar_index"] == b["bar_index"] for a, b in zip(trades, trades[1:]))
                rows.append(dict(strategy=strategy, interval=interval, fresh=fresh,
                                 same_bar_reentries=same_bar, **result["metrics"]))
    eligible = [r for r in rows if r["closed_trades"] >= 10 and r["final_equity"] > 100_000]
    selected = max(eligible, key=lambda r: r["final_equity"], default=None)
    print(json.dumps({"selected": selected or {"strategy": "cash"}, "results": rows}, indent=2))


if __name__ == "__main__":
    main()
