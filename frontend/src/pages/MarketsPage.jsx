import React, { useMemo, useState } from "react";
import { ChevronDown, ChevronRight, RefreshCw } from "lucide-react";
import { PriceAnalysisChart } from "../components/Charts";
import { Card, PageHeader, SignalStatus, formatPrice } from "../components/ui";

const INTERVALS = ["1m", "5m", "15m", "1h"];
const SIGNAL_FILTERS = ["ALL", "BUY", "SELL", "HOLD"];

export function MarketsPage({
  market,
  selectedPair,
  onSelectPair,
  interval,
  onIntervalChange,
  klines,
  onRefresh,
  loading,
}) {
  const [search, setSearch] = useState("");
  const [signalFilter, setSignalFilter] = useState("ALL");
  const [sortBy, setSortBy] = useState({ key: "symbol", dir: "asc" });
  const [showRawCandles, setShowRawCandles] = useState(false);

  const pairs = market?.pairs || [];

  const filteredPairs = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = pairs.filter((row) => {
      const sig = (row.signal?.signal || "HOLD").toUpperCase();
      if (signalFilter !== "ALL" && sig !== signalFilter) return false;
      if (q && !row.symbol.toLowerCase().includes(q) && !row.name.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });

    const sorted = [...list].sort((a, b) => {
      const mul = sortBy.dir === "asc" ? 1 : -1;
      if (sortBy.key === "symbol") return a.symbol.localeCompare(b.symbol) * mul;
      if (sortBy.key === "price") return ((a.price || 0) - (b.price || 0)) * mul;
      if (sortBy.key === "change") return ((a.change_pct || 0) - (b.change_pct || 0)) * mul;
      if (sortBy.key === "rsi") return ((a.signal?.rsi || 0) - (b.signal?.rsi || 0)) * mul;
      return 0;
    });
    return sorted;
  }, [pairs, search, signalFilter, sortBy]);

  const toggleSort = (key) => {
    setSortBy((prev) =>
      prev.key === key
        ? { key, dir: prev.dir === "asc" ? "desc" : "asc" }
        : { key, dir: "desc" }
    );
  };

  return (
    <>
      <PageHeader
        title="Markets & Charts"
        description="Real-time market pricing, technical indicators, and historical candlestick inspection."
        actions={
          <button type="button" className="btn btn-secondary" onClick={onRefresh}>
            <RefreshCw size={13} />
            Refresh Quotes
          </button>
        }
      />

      <Card
        title={`${selectedPair} Price & Moving Average Analysis`}
        subtitle="OHLCV candlesticks with 5-period and 15-period moving average overlays"
        action={
          <div className="filter-tabs" role="group" aria-label="Chart timeframe">
            {INTERVALS.map((tf) => (
              <button
                key={tf}
                type="button"
                className={`filter-tab ${interval === tf ? "active" : ""}`}
                onClick={() => onIntervalChange(tf)}
              >
                {tf}
              </button>
            ))}
          </div>
        }
      >
        <PriceAnalysisChart candles={klines} symbol={selectedPair} />

        {klines.length > 0 && (
          <div style={{ marginTop: "14px", paddingTop: "12px", borderTop: "1px solid var(--border-default)" }}>
            <button
              type="button"
              className="disclosure-btn"
              onClick={() => setShowRawCandles((v) => !v)}
              aria-expanded={showRawCandles}
            >
              {showRawCandles ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
              {showRawCandles ? "Hide recent candle table" : `Inspect recent ${Math.min(10, klines.length)} candles`}
            </button>

            {showRawCandles && (
              <div className="table-wrap" style={{ marginTop: "10px" }}>
                <table className="enterprise-table">
                  <thead>
                    <tr>
                      <th>Time</th>
                      <th className="align-right">Open</th>
                      <th className="align-right">High</th>
                      <th className="align-right">Low</th>
                      <th className="align-right">Close</th>
                      <th className="align-right">MA(5)</th>
                      <th className="align-right">MA(15)</th>
                      <th className="align-right">RSI(14)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[...klines].reverse().slice(0, 10).map((c) => (
                      <tr key={c.time}>
                        <td className="mono-num cell-secondary">
                          {new Date(c.time).toLocaleTimeString([], {
                            hour: "2-digit",
                            minute: "2-digit",
                          })}
                        </td>
                        <td className="align-right mono-num">{formatPrice(c.open)}</td>
                        <td className="align-right mono-num">{formatPrice(c.high)}</td>
                        <td className="align-right mono-num">{formatPrice(c.low)}</td>
                        <td className="align-right mono-num cell-primary">{formatPrice(c.close)}</td>
                        <td className="align-right mono-num">{c.ma5 ? formatPrice(c.ma5) : "--"}</td>
                        <td className="align-right mono-num">{c.ma15 ? formatPrice(c.ma15) : "--"}</td>
                        <td className="align-right mono-num">{c.rsi14 ?? "--"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </Card>

      <Card
        title="Tracked Pairs Watchlist"
        subtitle={`Feed: ${market?.provider_used || "connecting"} — click any row to load its chart`}
      >
        <div className="table-toolbar">
          <div className="filter-tabs" role="group" aria-label="Filter by signal">
            {SIGNAL_FILTERS.map((f) => (
              <button
                key={f}
                type="button"
                className={`filter-tab ${signalFilter === f ? "active" : ""}`}
                onClick={() => setSignalFilter(f)}
              >
                {f}
              </button>
            ))}
          </div>

          <input
            type="search"
            className="input-control"
            placeholder="Filter pair or asset..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            aria-label="Filter pairs"
          />
        </div>

        {loading && !pairs.length ? (
          <div className="empty-state">Loading watchlist...</div>
        ) : filteredPairs.length === 0 ? (
          <div className="empty-state">No pairs match the current filter.</div>
        ) : (
          <div className="table-wrap">
            <table className="enterprise-table">
              <thead>
                <tr>
                  <th className="sortable" onClick={() => toggleSort("symbol")}>
                    Pair {sortBy.key === "symbol" ? (sortBy.dir === "asc" ? "↑" : "↓") : ""}
                  </th>
                  <th className="align-right sortable" onClick={() => toggleSort("price")}>
                    Price {sortBy.key === "price" ? (sortBy.dir === "asc" ? "↑" : "↓") : ""}
                  </th>
                  <th className="align-right sortable" onClick={() => toggleSort("change")}>
                    24h Change {sortBy.key === "change" ? (sortBy.dir === "asc" ? "↑" : "↓") : ""}
                  </th>
                  <th className="align-right">MA(5)</th>
                  <th className="align-right">MA(15)</th>
                  <th className="align-right sortable" onClick={() => toggleSort("rsi")}>
                    RSI(14) {sortBy.key === "rsi" ? (sortBy.dir === "asc" ? "↑" : "↓") : ""}
                  </th>
                  <th className="align-right">ADX(7)</th>
                  <th>Signal</th>
                </tr>
              </thead>
              <tbody>
                {filteredPairs.map((row) => {
                  const sig = row.signal || {};
                  const chg = Number(row.change_pct ?? 0);
                  const isSelected = row.symbol === selectedPair;
                  return (
                    <tr
                      key={row.symbol}
                      className={`clickable ${isSelected ? "selected-row" : ""}`}
                      onClick={() => onSelectPair(row.symbol)}
                    >
                      <td>
                        <div className="cell-primary">{row.symbol}</div>
                        <div className="cell-secondary">{row.name}</div>
                      </td>
                      <td className="align-right mono-num cell-primary">{formatPrice(row.price)}</td>
                      <td
                        className={`align-right mono-num ${
                          chg > 0 ? "txt-positive" : chg < 0 ? "txt-negative" : "txt-muted"
                        }`}
                      >
                        {chg >= 0 ? "+" : ""}
                        {chg.toFixed(2)}%
                      </td>
                      <td className="align-right mono-num">{sig.short_ma ? formatPrice(sig.short_ma) : "--"}</td>
                      <td className="align-right mono-num">{sig.long_ma ? formatPrice(sig.long_ma) : "--"}</td>
                      <td className="align-right mono-num">{sig.rsi ?? "--"}</td>
                      <td className="align-right mono-num">{sig.adx ?? "--"}</td>
                      <td>
                        <SignalStatus signal={sig.signal} />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}
