import React from "react";
import { Play, RefreshCw, Square } from "lucide-react";
import { EquityCurveChart } from "../components/Charts";
import { Card, KpiCard, PageHeader, SignalStatus, formatCurrency, formatPrice } from "../components/ui";

export function OverviewPage({
  health,
  market,
  portfolio,
  busyAction,
  loading,
  onRunCycle,
  onToggleAuto,
  onProviderChange,
  onSelectPairAndNavigate,
  onNavigate,
}) {
  const totalEquity = portfolio?.total_equity ?? 50000;
  const cash = portfolio?.cash ?? 50000;
  const invested = portfolio?.invested_value ?? 0;
  const totalPnl = portfolio?.total_pnl ?? 0;
  const totalPnlPct = portfolio?.total_pnl_pct ?? 0;
  const sharpe = portfolio?.sharpe_ratio ?? 0;
  const openCount = (portfolio?.positions || []).filter((p) => p.quantity > 0).length;
  const pairs = market?.pairs || [];
  const pnlTone = totalPnl > 0 ? "positive" : totalPnl < 0 ? "negative" : "neutral";

  return (
    <>
      <PageHeader
        title="Overview"
        description="Portfolio valuation, equity trajectory, and live strategy signals across tracked crypto pairs."
        actions={
          <>
            <div className="select-group">
              <label htmlFor="overview-feed-select" className="select-label">
                Market Feed
              </label>
              <select
                id="overview-feed-select"
                className="select-control"
                value={health?.provider || "binance"}
                onChange={(e) => onProviderChange(e.target.value)}
                disabled={Boolean(busyAction)}
              >
                <option value="binance">Binance Live</option>
                <option value="coingecko">CoinGecko Live</option>
                <option value="roostoo">Roostoo Mock</option>
              </select>
            </div>

            {health?.auto_running ? (
              <button
                type="button"
                className="btn btn-danger-outline"
                onClick={onToggleAuto}
                disabled={Boolean(busyAction)}
              >
                <Square size={13} />
                Stop Scheduler
              </button>
            ) : (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={onToggleAuto}
                disabled={Boolean(busyAction)}
              >
                <Play size={13} />
                Start Scheduler
              </button>
            )}

            <button
              type="button"
              className="btn btn-primary"
              onClick={onRunCycle}
              disabled={Boolean(busyAction)}
            >
              <RefreshCw size={13} className={busyAction === "step" ? "spin" : ""} />
              {busyAction === "step" ? "Running Cycle..." : "Run Cycle"}
            </button>
          </>
        }
      />

      <section className="kpi-grid" aria-label="Portfolio key metrics">
        <KpiCard
          label="Total Equity"
          value={formatCurrency(totalEquity)}
          delta={`Initial capital ${formatCurrency(portfolio?.initial_balance ?? 50000, 0)}`}
        />
        <KpiCard
          label="Available Cash"
          value={formatCurrency(cash)}
          delta={`${openCount} open position${openCount === 1 ? "" : "s"} (${formatCurrency(invested)} invested)`}
        />
        <KpiCard
          label="Net P&L"
          value={`${totalPnl >= 0 ? "+" : ""}${formatCurrency(totalPnl)}`}
          delta={`${totalPnlPct >= 0 ? "+" : ""}${totalPnlPct.toFixed(2)}% since inception`}
          deltaTone={pnlTone}
        />
        <KpiCard
          label="Sharpe Ratio"
          value={sharpe.toFixed(4)}
          delta={`${portfolio?.total_trades ?? 0} total orders executed`}
        />
      </section>

      <div className="grid-2col">
        <Card
          title="Portfolio Equity Curve"
          subtitle={`Recorded snapshots: ${portfolio?.equity_curve?.length || 0} (${(portfolio?.execution_mode || "paper").toUpperCase()} mode)`}
          action={
            <button type="button" className="link-btn" onClick={() => onNavigate("executions")}>
              View Executions &rarr;
            </button>
          }
        >
          <EquityCurveChart
            points={portfolio?.equity_curve || []}
            initialBalance={portfolio?.initial_balance ?? 50000}
          />
        </Card>

        <Card
          title="Market Signal Summary"
          subtitle={
            market
              ? `Source: ${market.provider_used} (${market.latency_ms} ms)`
              : "Connecting to market feed"
          }
          action={
            <button type="button" className="link-btn" onClick={() => onNavigate("markets")}>
              Open Markets &rarr;
            </button>
          }
        >
          {loading && !pairs.length ? (
            <div className="empty-state">Loading live market quotes...</div>
          ) : (
            <div className="table-wrap">
              <table className="enterprise-table">
                <thead>
                  <tr>
                    <th>Pair</th>
                    <th className="align-right">Price</th>
                    <th className="align-right">24h</th>
                    <th>Signal</th>
                  </tr>
                </thead>
                <tbody>
                  {pairs.map((row) => {
                    const chg = Number(row.change_pct ?? 0);
                    return (
                      <tr
                        key={row.symbol}
                        className="clickable"
                        onClick={() => onSelectPairAndNavigate(row.symbol)}
                      >
                        <td>
                          <div className="cell-primary">{row.symbol}</div>
                          <div className="cell-secondary">{row.name}</div>
                        </td>
                        <td className="align-right mono-num">{formatPrice(row.price)}</td>
                        <td
                          className={`align-right mono-num ${
                            chg > 0 ? "txt-positive" : chg < 0 ? "txt-negative" : "txt-muted"
                          }`}
                        >
                          {chg >= 0 ? "+" : ""}
                          {chg.toFixed(2)}%
                        </td>
                        <td>
                          <SignalStatus signal={row.signal?.signal} />
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>
    </>
  );
}
