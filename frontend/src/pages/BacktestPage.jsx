import React, { useEffect, useState } from "react";
import { Check, ChevronDown, ChevronRight, Play } from "lucide-react";
import { api } from "../api";
import { BacktestComparisonChart } from "../components/Charts";
import { Card, KpiCard, PageHeader, SignalStatus, formatCurrency, formatPrice } from "../components/ui";

const PAIRS = [
  "BTC/USD",
  "ETH/USD",
  "SOL/USD",
  "AVAX/USD",
  "LINK/USD",
  "GALA/USD",
  "USTC/USD",
  "EPIC/USD",
];
const INTERVALS = ["1m", "5m", "15m", "1h", "4h"];
const PAGE_SIZE = 10;

export function BacktestPage({ strategiesCatalog, activeStrategyId, onApplyStrategy }) {
  const strategies = strategiesCatalog?.strategies || [];

  const [symbol, setSymbol] = useState("BTC/USD");
  const [strategyId, setStrategyId] = useState(activeStrategyId || "ma_rsi_adx");
  const [interval, setIntervalVal] = useState("5m");
  const [limit, setLimit] = useState(300);
  const [initialBalance, setInitialBalance] = useState(100000);
  const [optimize, setOptimize] = useState(true);
  const [trainRatio, setTrainRatio] = useState(0.7);
  const [running, setRunning] = useState(false);
  const [applied, setApplied] = useState(false);
  const [error, setError] = useState(null);
  const [report, setReport] = useState(null);
  const [showTrials, setShowTrials] = useState(false);
  const [tradePage, setTradePage] = useState(1);

  const runSimulation = async () => {
    setRunning(true);
    setApplied(false);
    setError(null);
    try {
      const res = await api.runBacktest({
        symbol,
        strategy_id: strategyId,
        interval,
        limit: Number(limit),
        initial_balance: Number(initialBalance),
        train_ratio: Number(trainRatio),
        optimize,
      });
      setReport(res);
      setTradePage(1);
    } catch (err) {
      setError(err.message || "Backtest failed");
    } finally {
      setRunning(false);
    }
  };

  useEffect(() => {
    runSimulation();
    // Run initial historical backtest once on mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleApplyToBot = async () => {
    if (!report) return;
    await onApplyStrategy(report.strategy_id, report.chosen_params || {});
    setApplied(true);
  };

  const metrics = report?.metrics;
  const trades = report?.trades || [];
  const totalPages = Math.max(1, Math.ceil(trades.length / PAGE_SIZE));
  const currentPage = Math.min(tradePage, totalPages);
  const visibleTrades = trades.slice((currentPage - 1) * PAGE_SIZE, currentPage * PAGE_SIZE);

  return (
    <>
      <PageHeader
        title="Backtesting Lab"
        description="Train strategy parameters on historical OHLCV data and validate out-of-sample against Buy & Hold."
        actions={
          <>
            {report && (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={handleApplyToBot}
                disabled={running}
              >
                <Check size={13} />
                {applied ? "Applied to Live Bot" : "Apply Params to Live Bot"}
              </button>
            )}
            <button
              type="button"
              className="btn btn-primary"
              onClick={runSimulation}
              disabled={running}
            >
              <Play size={13} />
              {running ? "Running Backtest..." : "Run Backtest"}
            </button>
          </>
        }
      />

      <Card
        title="Simulation & Training Parameters"
        subtitle="Fetches historical Binance OHLCV candles and simulates commissions (0.1%) and slippage (5 bps)"
      >
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))",
            gap: "12px",
            alignItems: "end",
          }}
        >
          <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
            <label htmlFor="bt-pair" className="select-label">Pair</label>
            <select
              id="bt-pair"
              className="select-control"
              value={symbol}
              onChange={(e) => setSymbol(e.target.value)}
            >
              {PAIRS.map((p) => (
                <option key={p} value={p}>{p}</option>
              ))}
            </select>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
            <label htmlFor="bt-strategy" className="select-label">Strategy</label>
            <select
              id="bt-strategy"
              className="select-control"
              value={strategyId}
              onChange={(e) => setStrategyId(e.target.value)}
            >
              {(strategies.length ? strategies : [{ id: "ma_rsi_adx", name: "MA Crossover + RSI + ADX" }]).map((s) => (
                <option key={s.id} value={s.id}>{s.name}</option>
              ))}
            </select>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
            <label htmlFor="bt-interval" className="select-label">Timeframe</label>
            <select
              id="bt-interval"
              className="select-control"
              value={interval}
              onChange={(e) => setIntervalVal(e.target.value)}
            >
              {INTERVALS.map((iv) => (
                <option key={iv} value={iv}>{iv}</option>
              ))}
            </select>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
            <label htmlFor="bt-limit" className="select-label">Historical Bars</label>
            <select
              id="bt-limit"
              className="select-control"
              value={limit}
              onChange={(e) => setLimit(Number(e.target.value))}
            >
              <option value={150}>150 candles</option>
              <option value={300}>300 candles</option>
              <option value={500}>500 candles</option>
              <option value={1000}>1,000 candles</option>
            </select>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
            <label htmlFor="bt-capital" className="select-label">Initial Capital</label>
            <select
              id="bt-capital"
              className="select-control"
              value={initialBalance}
              onChange={(e) => setInitialBalance(Number(e.target.value))}
            >
              <option value={50000}>$50,000</option>
              <option value={100000}>$100,000</option>
              <option value={250000}>$250,000</option>
            </select>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
            <label htmlFor="bt-mode" className="select-label">Validation Mode</label>
            <select
              id="bt-mode"
              className="select-control"
              value={optimize ? "walkforward" : "fixed"}
              onChange={(e) => setOptimize(e.target.value === "walkforward")}
            >
              <option value="walkforward">Walk-Forward Train/Test ({Math.round(trainRatio * 100)}%)</option>
              <option value="fixed">Default Params (Single Pass)</option>
            </select>
          </div>

          {optimize && (
            <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
              <label htmlFor="bt-split" className="select-label">Train Split</label>
              <select
                id="bt-split"
                className="select-control"
                value={trainRatio}
                onChange={(e) => setTrainRatio(Number(e.target.value))}
              >
                <option value={0.6}>60% Train / 40% Test</option>
                <option value={0.7}>70% Train / 30% Test</option>
                <option value={0.8}>80% Train / 20% Test</option>
              </select>
            </div>
          )}
        </div>
      </Card>

      {error && (
        <div className="banner-error" role="alert">
          <span>Backtest Error: {error}</span>
        </div>
      )}

      {metrics && (
        <>
          <section className="kpi-grid" aria-label="Backtest performance metrics">
            <KpiCard
              label="Strategy Return"
              value={`${metrics.total_return_pct >= 0 ? "+" : ""}${metrics.total_return_pct.toFixed(2)}%`}
              delta={`Final equity ${formatCurrency(metrics.final_equity)}`}
              deltaTone={metrics.total_return_pct >= 0 ? "positive" : "negative"}
            />
            <KpiCard
              label="Alpha vs. Buy & Hold"
              value={`${metrics.alpha_pct >= 0 ? "+" : ""}${metrics.alpha_pct.toFixed(2)}%`}
              delta={`Buy & Hold ${metrics.benchmark_return_pct >= 0 ? "+" : ""}${metrics.benchmark_return_pct.toFixed(2)}%`}
              deltaTone={metrics.alpha_pct >= 0 ? "positive" : "negative"}
            />
            <KpiCard
              label="Max Drawdown"
              value={`${metrics.max_drawdown_pct.toFixed(2)}%`}
              delta={`Annualized Sharpe ${metrics.annualized_sharpe.toFixed(2)}`}
            />
            <KpiCard
              label="Win Rate"
              value={`${metrics.win_rate_pct.toFixed(1)}%`}
              delta={`${metrics.closed_trades} closed trades • PF ${metrics.profit_factor.toFixed(2)}`}
            />
          </section>

          <Card
            title={`${report.symbol} — ${report.strategy_name}`}
            subtitle={`${report.interval} candles • Total commissions paid: ${formatCurrency(metrics.total_commission)}`}
          >
            <BacktestComparisonChart
              points={report.equity_curve || []}
              initialBalance={Number(initialBalance)}
              splitIndex={report.split_index}
            />
          </Card>

          {report.optimized && report.train_metrics && report.test_metrics && (
            <div className="grid-equal-2col">
              <Card
                title="Walk-Forward Train vs. Out-of-Sample Test"
                subtitle={`Split at bar ${report.split_index} (${report.split_timestamp?.replace("T", " ").slice(0, 16)})`}
              >
                <div className="table-wrap">
                  <table className="enterprise-table">
                    <thead>
                      <tr>
                        <th>Metric</th>
                        <th className="align-right">In-Sample Train</th>
                        <th className="align-right">Out-of-Sample Test</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td className="cell-secondary">Strategy Return</td>
                        <td className="align-right mono-num cell-primary">
                          {report.train_metrics.total_return_pct >= 0 ? "+" : ""}
                          {report.train_metrics.total_return_pct.toFixed(2)}%
                        </td>
                        <td
                          className={`align-right mono-num cell-primary ${
                            report.test_metrics.total_return_pct >= 0 ? "txt-positive" : "txt-negative"
                          }`}
                        >
                          {report.test_metrics.total_return_pct >= 0 ? "+" : ""}
                          {report.test_metrics.total_return_pct.toFixed(2)}%
                        </td>
                      </tr>
                      <tr>
                        <td className="cell-secondary">Buy &amp; Hold</td>
                        <td className="align-right mono-num">
                          {report.train_metrics.benchmark_return_pct.toFixed(2)}%
                        </td>
                        <td className="align-right mono-num">
                          {report.test_metrics.benchmark_return_pct.toFixed(2)}%
                        </td>
                      </tr>
                      <tr>
                        <td className="cell-secondary">Alpha</td>
                        <td className="align-right mono-num">
                          {report.train_metrics.alpha_pct >= 0 ? "+" : ""}
                          {report.train_metrics.alpha_pct.toFixed(2)}%
                        </td>
                        <td className="align-right mono-num">
                          {report.test_metrics.alpha_pct >= 0 ? "+" : ""}
                          {report.test_metrics.alpha_pct.toFixed(2)}%
                        </td>
                      </tr>
                      <tr>
                        <td className="cell-secondary">Max Drawdown</td>
                        <td className="align-right mono-num">
                          {report.train_metrics.max_drawdown_pct.toFixed(2)}%
                        </td>
                        <td className="align-right mono-num">
                          {report.test_metrics.max_drawdown_pct.toFixed(2)}%
                        </td>
                      </tr>
                      <tr>
                        <td className="cell-secondary">Annualized Sharpe</td>
                        <td className="align-right mono-num">
                          {report.train_metrics.annualized_sharpe.toFixed(2)}
                        </td>
                        <td className="align-right mono-num">
                          {report.test_metrics.annualized_sharpe.toFixed(2)}
                        </td>
                      </tr>
                      <tr>
                        <td className="cell-secondary">Win Rate / Closed</td>
                        <td className="align-right mono-num">
                          {report.train_metrics.win_rate_pct.toFixed(1)}% ({report.train_metrics.closed_trades})
                        </td>
                        <td className="align-right mono-num">
                          {report.test_metrics.win_rate_pct.toFixed(1)}% ({report.test_metrics.closed_trades})
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </Card>

              <Card
                title="Trained Parameter Selection"
                subtitle="Best parameter set selected strictly on the in-sample training window"
              >
                <div className="spec-list">
                  {Object.entries(report.chosen_params || {}).map(([k, v]) => (
                    <div className="spec-row" key={k}>
                      <span className="spec-label">{k}</span>
                      <span className="spec-value mono-num">{String(v)}</span>
                    </div>
                  ))}
                </div>

                {report.top_trials?.length > 0 && (
                  <div style={{ marginTop: "14px", paddingTop: "12px", borderTop: "1px solid var(--border-default)" }}>
                    <button
                      type="button"
                      className="disclosure-btn"
                      onClick={() => setShowTrials((s) => !s)}
                      aria-expanded={showTrials}
                    >
                      {showTrials ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                      {showTrials ? "Hide grid search trials" : `Inspect top ${report.top_trials.length} parameter trials`}
                    </button>

                    {showTrials && (
                      <div className="table-wrap" style={{ marginTop: "10px" }}>
                        <table className="enterprise-table">
                          <thead>
                            <tr>
                              <th>Parameters</th>
                              <th className="align-right">Train Ret</th>
                              <th className="align-right">Max DD</th>
                              <th className="align-right">Trades</th>
                            </tr>
                          </thead>
                          <tbody>
                            {report.top_trials.map((trial, i) => (
                              <tr key={i}>
                                <td className="mono-num cell-secondary">
                                  {Object.entries(trial.params)
                                    .map(([k, v]) => `${k}=${v}`)
                                    .join(", ")}
                                </td>
                                <td className="align-right mono-num">{trial.train_return_pct}%</td>
                                <td className="align-right mono-num">{trial.train_max_dd_pct}%</td>
                                <td className="align-right mono-num">{trial.train_trades}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                )}
              </Card>
            </div>
          )}

          <Card
            title="Simulated Historical Trades"
            subtitle={`${trades.length} executed orders across ${report.candle_count} historical candles`}
          >
            {visibleTrades.length === 0 ? (
              <div className="empty-state">
                No historical trades triggered with these parameters. Try expanding candles or adjusting timeframe.
              </div>
            ) : (
              <>
                <div className="table-wrap">
                  <table className="enterprise-table">
                    <thead>
                      <tr>
                        <th>Bar</th>
                        <th>Timestamp</th>
                        <th>Side</th>
                        <th className="align-right">Price</th>
                        <th className="align-right">Quantity</th>
                        <th className="align-right">Net P&amp;L</th>
                        <th>Reason</th>
                      </tr>
                    </thead>
                    <tbody>
                      {visibleTrades.map((t, idx) => (
                        <tr key={`${t.bar_index}-${idx}`}>
                          <td className="mono-num cell-secondary">#{t.bar_index}</td>
                          <td className="mono-num cell-secondary">
                            {t.timestamp?.replace("T", " ").slice(0, 16)}
                          </td>
                          <td><SignalStatus signal={t.action} /></td>
                          <td className="align-right mono-num">{formatPrice(t.price)}</td>
                          <td className="align-right mono-num">{t.amount}</td>
                          <td
                            className={`align-right mono-num ${
                              t.action === "SELL"
                                ? t.net_pnl > 0
                                  ? "txt-positive"
                                  : t.net_pnl < 0
                                    ? "txt-negative"
                                    : "txt-muted"
                                : "txt-muted"
                            }`}
                          >
                            {t.action === "SELL"
                              ? `${t.net_pnl >= 0 ? "+" : ""}${formatCurrency(t.net_pnl)} (${t.pnl_pct >= 0 ? "+" : ""}${t.pnl_pct}%)`
                              : "--"}
                          </td>
                          <td className="cell-secondary">{t.reason}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {trades.length > PAGE_SIZE && (
                  <div className="pagination-bar">
                    <span>
                      Page {currentPage} of {totalPages}
                    </span>
                    <div className="pagination-controls">
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={currentPage <= 1}
                        onClick={() => setTradePage((p) => Math.max(1, p - 1))}
                      >
                        Previous
                      </button>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={currentPage >= totalPages}
                        onClick={() => setTradePage((p) => Math.min(totalPages, p + 1))}
                      >
                        Next
                      </button>
                    </div>
                  </div>
                )}
              </>
            )}
          </Card>
        </>
      )}
    </>
  );
}
