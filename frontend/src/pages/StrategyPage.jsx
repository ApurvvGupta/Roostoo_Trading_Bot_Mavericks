import React from "react";
import { Card, PageHeader, SignalStatus, StatusText, formatPrice } from "../components/ui";

export function StrategyPage({ strategy, strategiesCatalog, market, onSelectStrategy, onNavigate }) {
  const pairs = market?.pairs || [];
  const strategies = strategiesCatalog?.strategies || [];
  const activeId = strategiesCatalog?.active_strategy_id || strategy?.active_strategy_id || "ma_rsi_adx";

  return (
    <>
      <PageHeader
        title="Strategy & Risk"
        description="Algorithmic signal thresholds, automated exit guardrails, and active strategy selection."
        actions={
          onNavigate && (
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => onNavigate("backtest")}
            >
              Open Backtesting Lab &rarr;
            </button>
          )
        }
      />

      {strategies.length > 0 && (
        <Card
          title="Available Strategy Engines"
          subtitle="Select which strategy drives live/paper signal evaluation across all 8 pairs"
        >
          <div className="table-wrap">
            <table className="enterprise-table">
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>Category</th>
                  <th>Logic Summary</th>
                  <th>Status</th>
                  <th className="align-right">Action</th>
                </tr>
              </thead>
              <tbody>
                {strategies.map((s) => {
                  const isActive = s.id === activeId;
                  return (
                    <tr key={s.id}>
                      <td className="cell-primary">{s.name}</td>
                      <td className="cell-secondary">{s.category}</td>
                      <td className="cell-secondary" style={{ whiteSpace: "normal", minWidth: "240px" }}>
                        {s.description}
                      </td>
                      <td>
                        <StatusText
                          label={isActive ? "Active" : "Standby"}
                          tone={isActive ? "success" : "neutral"}
                        />
                      </td>
                      <td className="align-right">
                        <button
                          type="button"
                          className={`btn btn-sm ${isActive ? "btn-secondary" : "btn-primary"}`}
                          disabled={isActive}
                          onClick={() => onSelectStrategy && onSelectStrategy(s.id, s.default_params)}
                        >
                          {isActive ? "Selected" : "Activate"}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      <div className="grid-equal-2col">
        <Card title="Entry Signal Parameters" subtitle="Moving average crossover confirmed by momentum and trend strength">
          <div className="spec-list">
            <div className="spec-row">
              <span className="spec-label">Short Moving Average Window</span>
              <span className="spec-value">{strategy?.short_window ?? 5} periods</span>
            </div>
            <div className="spec-row">
              <span className="spec-label">Long Moving Average Window</span>
              <span className="spec-value">{strategy?.long_window ?? 15} periods</span>
            </div>
            <div className="spec-row">
              <span className="spec-label">RSI Lookback &amp; Buy Gate</span>
              <span className="spec-value">
                RSI({strategy?.rsi_period ?? 14}) &gt; {strategy?.rsi_buy_threshold ?? 47}
              </span>
            </div>
            <div className="spec-row">
              <span className="spec-label">RSI Sell Gate</span>
              <span className="spec-value">
                RSI({strategy?.rsi_period ?? 14}) &lt; {strategy?.rsi_sell_threshold ?? 53}
              </span>
            </div>
            <div className="spec-row">
              <span className="spec-label">ADX Trend Filter</span>
              <span className="spec-value">
                ADX({strategy?.adx_period ?? 7}) &gt; {strategy?.adx_threshold ?? 15}
              </span>
            </div>
          </div>
        </Card>

        <Card title="Risk &amp; Exit Controls" subtitle="Commission-adjusted targets and position exposure limits">
          <div className="spec-list">
            <div className="spec-row">
              <span className="spec-label">Profit Target (net of 0.2% round-trip fee)</span>
              <span className="spec-value">+{strategy?.profit_target_pct ?? 1.4}%</span>
            </div>
            <div className="spec-row">
              <span className="spec-label">Stop Loss Threshold</span>
              <span className="spec-value">{strategy?.stop_loss_pct ?? -0.4}%</span>
            </div>
            <div className="spec-row">
              <span className="spec-label">Trailing Stop Activation</span>
              <span className="spec-value">+{strategy?.trailing_stop_activation_pct ?? 0.8}%</span>
            </div>
            <div className="spec-row">
              <span className="spec-label">Trailing Stop Distance</span>
              <span className="spec-value">{strategy?.trailing_stop_pct ?? 0.5}%</span>
            </div>
            <div className="spec-row">
              <span className="spec-label">Max Position Holding Window</span>
              <span className="spec-value">{strategy?.max_holding_hours ?? 12} hours</span>
            </div>
          </div>
        </Card>
      </div>

      <Card
        title="Indicator Readiness by Asset"
        subtitle="Warmup candle sample counts and live indicator outputs evaluated by TradingBotV2"
      >
        {!pairs.length ? (
          <div className="empty-state">No market snapshot loaded yet.</div>
        ) : (
          <div className="table-wrap">
            <table className="enterprise-table">
              <thead>
                <tr>
                  <th>Pair</th>
                  <th className="align-right">Allocation Wt</th>
                  <th className="align-right">Samples</th>
                  <th>Buffer Status</th>
                  <th className="align-right">MA(5)</th>
                  <th className="align-right">MA(15)</th>
                  <th className="align-right">RSI(14)</th>
                  <th className="align-right">ADX(7)</th>
                  <th>Signal</th>
                </tr>
              </thead>
              <tbody>
                {pairs.map((row) => {
                  const sig = row.signal || {};
                  const ready = Boolean(sig.ready);
                  return (
                    <tr key={row.symbol}>
                      <td className="cell-primary">{row.symbol}</td>
                      <td className="align-right mono-num">{(row.weight * 100).toFixed(0)}%</td>
                      <td className="align-right mono-num">
                        {sig.samples ?? 0}/{sig.required_samples ?? 15}
                      </td>
                      <td>
                        <StatusText label={ready ? "Ready" : "Warming up"} tone={ready ? "success" : "warning"} />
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
