import React, { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { Card, PageHeader, StatusText } from "../components/ui";

export function ConnectionsPage({ health, market, roostoo, busyAction, onProviderChange }) {
  const [showRawHealth, setShowRawHealth] = useState(false);
  const keyStatus = health?.key_status || {};
  const supported = roostoo?.supported_bot_pairs || [];
  const unsupported = roostoo?.unsupported_bot_pairs || [];

  return (
    <>
      <PageHeader
        title="Connections & API"
        description="Market data provider configuration, credential readiness, and exchange compatibility."
        actions={
          <div className="select-group">
            <label htmlFor="conn-feed-select" className="select-label">
              Primary Provider
            </label>
            <select
              id="conn-feed-select"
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
        }
      />

      <Card
        title="Provider & Credential Status"
        subtitle="API keys are read strictly from .env and never exposed to the browser"
      >
        <div className="table-wrap">
          <table className="enterprise-table">
            <thead>
              <tr>
                <th>Integration</th>
                <th>Role</th>
                <th>Authentication</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td className="cell-primary">Binance Spot REST</td>
                <td className="cell-secondary">Real-time 24h tickers &amp; OHLCV klines</td>
                <td>{keyStatus.binance_api_key ? "API Key Configured (.env)" : "Public Endpoint"}</td>
                <td>
                  <StatusText
                    label={
                      market?.provider_used === "binance"
                        ? `Active (${market.latency_ms} ms)`
                        : "Available"
                    }
                    tone={market?.provider_used === "binance" ? "success" : "neutral"}
                  />
                </td>
              </tr>
              <tr>
                <td className="cell-primary">CoinGecko REST</td>
                <td className="cell-secondary">Fallback live spot pricing</td>
                <td>{keyStatus.coingecko_api_key ? "API Key Configured (.env)" : "Public Endpoint"}</td>
                <td>
                  <StatusText
                    label={
                      market?.provider_used === "coingecko"
                        ? `Active (${market.latency_ms} ms)`
                        : "Available"
                    }
                    tone={market?.provider_used === "coingecko" ? "success" : "neutral"}
                  />
                </td>
              </tr>
              <tr>
                <td className="cell-primary">Roostoo Mock Exchange</td>
                <td className="cell-secondary">Paper wallet sync &amp; simulated order routing</td>
                <td>{keyStatus.roostoo_keys ? "HMAC Keys Configured (.env)" : "Unset (.env)"}</td>
                <td>
                  <StatusText
                    label={
                      roostoo?.exchange_running
                        ? `Online (${roostoo.total_pairs} pairs)`
                        : "Checking"
                    }
                    tone={roostoo?.exchange_running ? "success" : "warning"}
                  />
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </Card>

      <Card
        title="Roostoo Exchange Pair Compatibility"
        subtitle={`${supported.length} of 8 bot pairs are tradeable on Roostoo; all 8 pairs price via Binance/CoinGecko`}
      >
        <div className="spec-list">
          <div className="spec-row">
            <span className="spec-label">Supported on Roostoo</span>
            <span className="spec-value mono-num">
              {supported.length ? supported.join(", ") : "Loading..."}
            </span>
          </div>
          <div className="spec-row">
            <span className="spec-label">Unavailable on Roostoo (excluded in roostoo mode)</span>
            <span className="spec-value mono-num txt-muted">
              {unsupported.length ? unsupported.join(", ") : "None"}
            </span>
          </div>
          <div className="spec-row">
            <span className="spec-label">Active Execution Mode</span>
            <span className="spec-value" style={{ textTransform: "uppercase" }}>
              {health?.execution_mode || "paper"}
            </span>
          </div>
        </div>

        <div style={{ marginTop: "14px", paddingTop: "12px", borderTop: "1px solid var(--border-default)" }}>
          <button
            type="button"
            className="disclosure-btn"
            onClick={() => setShowRawHealth((v) => !v)}
            aria-expanded={showRawHealth}
          >
            {showRawHealth ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
            {showRawHealth ? "Hide system diagnostics" : "Show system diagnostics"}
          </button>

          {showRawHealth && (
            <pre
              style={{
                marginTop: "10px",
                padding: "12px",
                backgroundColor: "var(--bg-page)",
                border: "1px solid var(--border-default)",
                borderRadius: "var(--radius-md)",
                fontSize: "12px",
                fontFamily: "var(--font-mono)",
                overflowX: "auto",
                color: "var(--text-primary)",
              }}
            >
              {JSON.stringify({ health, roostoo }, null, 2)}
            </pre>
          )}
        </div>
      </Card>
    </>
  );
}
