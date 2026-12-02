import React, { useMemo, useState } from "react";
import { RefreshCw, RotateCcw } from "lucide-react";
import { Card, PageHeader, SignalStatus, formatCurrency, formatPrice } from "../components/ui";

const ACTION_FILTERS = ["ALL", "BUY", "SELL"];
const PAGE_SIZE = 10;

export function ExecutionsPage({ portfolio, busyAction, onRunCycle, onReset }) {
  const [actionFilter, setActionFilter] = useState("ALL");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [confirmReset, setConfirmReset] = useState(false);

  const openPositions = (portfolio?.positions || []).filter((p) => p.quantity > 0);
  const allTrades = portfolio?.trade_log || [];

  const filteredTrades = useMemo(() => {
    const q = search.trim().toLowerCase();
    return allTrades.filter((t) => {
      if (actionFilter !== "ALL" && (t.action || "").toUpperCase() !== actionFilter) return false;
      if (q) {
        const hay = `${t.symbol} ${t.reason || ""} ${t.exit_reason || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [allTrades, actionFilter, search]);

  const totalPages = Math.max(1, Math.ceil(filteredTrades.length / PAGE_SIZE));
  const currentPage = Math.min(page, totalPages);
  const visibleTrades = filteredTrades.slice(
    (currentPage - 1) * PAGE_SIZE,
    currentPage * PAGE_SIZE
  );

  return (
    <>
      <PageHeader
        title="Positions & Executions"
        description="Active portfolio holdings, unrealized performance, and full order execution audit log."
        actions={
          <>
            {confirmReset ? (
              <>
                <button
                  type="button"
                  className="btn btn-danger-outline"
                  onClick={async () => {
                    await onReset();
                    setConfirmReset(false);
                  }}
                  disabled={Boolean(busyAction)}
                >
                  Confirm Wallet Reset
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setConfirmReset(false)}
                  disabled={Boolean(busyAction)}
                >
                  Cancel
                </button>
              </>
            ) : (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => setConfirmReset(true)}
                disabled={Boolean(busyAction)}
              >
                <RotateCcw size={13} />
                Reset Paper Wallet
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

      <Card
        title="Open Positions"
        subtitle={`${openPositions.length} active holding${openPositions.length === 1 ? "" : "s"} out of 8 configured pairs`}
      >
        {openPositions.length === 0 ? (
          <div className="empty-state">
            No open holdings at this time. Execute a cycle when entry conditions align to open positions.
          </div>
        ) : (
          <div className="table-wrap">
            <table className="enterprise-table">
              <thead>
                <tr>
                  <th>Pair</th>
                  <th className="align-right">Target Wt</th>
                  <th className="align-right">Quantity</th>
                  <th className="align-right">Entry Price</th>
                  <th className="align-right">Current Price</th>
                  <th className="align-right">Market Value</th>
                  <th className="align-right">Unrealized P&amp;L</th>
                </tr>
              </thead>
              <tbody>
                {openPositions.map((pos) => (
                  <tr key={pos.symbol}>
                    <td>
                      <div className="cell-primary">{pos.symbol}</div>
                      <div className="cell-secondary">{pos.name}</div>
                    </td>
                    <td className="align-right mono-num">{(pos.weight * 100).toFixed(0)}%</td>
                    <td className="align-right mono-num">{pos.quantity}</td>
                    <td className="align-right mono-num">{formatPrice(pos.entry_price)}</td>
                    <td className="align-right mono-num">{formatPrice(pos.current_price)}</td>
                    <td className="align-right mono-num cell-primary">
                      {formatCurrency(pos.market_value)}
                    </td>
                    <td
                      className={`align-right mono-num ${
                        pos.unrealized_pnl_pct > 0
                          ? "txt-positive"
                          : pos.unrealized_pnl_pct < 0
                            ? "txt-negative"
                            : "txt-muted"
                      }`}
                    >
                      {pos.unrealized_pnl_pct >= 0 ? "+" : ""}
                      {pos.unrealized_pnl_pct.toFixed(2)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <Card
        title="Trade Execution Log"
        subtitle={`${filteredTrades.length} matching order${filteredTrades.length === 1 ? "" : "s"}`}
      >
        <div className="table-toolbar">
          <div className="filter-tabs" role="group" aria-label="Filter executions by side">
            {ACTION_FILTERS.map((f) => (
              <button
                key={f}
                type="button"
                className={`filter-tab ${actionFilter === f ? "active" : ""}`}
                onClick={() => {
                  setActionFilter(f);
                  setPage(1);
                }}
              >
                {f}
              </button>
            ))}
          </div>

          <input
            type="search"
            className="input-control"
            placeholder="Search pair or reason..."
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            aria-label="Search executions"
          />
        </div>

        {visibleTrades.length === 0 ? (
          <div className="empty-state">No trade executions recorded for the current filter.</div>
        ) : (
          <>
            <div className="table-wrap">
              <table className="enterprise-table">
                <thead>
                  <tr>
                    <th>Timestamp</th>
                    <th>Side</th>
                    <th>Pair</th>
                    <th className="align-right">Quantity</th>
                    <th className="align-right">Fill Price</th>
                    <th className="align-right">Commission</th>
                    <th className="align-right">Cash After</th>
                    <th>Trigger Reason</th>
                  </tr>
                </thead>
                <tbody>
                  {visibleTrades.map((t, idx) => (
                    <tr key={`${t.timestamp}-${idx}`}>
                      <td className="mono-num cell-secondary">
                        {t.timestamp?.replace("T", " ").slice(0, 19)}
                      </td>
                      <td>
                        <SignalStatus signal={t.action} />
                      </td>
                      <td className="cell-primary">{t.symbol}</td>
                      <td className="align-right mono-num">{t.amount}</td>
                      <td className="align-right mono-num">{formatPrice(t.price)}</td>
                      <td className="align-right mono-num">
                        ${Number(t.commission || 0).toFixed(4)}
                      </td>
                      <td className="align-right mono-num">
                        {formatCurrency(t.remaining_balance || 0)}
                      </td>
                      <td className="cell-secondary">{t.exit_reason || t.reason || "--"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {filteredTrades.length > PAGE_SIZE && (
              <div className="pagination-bar">
                <span>
                  Page {currentPage} of {totalPages}
                </span>
                <div className="pagination-controls">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={currentPage <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={currentPage >= totalPages}
                    onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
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
  );
}
