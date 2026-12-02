import React, { useCallback, useEffect, useState } from "react";
import { Menu } from "lucide-react";
import { api } from "./api";
import { Sidebar } from "./components/Sidebar";
import { BacktestPage } from "./pages/BacktestPage";
import { ConnectionsPage } from "./pages/ConnectionsPage";
import { ExecutionsPage } from "./pages/ExecutionsPage";
import { MarketsPage } from "./pages/MarketsPage";
import { OverviewPage } from "./pages/OverviewPage";
import { StrategyPage } from "./pages/StrategyPage";

const VALID_PAGES = new Set([
  "overview",
  "markets",
  "executions",
  "strategy",
  "backtest",
  "connections",
]);

function getPageFromHash() {
  const hash = window.location.hash.replace("#", "").toLowerCase();
  return VALID_PAGES.has(hash) ? hash : "overview";
}

export default function App() {
  const [activePage, setActivePage] = useState(getPageFromHash);
  const [mobileOpen, setMobileOpen] = useState(false);

  const [health, setHealth] = useState(null);
  const [strategy, setStrategy] = useState(null);
  const [strategiesCatalog, setStrategiesCatalog] = useState(null);
  const [market, setMarket] = useState(null);
  const [portfolio, setPortfolio] = useState(null);
  const [roostoo, setRoostoo] = useState(null);
  const [selectedPair, setSelectedPair] = useState("BTC/USD");
  const [interval, setIntervalVal] = useState("1m");
  const [klines, setKlines] = useState([]);
  const [loading, setLoading] = useState(true);
  const [busyAction, setBusyAction] = useState("");
  const [error, setError] = useState(null);

  const navigate = useCallback((pageId) => {
    const next = VALID_PAGES.has(pageId) ? pageId : "overview";
    setActivePage(next);
    if (window.location.hash !== `#${next}`) {
      window.location.hash = `#${next}`;
    }
  }, []);

  useEffect(() => {
    const onHashChange = () => setActivePage(getPageFromHash());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const loadSnapshot = useCallback(async (providerOverride) => {
    try {
      const [h, m, p, s, cat] = await Promise.all([
        api.getHealth(),
        api.getMarket(providerOverride),
        api.getPortfolio(),
        api.getStrategy(),
        api.getStrategies(),
      ]);
      setHealth(h);
      setMarket(m);
      setPortfolio(p);
      setStrategy(s);
      setStrategiesCatalog(cat);
      setError(null);
    } catch (err) {
      setError(err.message || "Failed to connect to trading API");
    } finally {
      setLoading(false);
    }
  }, []);

  const loadChart = useCallback(async (pair, tf) => {
    try {
      const res = await api.getKlines(pair, tf, 40);
      setKlines(res.candles || []);
    } catch {
      setKlines([]);
    }
  }, []);

  useEffect(() => {
    loadSnapshot();
    api.getRoostooStatus().then(setRoostoo).catch(() => {});
  }, [loadSnapshot]);

  useEffect(() => {
    loadChart(selectedPair, interval);
  }, [selectedPair, interval, loadChart]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      loadSnapshot();
      loadChart(selectedPair, interval);
    }, 15000);
    return () => window.clearInterval(timer);
  }, [loadSnapshot, loadChart, selectedPair, interval]);

  const runAction = async (label, fn) => {
    setBusyAction(label);
    try {
      await fn();
      await loadSnapshot();
      await loadChart(selectedPair, interval);
      setError(null);
    } catch (err) {
      setError(err.message || `Action "${label}" failed`);
    } finally {
      setBusyAction("");
    }
  };

  const handleProviderChange = async (nextProvider) => {
    await runAction("provider", async () => {
      await api.switchProvider(nextProvider);
      const m = await api.getMarket(nextProvider);
      setMarket(m);
    });
  };

  const handleToggleAuto = () => {
    if (health?.auto_running) {
      return runAction("stop", api.stopBot);
    }
    return runAction("start", () => api.startBot(15));
  };

  const handleSelectPairAndNavigate = (symbol) => {
    setSelectedPair(symbol);
    navigate("markets");
  };

  const handleSelectStrategy = async (strategyId, params = {}) => {
    await runAction("strategy", () => api.selectStrategy(strategyId, params));
  };

  return (
    <div className="app-shell">
      <Sidebar
        activePage={activePage}
        onNavigate={navigate}
        health={health}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
      />

      <div className="main-workspace">
        <div className="mobile-topbar">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => setMobileOpen(true)}
            aria-label="Open navigation"
          >
            <Menu size={15} />
            Menu
          </button>
          <span style={{ fontWeight: 600, fontSize: "14px" }}>Mavericks Trading</span>
          <span style={{ width: "56px" }} />
        </div>

        <main className="content-container">
          {error && (
            <div className="banner-error" role="alert">
              <span>API Error: {error}</span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => loadSnapshot()}
              >
                Retry
              </button>
            </div>
          )}

          {activePage === "overview" && (
            <OverviewPage
              health={health}
              market={market}
              portfolio={portfolio}
              busyAction={busyAction}
              loading={loading}
              onRunCycle={() => runAction("step", api.stepBot)}
              onToggleAuto={handleToggleAuto}
              onProviderChange={handleProviderChange}
              onSelectPairAndNavigate={handleSelectPairAndNavigate}
              onNavigate={navigate}
            />
          )}

          {activePage === "markets" && (
            <MarketsPage
              market={market}
              selectedPair={selectedPair}
              onSelectPair={setSelectedPair}
              interval={interval}
              onIntervalChange={setIntervalVal}
              klines={klines}
              onRefresh={() => runAction("refresh", () => loadSnapshot())}
              loading={loading}
            />
          )}

          {activePage === "executions" && (
            <ExecutionsPage
              portfolio={portfolio}
              busyAction={busyAction}
              onRunCycle={() => runAction("step", api.stepBot)}
              onReset={() => runAction("reset", api.resetBot)}
            />
          )}

          {activePage === "strategy" && (
            <StrategyPage
              strategy={strategy}
              strategiesCatalog={strategiesCatalog}
              market={market}
              onSelectStrategy={handleSelectStrategy}
              onNavigate={navigate}
            />
          )}

          {activePage === "backtest" && (
            <BacktestPage
              strategiesCatalog={strategiesCatalog}
              activeStrategyId={strategiesCatalog?.active_strategy_id || strategy?.active_strategy_id}
              onApplyStrategy={handleSelectStrategy}
            />
          )}

          {activePage === "connections" && (
            <ConnectionsPage
              health={health}
              market={market}
              roostoo={roostoo}
              busyAction={busyAction}
              onProviderChange={handleProviderChange}
            />
          )}
        </main>
      </div>
    </div>
  );
}
