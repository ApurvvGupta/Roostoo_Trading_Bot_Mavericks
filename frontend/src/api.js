const JSON_HEADERS = { "Content-Type": "application/json" };

async function request(path, options = {}) {
  const res = await fetch(path, options);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    throw new Error(data?.detail || `HTTP ${res.status}`);
  }
  return data;
}

export const api = {
  getHealth: () => request("/api/health"),
  getStrategy: () => request("/api/strategy"),
  getStrategies: () => request("/api/strategies"),
  selectStrategy: (strategyId, params = {}) =>
    request("/api/strategy/select", {
      method: "POST",
      headers: JSON_HEADERS,
      body: JSON.stringify({ strategy_id: strategyId, params }),
    }),
  runBacktest: (payload) =>
    request("/api/backtest/run", {
      method: "POST",
      headers: JSON_HEADERS,
      body: JSON.stringify(payload),
    }),
  getMarket: (provider) =>
    request(provider ? `/api/market?provider=${encodeURIComponent(provider)}` : "/api/market"),
  getKlines: (symbol, interval = "1m", limit = 40) => {
    const slug = symbol.replace("/", "-");
    return request(`/api/klines/${encodeURIComponent(slug)}?interval=${interval}&limit=${limit}`);
  },
  getPortfolio: () => request("/api/portfolio"),
  getRoostooStatus: () => request("/api/roostoo/status"),
  stepBot: () => request("/api/bot/step", { method: "POST" }),
  startBot: (intervalSec = 15) =>
    request("/api/bot/start", {
      method: "POST",
      headers: JSON_HEADERS,
      body: JSON.stringify({ interval_sec: intervalSec }),
    }),
  stopBot: () => request("/api/bot/stop", { method: "POST" }),
  resetBot: () => request("/api/bot/reset", { method: "POST" }),
  switchProvider: (provider) =>
    request("/api/provider", {
      method: "POST",
      headers: JSON_HEADERS,
      body: JSON.stringify({ provider }),
    }),
};
