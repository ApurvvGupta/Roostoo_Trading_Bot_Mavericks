# 🧠 Roostoo Crypto Trading Bot

This repository contains the **full implementation of a live-deployed crypto trading bot**, developed and used during a competitive trading hackathon. The bot employs real-time algorithmic decision-making using a technically sound, fully auditable strategy based on **Moving Averages**, **RSI**, **ADX**, and **systematic risk controls**.

The bot secured **Second place** in the competition by generating the **maximum realized profit** among all participants. This repo includes the **exact code** used during the event.

During the competition, we observed our bot's performance and to enhace the bot's performance and to make sure that it was running efficiently, we adjusted some parameters to make the bot more efficient.

---

## 🚀 Core Strategy

### 📌 Entry Conditions
- **Moving Average Crossover**
  - Buy when **5-period MA > 15-period MA**
  - Confirm trend momentum with RSI and ADX

- **RSI (Relative Strength Index)**
  - Buy if **RSI > 47** (indicates positive momentum)

- **ADX (Average Directional Index)**
  - Trade only when **ADX > 15** (ensures strong trend presence)

### 📌 Exit Conditions
- **Profit Target**: Automatically sell if **net profit exceeds +1.2%** (adjusted for commission)
- **Stop Loss**: Exit if **net loss reaches -0.6%** (protects against trend reversals)
- **Trailing Stop**:
  - Activates when profit reaches **+0.8%**
  - Trails the price by **0.5%** to lock in gains
- **Max Holding Period**: Force-sell any position held for **more than 12 hours**

---

## 🧠 Bot Architecture

### Key Components
- `TradingBot`: Orchestrates signal generation, portfolio management, order placement
- `MovingAverageCrossoverStrategy`: Core signal engine (MA, RSI, ADX)
- `RoostooAPIClient`: Handles mock trading API (compatible with Roostoo platform)
- `RiskManager`: Evaluates P&L, Sharpe Ratio, and other metrics

### Workflow
1. Fetches real-time prices from API
2. Calculates technical indicators
3. Generates buy/sell/hold signal
4. Applies exit logic on open positions
5. Executes trade via mock API
6. Logs every trade and decision reason

---

## 📁 File Structure
```Roostoo_Trading_Bot_Mavericks
├── Trading_bot.py            # Original hackathon submission (preserved untouched)
├── trading_bot_v2.py         # Updated bot: bug fixes, .env config, Binance/CoinGecko live feeds, OHLCV warmup
├── strategies.py             # Pluggable strategy registry (MA+RSI+ADX, Scalper, Mean Reversion, EMA+ATR)
├── backtest.py               # Historical OHLCV backtester & walk-forward train/test optimizer
├── api_server.py             # FastAPI backend API & static React SPA host
├── frontend/                 # React + Vite enterprise dashboard & Backtesting Lab
├── tests/                    # Automated pytest unit, backtest & API tests
├── .env.example              # Optional API keys & execution mode configuration
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
```

---

## ⚡ Running v2 Bot & React Dashboard Locally

1. **Configure optional environment variables** (public Binance & CoinGecko feeds work without keys):
   ```bash
   cp .env.example .env
   ```
2. **Start the FastAPI backend** (serves API + built React app if `frontend/dist` exists):
   ```bash
   uvicorn api_server:app --reload --port 8000
   ```
3. **Run the React frontend in dev mode** (or `npm run build` to serve via FastAPI):
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
4. **Run a single live market cycle, walk-forward backtest, or automated tests**:
   ```bash
   python trading_bot_v2.py --once
   python backtest.py --symbol BTC/USD --strategy ma_rsi_adx --interval 5m --limit 300 --optimize
   pytest -v
   ```

---

## Fresh BUY experiment

After a completed sale during an active BUY signal, the optional re-entry rule waits for a ready HOLD or SELL on that pair before permitting another purchase. Other pairs continue independently. The bot saves this state across restarts. Enable the rule for paper testing with `REQUIRE_FRESH_BUY=true` in the environment. The default is off. Backtest API requests can override the bot setting with the Boolean field `require_fresh_buy`.

To replay four-hour mean reversion with the rule and a 12-hour holding limit, run:

```bash
python backtest.py --symbol BTC/USD --strategy mean_reversion --interval 4h --limit 500 --max-holding-bars 3 --require-fresh-buy
```

Omit `--require-fresh-buy` for the paired baseline. The interval applies to historical replay. The running bot evaluates polling updates after warmup, so its signals can differ from the four-hour replay.

To compare all four strategies over a fixed historical sample, download consecutive five-minute Binance monthly spot archives and run the study from the repository root:

```bash
python -m research.reentry_study --pair BTC/USD BTCUSDT-5m-2025-01.zip BTCUSDT-5m-2025-02.zip BTCUSDT-5m-2025-03.zip
```

The study compares the rule on and off at four intervals, holds the time limit at 12 hours, and uses 0.10% commission and 0.05% slippage per fill. It ranks configurations by final equity from $100,000 and requires at least ten closed trades and positive net return. If none qualify it selects cash. Freeze the selection before evaluating another period. [Binance spot archives](https://data.binance.vision/?prefix=data/spot/monthly/klines/)

## 📈 Performance Metrics
- Real-time equity tracking
- Sharpe Ratio based on daily returns
- Complete trade history logging

Each log entry includes:
- Timestamp
- Symbol
- Entry/exit price
- Quantity
- Commission
- Reason for trade

---

## 🏆 Achievements
- 🥇 **Second Place** in crypto hackathon
- ✅ 100% trade logic alignment with declared indicators
  
---

## 👨‍💻 Authors & Credits
Built by a passionate team Mavericks from **Rajiv Gandhi Institute of Petroleum Technology (RGIPT)** as part of a IEEE RGIPT KodeKurrent hackathon.
## Mavericks Team Members :
Apurv Gupta (Team Leader), Kaushal Sharma, Abhigyan Pandey and Sumit Vatsa


---
