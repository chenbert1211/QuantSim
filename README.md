# QuantSim — Realistic Backtesting (with Streamlit UI)
This is a minimal, plug‑in style scaffold for realistic backtesting and paper trading. It currently includes:
- Backtesting with realistic fills (fees, slippage, partial fills, latency)
- Crypto data via CCXT (Kraken by default) and stock data via yfinance
- Strategy plugin folder (`/strategies`) with an adaptive Z‑score example
- Excel/CSV exports + Plotly chart
- Streamlit dashboard in `dash/app.py` to run backtests via a UI

## Quick Start (macOS)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py          # runs using config.yaml → outputs/backtests/*
```

## Run the UI
```bash
source .venv/bin/activate
streamlit run dash/app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501). Choose your symbol, timeframe, strategy params, and click **Run Backtest**.

## Notes
- yfinance is not true real‑time; it's fine for backtests. For live paper trading of stocks, plug in Alpaca/Polygon later.
- For crypto live paper trading, add a LiveEngine loop + CCXT websockets (or CCXT Pro) and a `PaperBroker` that posts simulated fills.
- The options fill model is not included in this minimal zip; the README and scaffold are ready to accept an `OptionSimBroker` later.

## Folder Structure
```
quantsim/
  main.py
  config.yaml
  requirements.txt
  core/
    data.py
    fills.py
    broker.py
    engine.py
    reporting.py
  strategies/
    base.py
    zscore_pair.py
  dash/
    app.py
  outputs/
    backtests/
    live_logs/
```
# QuantSim
