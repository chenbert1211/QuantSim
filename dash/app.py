import streamlit as st
import pandas as pd
import yaml
from datetime import date
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.data import CCXTCrypto, YahooEquities
from core.fills import FillConfig, FillModel
from core.broker import SimBroker
from core.engine import BacktestEngine
from core.reporting import Reporter
from strategies.zscore_pair import ZScoreAdaptive

st.set_page_config(page_title="QuantSim", layout="wide")

st.title("QuantSim — Backtest UI")

with st.sidebar:
    st.header("Run Settings")
    data_type = st.selectbox("Data Source", ["Crypto (CCXT)", "Stocks (yfinance)"])
    if data_type.startswith("Crypto"):
        exchange = st.text_input("Exchange (CCXT id)", "kraken")
        symbol = st.text_input("Symbol (e.g., BTC/USDT)", "BTC/USDT")
        tf = st.selectbox("Timeframe", ["1m","5m","1h","d"], index=0)
    else:
        exchange = None
        symbol = st.text_input("Ticker (e.g., AAPL)", "AAPL")
        tf = st.selectbox("Interval", ["1m","5m","15m","30m","60m","1d"], index=5)

    start = st.date_input("Start", value=date(2024,1,1))
    end = st.date_input("End", value=date(2024,3,1))

    st.subheader("Broker & Fills")
    qty = st.number_input("Order Qty (units)", value=0.01, step=0.01, min_value=0.0, format="%.6f")
    commission_bps = st.number_input("Commission (bps)", value=10, step=1)
    exchange_fee_bps = st.number_input("Exchange Fee (bps)", value=6, step=1)
    participation = st.slider("Participation (impact model)", min_value=0.0, max_value=1.0, value=0.1)
    latency_ms = st.number_input("Latency (ms)", value=150, step=10)
    partial_fills = st.checkbox("Partial fills", value=True)

    st.subheader("Strategy")
    strat_name = st.selectbox("Strategy", ["zscore_pair"])
    lookback_min = st.number_input("lookback_min", value=50, step=5)
    lookback_max = st.number_input("lookback_max", value=300, step=5)
    entry_z = st.number_input("entry_z", value=1.5, step=0.1)
    exit_z = st.number_input("exit_z", value=0.2, step=0.1)
    stop_z = st.number_input("stop_z", value=3.5, step=0.1)

    run_btn = st.button("Run Backtest", type="primary")

def fetch_data(kind, exchange, symbol, tf, start, end):
    if kind.startswith("Crypto"):
        dp = CCXTCrypto(exchange)
    else:
        dp = YahooEquities()
    return dp.ohlcv(symbol, timeframe=tf, start=str(start), end=str(end))

if run_btn:
    try:
        bars = fetch_data(data_type, exchange, symbol, tf, start, end)
        strat = ZScoreAdaptive(
            lookback_min=int(lookback_min),
            lookback_max=int(lookback_max),
            entry_z=float(entry_z),
            exit_z=float(exit_z),
            stop_z=float(stop_z),
        )
        fm = FillModel(FillConfig(
            commission_bps=float(commission_bps),
            exchange_fee_bps=float(exchange_fee_bps),
            participation=float(participation),
            latency_ms=int(latency_ms),
            partial_fills=bool(partial_fills)
        ))
        brk = SimBroker(fm, cash=10_000)
        eng = BacktestEngine(brk, strat, qty=float(qty))
        logs = eng.run(bars)

        rep = Reporter(logs, brk.trades)
        price_series = bars["close"]
        fig = rep.plot(price_series)
        st.plotly_chart(fig, use_container_width=True)

        if not logs.empty:
            current_balance = float(logs.iloc[-1]["equity"])
        else:
            # No logs yet; fall back to cash plus unrealized marked to last price
            last_price = price_series.iloc[-1] if not price_series.empty else 0.0
            current_balance = float(brk.cash + brk.position * last_price)
        total_pnl = current_balance - brk.initial_cash
        st.subheader("Balance Tracker")
        st.metric(
            label="Account Balance",
            value=f"${current_balance:,.2f}",
            delta=f"${total_pnl:,.2f}",
        )

        st.subheader("Trades")
        trades_df = pd.DataFrame(brk.trades)
        if not trades_df.empty:
            trades_df = trades_df.rename(columns={"pnl": "gain_loss"})
        st.dataframe(trades_df)

        st.subheader("Equity Log")
        st.dataframe(logs)

        # TradingView embed (optional, for crypto: attempt to build symbol)
        if data_type.startswith("Crypto"):
            sym = symbol.replace("/", "")
            tvsym = f"{exchange.upper()}:{sym.replace('USDT','USD')}"
        else:
            tvsym = symbol.upper()
        st.subheader("Exchange Chart (TradingView)")
        st.components.v1.html(f'''
            <div class="tradingview-widget-container">
              <div id="tradingview_container"></div>
              <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
              <script type="text/javascript">
              new TradingView.widget({{
                "symbol": "{tvsym}",
                "interval": "60",
                "timezone": "Etc/UTC",
                "theme": "light",
                "style": "1",
                "locale": "en",
                "toolbar_bg": "#f1f3f6",
                "enable_publishing": false,
                "container_id": "tradingview_container",
                "height": 600,
                "width": "100%"
              }});
              </script>
            </div>
        ''', height=620)

    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()
else:
    st.info("Set your parameters on the left and click **Run Backtest**.")
