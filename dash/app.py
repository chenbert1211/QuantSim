import streamlit as st
import pandas as pd
from datetime import date, datetime
from pathlib import Path
import sys, os
import yaml

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.data import CCXTCrypto, YahooEquities
from core.fills import FillConfig, FillModel
from core.broker import SimBroker
from core.engine import BacktestEngine
from core.metrics import compute_metrics
from core.reporting import Reporter, export_run_bundle
from strategies.zscore_pair import ZScoreAdaptive
from strategies.mean_reversion_bb_rsi import MeanReversionBBRSI
from strategies.support_resistance import SupportResistance
from strategies.ml_signal import MLSignalStrategy  # NEW


CACHE_DIR = "outputs/data"
SYMBOL_KEY = "BTCUSDT"
HIST_BARS = ["1h", "1d"]
CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def find_cache_file(cache_dir: str, symbol_key: str, bar: str) -> Path | None:
    """Return Path to preferred cache file for bar (parquet preferred, else csv), or None."""
    p = Path(cache_dir) / f"{symbol_key}_{bar}.parquet"
    c = Path(cache_dir) / f"{symbol_key}_{bar}.csv"
    if p.exists():
        return p
    if c.exists():
        return c
    return None


def load_cache_df(path: Path) -> pd.DataFrame:
    """Read parquet/csv, ensure UTC tz-aware index and required columns, sorted by index."""
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    tz = getattr(df.index, "tz", None)
    if tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in cache: {missing}")
    return df[required].sort_index()


def load_config_defaults() -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """Load default start/end from config.yaml as UTC-aware timestamps."""
    try:
        cfg = yaml.safe_load(CONFIG_PATH.read_text())
    except FileNotFoundError:
        return None, None
    except Exception:
        return None, None
    start_raw = cfg.get("start") if isinstance(cfg, dict) else None
    end_raw = cfg.get("end") if isinstance(cfg, dict) else None
    start = pd.to_datetime(start_raw, utc=True) if start_raw else None
    end = pd.to_datetime(end_raw, utc=True) if end_raw else None
    return start, end

def as_naive_utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    # If timezone-aware, convert to UTC then strip tz; if naive, just return
    if getattr(t, "tzinfo", None) is not None:
        try:
            t = t.tz_convert("UTC")
        except Exception:
            # If it's aware but not convertible (already UTC), continue
            pass
        t = t.tz_localize(None)
    return t

st.set_page_config(page_title="QuantSim", layout="wide")

st.title("QuantSim — Backtest UI")

if "cash_delta_input" not in st.session_state:
    st.session_state["cash_delta_input"] = 0.0
if "last_run" not in st.session_state:
    st.session_state["last_run"] = None
if "last_export" not in st.session_state:
    st.session_state["last_export"] = None
if "historic_mode" not in st.session_state:
    st.session_state["historic_mode"] = True

cfg_start_default, cfg_end_default = load_config_defaults()
cfg_start_date = cfg_start_default.date() if cfg_start_default is not None else date(2024, 1, 1)
cfg_end_date = cfg_end_default.date() if cfg_end_default is not None else date(2024, 3, 1)

cache_path: Path | None = None
cache_df: pd.DataFrame | None = None
cache_min = None
cache_max = None
run_disabled = False
selected_start_date = cfg_start_date
selected_end_date = cfg_end_date
data_type = None
exchange = None
symbol = None
tf = None

with st.sidebar:
    st.header("Run Settings")
    historic_mode = st.toggle("Historic (cache)", value=st.session_state["historic_mode"], key="historic_mode_toggle")
    st.session_state["historic_mode"] = historic_mode

    if historic_mode:
        data_type = "Historic"
        exchange = "cache"
        symbol = "BTC/USDT"
        tf = st.selectbox("Timeframe", HIST_BARS, index=0)

        cache_path = find_cache_file(CACHE_DIR, SYMBOL_KEY, tf)
        if cache_path is None:
            st.warning("Cache not found… run: python -m scripts.bootstrap_btc_cache")
            run_disabled = True
        else:
            try:
                cache_df = load_cache_df(cache_path)
                cache_min = cache_df.index.min()
                cache_max = cache_df.index.max()
            except Exception as err:
                st.error(f"Failed to load cache: {err}")
                run_disabled = True
                cache_df = None

        if cache_df is not None:
            min_dt = cache_min
            max_dt = cache_max
            default_start = cfg_start_default if cfg_start_default is not None else min_dt
            default_end = cfg_end_default if cfg_end_default is not None else max_dt
            if default_start is None:
                default_start = min_dt
            if default_end is None:
                default_end = max_dt
            if default_start.tzinfo is None:
                default_start = default_start.tz_localize("UTC")
            else:
                default_start = default_start.tz_convert("UTC")
            if default_end.tzinfo is None:
                default_end = default_end.tz_localize("UTC")
            else:
                default_end = default_end.tz_convert("UTC")
            default_start = min(max(default_start, min_dt), max_dt)
            default_end = min(max(default_end, default_start), max_dt)

            min_date = min_dt.date()
            max_date = max_dt.date()
            default_start_date = default_start.date()
            default_end_date = default_end.date()

            selected_start_date = st.date_input(
                "Start",
                value=default_start_date,
                min_value=min_date,
                max_value=max_date,
            )
            selected_end_date = st.date_input(
                "End",
                value=default_end_date,
                min_value=min_date,
                max_value=max_date,
            )
        else:
            selected_start_date = cfg_start_date
            selected_end_date = cfg_end_date
    else:
        data_type = st.selectbox("Data Source", ["Crypto (CCXT)", "Stocks (yfinance)"])
        if data_type.startswith("Crypto"):
            exchange = st.text_input("Exchange (CCXT id)", "kraken")
            symbol = st.text_input("Symbol (e.g., BTC/USDT)", "BTC/USDT")
            tf = st.selectbox("Timeframe", ["1m","5m","1h","d"], index=0)
        else:
            exchange = None
            symbol = st.text_input("Ticker (e.g., AAPL)", "AAPL")
            tf = st.selectbox("Interval", ["1m","5m","15m","30m","60m","1d"], index=5)

        selected_start_date = st.date_input("Start", value=cfg_start_date)
        selected_end_date = st.date_input("End", value=cfg_end_date)

    st.subheader("Broker & Fills")
    qty = st.number_input("Order Qty (units)", value=0.01, step=0.01, min_value=0.0, format="%.6f")
    starting_cash = st.number_input("Starting Cash (base currency)", value=100000, step=1000)
    commission_bps = st.number_input("Commission (bps)", value=10, step=1)
    exchange_fee_bps = st.number_input("Exchange Fee (bps)", value=6, step=1)
    participation = st.slider("Participation (impact model)", min_value=0.0, max_value=1.0, value=0.1)
    latency_ms = st.number_input("Latency (ms)", value=150, step=10)
    partial_fills = st.checkbox("Partial fills", value=True)

    st.subheader("Strategy")
    strat_name = st.selectbox(
        "Strategy",
        ["zscore_pair", "mean_reversion_bb_rsi", "support_resistance", "ml_signal"],  # NEW
    )
    strategy_params = {}
    if strat_name == "zscore_pair":
        lookback_min = st.number_input("lookback_min", value=50, step=5)
        lookback_max = st.number_input("lookback_max", value=300, step=5)
        entry_z = st.number_input("entry_z", value=1.5, step=0.1)
        exit_z = st.number_input("exit_z", value=0.2, step=0.1)
        stop_z = st.number_input("stop_z", value=3.5, step=0.1)
        strategy_params = {
            "lookback_min": int(lookback_min),
            "lookback_max": int(lookback_max),
            "entry_z": float(entry_z),
            "exit_z": float(exit_z),
            "stop_z": float(stop_z),
        }
    elif strat_name == "mean_reversion_bb_rsi":
        bb_window = st.number_input("BB window", value=20, step=1)
        bb_k = st.number_input("BB k", value=2.0, step=0.1)
        rsi_period = st.number_input("RSI period", value=14, step=1)
        rsi_oversold = st.number_input("RSI oversold", value=30, step=1)
        rsi_overbought = st.number_input("RSI overbought", value=70, step=1)
        strategy_params = {
            "bb_window": int(bb_window),
            "bb_k": float(bb_k),
            "rsi_period": int(rsi_period),
            "rsi_oversold": float(rsi_oversold),
            "rsi_overbought": float(rsi_overbought),
        }
    elif strat_name == "support_resistance":
        sr_window = st.number_input("S/R window", value=50, step=1)
        buffer_bps = st.number_input("Buffer (bps)", value=5.0, step=0.5)
        mr_exit = st.checkbox("Mean-revert exit", value=True)
        stop_mult = st.number_input("Stop multiple (range)", value=1.5, step=0.1)
        strategy_params = {
            "window": int(sr_window),
            "buffer_bps": float(buffer_bps),
            "mean_revert_exit": bool(mr_exit),
            "stop_mult": float(stop_mult),
        }
    elif strat_name == "ml_signal":
        st.markdown("**ML Signal (RandomForest / Logistic Regression)**")

        target_horizon = st.number_input("Target horizon (bars)", value=1, step=1, min_value=1)
        features = st.multiselect(
            "Features",
            [
                "rsi_14",
                "sma_20",
                "sma_50",
                "bb_pos_20_2",
                "zscore_lookback_60",
                "atr_14",
                "ret_1",
                "vol_20",
                "momentum_10",
                "momentum_20",
                "ret_5",
            ],
            default=[
                "rsi_14",
                "sma_20",
                "sma_50",
                "bb_pos_20_2",
                "zscore_lookback_60",
                "atr_14",
                "ret_1",
                "vol_20",
            ],
        )
        model_name = st.selectbox("Model", ["random_forest", "logreg"], index=0)
        rf_n_estimators = st.number_input("RF n_estimators", value=200, step=50, min_value=10)
        rf_max_depth = st.number_input("RF max_depth (0 = None)", value=0, step=1, min_value=0)
        rf_min_samples_leaf = st.number_input("RF min_samples_leaf", value=1, step=1, min_value=1)

        train_window_bars = st.number_input("Train window (bars)", value=5000, step=100, min_value=100)
        retrain_interval_bars = st.number_input("Retrain interval (bars)", value=250, step=50, min_value=0)
        min_train_samples = st.number_input("Min train samples", value=200, step=50, min_value=50)

        threshold_long = st.number_input(
            "Threshold long (proba ≥)", value=0.55, step=0.01, min_value=0.0, max_value=1.0, format="%.2f"
        )
        threshold_short = st.number_input(
            "Threshold short (proba ≤)", value=0.45, step=0.01, min_value=0.0, max_value=1.0, format="%.2f"
        )
        max_holding_bars = st.number_input("Max holding (bars)", value=200, step=10, min_value=0)

        risk_cap_fraction = st.number_input(
            "Risk cap fraction", value=0.10, step=0.01, min_value=0.0, max_value=1.0, format="%.2f"
        )
        allow_short = st.checkbox("Allow shorting", value=False)
        use_hmm = st.checkbox("Use HMM regime detection (if installed)", value=False)
        hmm_states = st.number_input("HMM states", value=2, step=1, min_value=2)

        strat_cfg = {
            "name": "ml_signal",
            "target_horizon": int(target_horizon),
            "features": features,
            "model": model_name,
            "rf_n_estimators": int(rf_n_estimators),
            "rf_max_depth": (None if int(rf_max_depth) == 0 else int(rf_max_depth)),
            "rf_min_samples_leaf": int(rf_min_samples_leaf),
            "train_window_bars": int(train_window_bars),
            "retrain_interval_bars": int(retrain_interval_bars),
            "min_train_samples": int(min_train_samples),
            "threshold_long": float(threshold_long),
            "threshold_short": float(threshold_short),
            "max_holding_bars": int(max_holding_bars),
            "risk_cap_fraction": float(risk_cap_fraction),
            "allow_short": bool(allow_short),
            "use_hmm": bool(use_hmm),
            "hmm_states": int(hmm_states),
        }
        strategy_params = strat_cfg

    st.subheader("Controls")
    st.number_input("Adjust Cash (Δ)", step=100.0, key="cash_delta_input")
    do_invest_all = st.button("Invest All")
    do_sell_all = st.button("Sell All")

    run_btn = st.button("Run Backtest", type="primary", disabled=run_disabled)
    eval_btn = st.button("Evaluate Trade", disabled=st.session_state.get("last_run") is None)

def fetch_data(kind, exchange, symbol, tf, start, end):
    if kind.startswith("Crypto"):
        dp = CCXTCrypto(exchange)
    else:
        dp = YahooEquities()
    return dp.ohlcv(symbol, timeframe=tf, start=str(start), end=str(end))
    
trigger_run = run_btn or do_invest_all or do_sell_all

historic_mode = st.session_state["historic_mode"]
if selected_end_date < selected_start_date:
    selected_end_date = selected_start_date

start_label = selected_start_date.isoformat()
end_label = selected_end_date.isoformat()

if trigger_run:
    try:
        start_ts = None
        end_ts = None
        if historic_mode:
            if cache_df is None or cache_min is None or cache_max is None:
                st.warning("Cache not found… run: python -m scripts.bootstrap_btc_cache")
                st.stop()
            start_ts = pd.Timestamp(selected_start_date).tz_localize("UTC")
            end_ts = pd.Timestamp(selected_end_date).tz_localize("UTC") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
            start_ts = max(start_ts, cache_min)
            end_ts = min(end_ts, cache_max)
            if end_ts < start_ts:
                st.warning("Selected date range is outside cached data.")
                st.stop()
            bars = cache_df.loc[start_ts:end_ts]
            if bars.empty:
                st.warning("No cached data for the selected range.")
                st.stop()
        else:
            bars = fetch_data(data_type, exchange, symbol, tf, start_label, end_label)
            if bars is None or bars.empty:
                st.warning("No data returned for the selected configuration.")
                st.stop()

        bars = bars.copy()
        bars.index = pd.to_datetime(bars.index)
        if getattr(bars.index, "tz", None) is not None:
            try:
                bars.index = bars.index.tz_convert("UTC").tz_localize(None)
            except Exception:
                bars.index = bars.index.tz_localize(None)
        if strat_name == "zscore_pair":
            strat = ZScoreAdaptive(**strategy_params)
        elif strat_name == "mean_reversion_bb_rsi":
            strat = MeanReversionBBRSI(**strategy_params)
        elif strat_name == "support_resistance":
            strat = SupportResistance(**strategy_params)
        elif strat_name == "ml_signal":
            strat = MLSignalStrategy(**strategy_params)
        else:
            raise ValueError(f"Unsupported strategy '{strat_name}' selected.")
        fill_cfg = {
            "commission_bps": float(commission_bps),
            "exchange_fee_bps": float(exchange_fee_bps),
            "participation": float(participation),
            "latency_ms": int(latency_ms),
            "partial_fills": bool(partial_fills),
        }
        fm = FillModel(FillConfig(**fill_cfg))
        run_config = {
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
            "data": {
                "source": data_type,
                "exchange": exchange,
                "symbol": symbol,
                "timeframe": tf,
                "start": start_ts.isoformat() if start_ts is not None else start_label,
                "end": end_ts.isoformat() if end_ts is not None else end_label,
            },
            "broker": {
                "starting_cash": float(starting_cash),
                "order_qty": float(qty),
                "fill_model": fill_cfg,
            },
            "strategy": {
                "name": strat_name,
                "parameters": strategy_params,
            },
        }
        brk = SimBroker(cash=float(starting_cash), fill_model=fm)
        if not hasattr(brk, "initial_cash"):
            brk.initial_cash = float(starting_cash)
        applied_cash_delta = float(st.session_state.get("cash_delta_input", 0.0))
        if applied_cash_delta != 0.0:
            adjust_ts = bars.index[0] if len(bars) else pd.Timestamp.utcnow()
            adjust_ts = as_naive_utc(adjust_ts)
            brk.adjust_cash(adjust_ts, applied_cash_delta, note="cash_adjust")
            brk.initial_cash += applied_cash_delta
            st.session_state["cash_delta_input"] = 0.0

        eng = BacktestEngine(brk, strat, qty=float(qty))
        logs = eng.run(bars)

        price_series = bars["close"]
        if price_series.empty:
            st.warning("Price series is empty for the selected inputs.")
            st.stop()
        last_price = float(price_series.iloc[-1])
        fee_per_unit = last_price * (float(commission_bps) + float(exchange_fee_bps)) / 10_000.0

        if do_invest_all:
            action_ts = as_naive_utc(pd.Timestamp.utcnow())
            filled = brk.buy_max(action_ts, last_price, fee_per_unit=fee_per_unit)
            if filled > 0:
                logs = pd.concat([logs, pd.DataFrame([{
                    "time": action_ts,
                    "equity": brk.mark_to_market_equity(last_price),
                    "pos": brk.position,
                    "price": last_price,
                    "cash": brk.cash,
                    "position_value": brk.position * last_price,
                }])], ignore_index=True)
                st.success(f"Invested all available cash at ~${last_price:,.2f} (qty filled: {filled:,.6f}).")
            else:
                st.info("No cash available to invest.")

        if do_sell_all:
            action_ts = as_naive_utc(pd.Timestamp.utcnow())
            filled = brk.sell_all(action_ts, last_price, fee_per_unit=fee_per_unit)
            if filled > 0:
                logs = pd.concat([logs, pd.DataFrame([{
                    "time": action_ts,
                    "equity": brk.mark_to_market_equity(last_price),
                    "pos": brk.position,
                    "price": last_price,
                    "cash": brk.cash,
                    "position_value": brk.position * last_price,
                }])], ignore_index=True)
                st.success(f"Sold all position at ~${last_price:,.2f} (qty filled: {filled:,.6f}).")
            else:
                st.info("No position available to liquidate.")


        rep = Reporter(logs, brk.trades)
        fig = rep.plot(price_series)
        st.plotly_chart(fig, use_container_width=True)

        trades_df = pd.DataFrame(brk.trades)
        metrics = compute_metrics(logs, trades_df)
        signals_df = pd.DataFrame(eng.signals)
        fills_df = pd.DataFrame(brk.fills)

        current_balance = brk.mark_to_market_equity(last_price)
        total_pnl = current_balance - brk.initial_cash
        st.subheader("Balance Tracker")
        st.metric(
            label="Account Balance",
            value=f"${current_balance:,.2f}",
            delta=f"${total_pnl:,.2f}",
        )
        invested_now = brk.invested_value(last_price)
        st.markdown(f"<div style='color:#d32f2f; font-size:0.9rem;'>Invested: <b>${invested_now:,.2f}</b></div>", unsafe_allow_html=True)

        st.subheader("Performance Metrics")
        st.json(metrics)

        st.subheader("Trades")
        trades_display = trades_df.copy()
        if not trades_display.empty:
            preferred_cols = ["time", "side", "qty", "price", "fees", "invested", "sold", "gain_loss", "note"]
            existing = [c for c in preferred_cols if c in trades_display.columns]
            trades_display = trades_display[existing]
        st.dataframe(trades_display)

        st.subheader("Equity Log (last 20)")
        log_tail = logs.tail(20)
        st.dataframe(log_tail)

        st.session_state["last_run"] = {
            "bars": bars.copy(),
            "signals": signals_df.copy(),
            "trades": trades_df.copy(),
            "fills": fills_df.copy(),
            "equity_curve": logs.copy(),
            "metrics": metrics,
            "config": run_config,
            "notes": f"Backtest executed at {datetime.utcnow().isoformat()}Z for {symbol} using {strat_name}.",
            "symbol": symbol,
            "strategy": strat_name,
        }
        st.session_state["last_export"] = None

        # TradingView embed (optional, for crypto: attempt to build symbol)
        if data_type.startswith("Crypto"):
            sym = symbol.replace("/", "")
            tvsym = f"{exchange.upper()}:{sym.replace('USDT','USD')}"
        elif data_type == "Historic":
            tvsym = "BINANCE:BTCUSDT"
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
elif eval_btn and st.session_state.get("last_run"):
    try:
        run_data = st.session_state.get("last_run", {})
        symbol_slug = str(run_data.get("symbol", "asset")).replace("/", "-")
        strategy_slug = str(run_data.get("strategy", "strategy")).replace(" ", "_")
        run_id = f"{datetime.utcnow():%Y%m%d_%H%M%S}_{symbol_slug}_{strategy_slug}"
        folder, zip_path = export_run_bundle(run_id, run_data)
        zip_bytes = zip_path.read_bytes()
        preview = run_data.get("trades")
        if isinstance(preview, pd.DataFrame):
            preview = preview.head(5)
        st.session_state["last_export"] = {
            "run_id": run_id,
            "folder": str(folder),
            "zip_path": str(zip_path),
            "zip_bytes": zip_bytes,
            "trades_preview": preview,
            "metrics": run_data.get("metrics", {}),
        }
    except Exception as e:
        st.error(f"Failed to export evaluation bundle: {e}")
        st.stop()
else:
    if st.session_state.get("last_run") is None:
        st.info("Set your parameters on the left and click **Run Backtest**.")

export_info = st.session_state.get("last_export")
if export_info:
    zip_name = Path(export_info["zip_path"]).name if export_info.get("zip_path") else "evaluate_bundle.zip"
    st.success(f"Evaluate Trade bundle ready: {export_info.get('zip_path')}")
    st.download_button(
        label="Download Evaluate Bundle",
        data=export_info.get("zip_bytes", b""),
        file_name=zip_name,
        mime="application/zip",
    )
    preview_df = export_info.get("trades_preview")
    if isinstance(preview_df, pd.DataFrame) and not preview_df.empty:
        st.caption("Trades preview (first 5 records)")
        st.dataframe(preview_df)
    export_metrics = export_info.get("metrics", {})
    if export_metrics:
        st.caption("Metrics snapshot")
        st.dataframe(pd.DataFrame([export_metrics]))
