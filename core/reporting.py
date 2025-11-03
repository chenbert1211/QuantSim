import json
from pathlib import Path
import zipfile

import pandas as pd
from pandas.api.types import is_datetime64tz_dtype
import plotly.graph_objects as go


class Reporter:
    def __init__(self, logs_df: pd.DataFrame, trades: list):
        self.logs = logs_df
        self.trades = pd.DataFrame(trades)
        if not self.trades.empty:
            expected_cols = ["time", "side", "qty", "price", "fees", "gain_loss", "invested", "sold", "note"]
            missing = [c for c in expected_cols if c not in self.trades.columns]
            for col in missing:
                if col == "note":
                    self.trades[col] = ""
                else:
                    self.trades[col] = 0.0
            if "pnl" not in self.trades.columns:
                self.trades["pnl"] = self.trades["gain_loss"]

    def plot(self, price_series: pd.Series):
        fig = go.Figure()
        # Equity (left axis)
        fig.add_trace(go.Scatter(x=self.logs["time"], y=self.logs["equity"], name="Equity", mode="lines"))
        # Price (right axis)
        fig.add_trace(go.Scatter(x=price_series.index, y=price_series.values, name="Price", yaxis="y2", mode="lines"))

        # Buy/Sell markers (if trades exist)
        if not self.trades.empty:
            buys = self.trades[self.trades["side"] == "buy"]
            sells = self.trades[self.trades["side"] == "sell"]
            if not buys.empty:
                fig.add_trace(go.Scatter(
                    x=buys["time"], y=buys["price"],
                    mode="markers", name="Buy",
                    marker=dict(symbol="triangle-up", size=10, color="#2ca02c")
                ))
            if not sells.empty:
                fig.add_trace(go.Scatter(
                    x=sells["time"], y=sells["price"],
                    mode="markers", name="Sell",
                    marker=dict(symbol="triangle-down", size=10, color="#d62728")
                ))

        fig.update_layout(
            title="Equity vs Price (with Trade Markers)",
            yaxis2=dict(overlaying='y', side='right', title='Price'),
            yaxis=dict(title='Equity'),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        return fig

    def to_excel(self, path: str, extra_sheets: dict | None = None):
        with pd.ExcelWriter(path) as xw:
            self.logs.to_excel(xw, sheet_name="equity", index=False)
            self.trades.to_excel(xw, sheet_name="trades", index=False)
            if extra_sheets:
                for name, df in extra_sheets.items():
                    pd.DataFrame(df, index=[0]).to_excel(xw, sheet_name=name, index=False)


def _coerce_df(obj, columns: list[str] | None = None) -> pd.DataFrame:
    """
    Returns a DataFrame with a 'time' column if a DatetimeIndex or 'time' exists.
    Ensures requested columns exist (filled with empty/0 defaults) and normalizes time to ISO strings.
    """
    if obj is None:
        return pd.DataFrame(columns=columns or [])

    if isinstance(obj, pd.DataFrame):
        df = obj.copy()
    elif isinstance(obj, pd.Series):
        df = obj.to_frame(name=obj.name or "value").reset_index().rename(columns={"index": "time"})
    elif isinstance(obj, list):
        df = pd.DataFrame(obj)
        if df.empty and columns:
            df = pd.DataFrame(columns=columns)
    elif isinstance(obj, dict):
        df = pd.DataFrame([obj])
    else:
        df = pd.DataFrame(columns=columns or [])

    # If the index is datetime-like, surface it as 'time'
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index().rename(columns={"index": "time"})

    # Normalize 'time' to ISO string if present
    if "time" in df.columns:
        t = pd.to_datetime(df["time"], errors="coerce", utc=True)
        df["time"] = t.dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    # Ensure requested columns exist and are ordered
    if columns:
        for c in columns:
            if c not in df.columns:
                df[c] = "" if c == "note" else 0.0
        df = df[[c for c in columns if c in df.columns]]

    return df


def export_run_bundle(
    run_id: str,
    artifacts: dict,
    base_output_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Persist run artifacts to disk and package them into a ZIP bundle.

    Returns
    -------
    folder_path : Path
        Directory containing the exported artifacts.
    zip_path : Path
        Path to the generated ZIP archive.
    """

    base_dir = Path(base_output_dir) if base_output_dir else Path("outputs")
    base_dir.mkdir(parents=True, exist_ok=True)
    folder = base_dir / f"eval_{run_id}"
    folder.mkdir(parents=True, exist_ok=True)

    # Bars / price history
    bars_df = _coerce_df(artifacts.get("bars"))
    if not bars_df.empty:
        if "time" not in bars_df.columns:
            bars_df = bars_df.reset_index()
            first_col = bars_df.columns[0]
            bars_df = bars_df.rename(columns={first_col: "time"})
    else:
        bars_df = pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])
    if "time" in bars_df.columns and is_datetime64tz_dtype(bars_df["time"]):
        bars_df["time"] = bars_df["time"].dt.tz_convert(None)
    bars_df.to_csv(folder / "bars.csv", index=False)

    # Signals / orders
    signals_df = _coerce_df(artifacts.get("signals"), columns=["time", "side", "type", "requested_qty", "note"])
    if not signals_df.empty and "time" in signals_df.columns and is_datetime64tz_dtype(signals_df["time"]):
        signals_df["time"] = signals_df["time"].dt.tz_convert(None)
    signals_df.to_csv(folder / "signals.csv", index=False)

    # Trades
    trades_df = _coerce_df(artifacts.get("trades"), columns=["time", "side", "qty", "price", "fees", "invested", "sold", "gain_loss", "note"])
    for col in ["invested", "sold", "gain_loss"]:
        if col not in trades_df.columns:
            trades_df[col] = 0.0
    if "time" in trades_df.columns and is_datetime64tz_dtype(trades_df["time"]):
        trades_df["time"] = trades_df["time"].dt.tz_convert(None)
    trades_df.to_csv(folder / "trades.csv", index=False)

    # Equity curve
    equity_df = _coerce_df(artifacts.get("equity_curve"), columns=["time", "equity", "cash", "pos", "position_value", "price"])
    if "time" in equity_df.columns and is_datetime64tz_dtype(equity_df["time"]):
        equity_df["time"] = equity_df["time"].dt.tz_convert(None)
    equity_df.to_csv(folder / "equity_curve.csv", index=False)

    # Fills (if any)
    fills_df = _coerce_df(artifacts.get("fills"), columns=["time", "side", "qty", "price", "fees", "note"])
    if "time" in fills_df.columns and is_datetime64tz_dtype(fills_df["time"]):
        fills_df["time"] = fills_df["time"].dt.tz_convert(None)
    fills_df.to_csv(folder / "fills.csv", index=False)

    # Metrics & config
    metrics = artifacts.get("metrics", {}) or {}
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    run_config = artifacts.get("config", {}) or {}
    (folder / "config.json").write_text(json.dumps(run_config, indent=2, default=str))

    # Notes / logs
    notes = artifacts.get("notes")
    if notes is None:
        notes_txt = "No additional notes recorded."
    elif isinstance(notes, (list, tuple)):
        notes_txt = "\n".join(str(n) for n in notes)
    else:
        notes_txt = str(notes)
    (folder / "log.txt").write_text(notes_txt)

    readme_lines = [
        "QuantSim Evaluate Trade Bundle",
        "",
        "bars.csv          : Historical OHLCV used for the run.",
        "signals.csv       : Generated signals/orders with reasons.",
        "trades.csv        : Executed trades including invested/sold and realized gain/loss.",
        "equity_curve.csv  : Equity, cash, and position value over time.",
        "fills.csv         : Raw fill reports from the broker (if available).",
        "metrics.json      : Performance metrics for the run.",
        "config.json       : Backtest configuration parameters.",
        "log.txt           : Additional run notes (if any).",
    ]
    (folder / "README.txt").write_text("\n".join(readme_lines))

    zip_path = base_dir / f"eval_run_{run_id}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in folder.iterdir():
            zf.write(file_path, arcname=file_path.name)

    return folder, zip_path
