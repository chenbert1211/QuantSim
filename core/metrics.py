import numpy as np
import pandas as pd


def _nan_safe(val, fallback=0.0):
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return fallback
    except Exception:
        pass
    return float(val)


def _drawdown(equity: pd.Series):
    roll_max = equity.cummax()
    dd = equity / roll_max - 1.0
    max_dd = dd.min() if len(dd) else 0.0
    return _nan_safe(max_dd)


def _sharpe(returns: pd.Series, periods_per_year=252):
    if returns.std(ddof=0) == 0 or len(returns) == 0:
        return 0.0
    ann = (returns.mean() * periods_per_year) / (returns.std(ddof=0) * np.sqrt(periods_per_year))
    return _nan_safe(ann)


def _sortino(returns: pd.Series, periods_per_year=252):
    downside = returns[returns < 0]
    if len(downside) == 0:
        return 0.0
    dr = downside.std(ddof=0)
    if dr == 0:
        return 0.0
    ann = (returns.mean() * periods_per_year) / (dr * np.sqrt(periods_per_year))
    return _nan_safe(ann)


def _profit_factor(trades: pd.DataFrame):
    if trades is None or trades.empty:
        return 0.0
    col = "gain_loss" if "gain_loss" in trades.columns else "pnl" if "pnl" in trades.columns else None
    if col is None:
        return 0.0
    wins = trades.loc[trades[col] > 0, col].sum()
    losses = -trades.loc[trades[col] < 0, col].sum()
    return _nan_safe(wins / losses if losses > 0 else 0.0)


def compute_metrics(logs_df: pd.DataFrame, trades_df: pd.DataFrame):
    metrics = {
        "total_return_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "sharpe": 0.0,
        "sortino": 0.0,
        "win_rate_pct": 0.0,
        "profit_factor": 0.0,
        "num_trades": 0,
        "avg_trade_duration_bars": 0.0,
    }
    if logs_df is None or logs_df.empty:
        return metrics

    equity = logs_df["equity"]
    total_ret = equity.iloc[-1] / equity.iloc[0] - 1.0
    metrics["total_return_pct"] = 100.0 * _nan_safe(total_ret)

    metrics["max_drawdown_pct"] = 100.0 * _drawdown(equity)

    rets = equity.pct_change().dropna()
    metrics["sharpe"] = _sharpe(rets)
    metrics["sortino"] = _sortino(rets)

    if trades_df is not None and not trades_df.empty:
        metrics["num_trades"] = int(len(trades_df))
        wins = 0
        col = "gain_loss" if "gain_loss" in trades_df.columns else "pnl" if "pnl" in trades_df.columns else None
        if col:
            wins = int((trades_df[col] > 0).sum())
        total = max(len(trades_df), 1)
        metrics["win_rate_pct"] = 100.0 * (wins / total)

        if "time" in trades_df.columns:
            ts = pd.to_datetime(trades_df["time"])
            if len(ts) >= 2:
                durations = (ts.diff().dropna()).dt.total_seconds()
                metrics["avg_trade_duration_bars"] = float(durations.mean())

        metrics["profit_factor"] = _profit_factor(trades_df)

    return metrics
