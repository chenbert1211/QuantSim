import pandas as pd
import numpy as np

from .base import Strategy


def _rsi(close: pd.Series, period: int = 14, use_ema: bool = True) -> pd.Series:
    """Relative Strength Index (RSI).
    
    Parameters
    ----------
    close : pd.Series
        Close prices.
    period : int, default 14
        Lookback for RSI.
    use_ema : bool, default True
        If True use EMA smoothing (Wilder-like); if False use SMA.
    """
    delta = close.diff()
    if delta.isna().all():
        return pd.Series(index=close.index, dtype=float)
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    if use_ema:
        # Wilder-style smoothing via EMA with alpha=1/period
        gain = gain.ewm(alpha=1/period, adjust=False).mean()
        loss = loss.ewm(alpha=1/period, adjust=False).mean()
    else:
        gain = gain.rolling(period).mean()
        loss = loss.rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out


class MeanReversionBBRSI(Strategy):
    """Bollinger Bands + RSI mean reversion strategy.
    
    Entry
    -----
    - Long when price *pierces* the lower band AND RSI <= rsi_oversold.
    - Short when price *pierces* the upper band AND RSI >= rsi_overbought.
    (Uses low/high for the most recent bar and supports an optional recent-cross lookback.)

    Exit
    ----
    - Revert to flat when price is within `mid_band_threshold` of the middle band
      OR when RSI is within [rsi_norm_low, rsi_norm_high].
    - Optional stop-loss / take-profit in pct terms relative to entry.
    
    Notes
    -----
    - Handles NaNs early via dropna and guards against non-positive prices.
    - Caches indicators between calls for minor performance wins (per symbol).
    - Tracks a lightweight `position` in `self.state` based on fills, if provided.
    """

    def _ensure_cache(self):
        if "cache" not in self.state:
            self.state["cache"] = {}
        return self.state["cache"]

    def on_fill(self, fill_report: dict):
        """Update lightweight position tracking if the broker supplies it.
        
        Expects optional keys: 'position' (numeric), 'avg_price'.
        Stores under self.state['position'] and self.state['entry_price'].
        """
        super().on_fill(fill_report)
        pos = fill_report.get("position")
        if pos is not None:
            self.state["position"] = pos
        # update entry_price when we flip from flat to a side
        if fill_report.get("filled_qty"):
            if self.state.get("position", 0) != 0:
                self.state["entry_price"] = fill_report.get("avg_price", fill_report.get("price"))

    def generate_signals(self, bars: pd.DataFrame) -> list:
        # Clean and validate
        bars = bars.dropna()
        if len(bars) < 50:
            return []
        if not set(["close", "high", "low"]).issubset(bars.columns):
            # minimal columns
            return []
        close = bars["close"]
        if close.le(0).any():
            return []

        # Parameters
        n = int(self.params.get("bb_window", 20))
        k = float(self.params.get("bb_k", 2.0))
        rsi_p = int(self.params.get("rsi_period", 14))
        rsi_lo = float(self.params.get("rsi_oversold", 30))
        rsi_hi = float(self.params.get("rsi_overbought", 70))
        use_ema = bool(self.params.get("rsi_use_ema", True))

        cross_lookback = int(self.params.get("cross_lookback", 1))  # bars to look back for pierce
        mid_threshold = float(self.params.get("mid_band_threshold", 0.001))  # 0.1%
        rsi_norm_low = float(self.params.get("rsi_norm_low", 45))
        rsi_norm_high = float(self.params.get("rsi_norm_high", 55))

        min_volume = self.params.get("min_volume")  # optional filter
        if min_volume is not None and "volume" in bars:
            if bars["volume"].iloc[-1] < float(min_volume):
                return []

        stop_loss_pct = float(self.params.get("stop_loss_pct", 0.0))
        take_profit_pct = float(self.params.get("take_profit_pct", 0.0))

        # Cache indicators per last length
        cache = self._ensure_cache()
        last_len = cache.get("last_len", -1)
        if last_len != len(bars) or cache.get("n") != n or cache.get("k") != k:
            ma = close.rolling(n).mean()
            sd = close.rolling(n).std(ddof=0)
            upper = ma + k * sd
            lower = ma - k * sd
            cache.update({"ma": ma, "sd": sd, "upper": upper, "lower": lower, "last_len": len(bars), "n": n, "k": k})
        else:
            ma, upper, lower = cache["ma"], cache["upper"], cache["lower"]
        # RSI cache
        if cache.get("rsi_len") != len(bars) or cache.get("rsi_p") != rsi_p or cache.get("use_ema") != use_ema:
            r = _rsi(close, rsi_p, use_ema=use_ema)
            cache.update({"r": r, "rsi_len": len(bars), "rsi_p": rsi_p, "use_ema": use_ema})
        else:
            r = cache["r"]

        # Latest values
        px = close.iloc[-1]
        up = upper.iloc[-1]
        lo = lower.iloc[-1]
        mid = ma.iloc[-1]
        r_now = r.iloc[-1]
        hi_bar = bars["high"].iloc[-1]
        lo_bar = bars["low"].iloc[-1]

        orders = []

        # Optional SL/TP logic based on lightweight position tracking
        position = int(round(self.state.get("position", 0)))
        entry_px = self.state.get("entry_price")
        if position != 0 and entry_px and (stop_loss_pct > 0 or take_profit_pct > 0):
            change = (px - entry_px) / entry_px
            # for short, profit when change negative
            change = change if position > 0 else -change
            if take_profit_pct > 0 and change >= take_profit_pct:
                orders.append({"side": "flat", "qty": 0, "type": "market", "limit_px": None, "note": "take_profit_hit"})
                return orders
            if stop_loss_pct > 0 and change <= -stop_loss_pct:
                orders.append({"side": "flat", "qty": 0, "type": "market", "limit_px": None, "note": "stop_loss_hit"})
                return orders

        # Entry conditions using pierce within recent bars
        long_pierce = False
        short_pierce = False
        # consider last `cross_lookback` bars for pierce using low/high
        if cross_lookback > 1:
            recent_low = bars["low"].iloc[-cross_lookback:].min()
            recent_high = bars["high"].iloc[-cross_lookback:].max()
            long_pierce = (recent_low < lower.iloc[-1]) and (r_now <= rsi_lo)
            short_pierce = (recent_high > upper.iloc[-1]) and (r_now >= rsi_hi)
        else:
            long_pierce = (lo_bar < lo) and (r_now <= rsi_lo)
            short_pierce = (hi_bar > up) and (r_now >= rsi_hi)

        # De-duplicate consecutive same-side orders (simple state)
        last_side = self.state.get("last_side")

        if pd.notna(lo) and pd.notna(r_now) and long_pierce and last_side != "buy":
            orders.append({"side": "buy", "type": "market", "limit_px": None, "note": "lower_band_rsi"})
            self.state["last_side"] = "buy"
        elif pd.notna(up) and pd.notna(r_now) and short_pierce and last_side != "sell":
            orders.append({"side": "sell", "type": "market", "limit_px": None, "note": "upper_band_rsi"})
            self.state["last_side"] = "sell"

        # Exit logic: mid-band reversion or RSI normalization
        if pd.notna(mid) and pd.notna(r_now):
            if abs(px - mid) / max(abs(mid), 1e-12) < mid_threshold or (rsi_norm_low <= r_now <= rsi_norm_high):
                orders.append({"side": "flat", "qty": 0, "type": "market", "limit_px": None, "note": "mid_band_exit"})
                self.state["last_side"] = "flat"

        return orders
