import numpy as np
import pandas as pd
from .base import Strategy

class ZScoreAdaptive(Strategy):
    def _adaptive_window(self, vol: pd.Series, wmin: int, wmax: int) -> int:
        # Map recent realized vol to a window length (lower vol → longer window)
        if len(vol) < 120:
            return wmin
        v = vol.iloc[-1]
        m = vol.rolling(100, min_periods=20).mean().iloc[-1]
        s = vol.rolling(100, min_periods=20).std().iloc[-1]
        if s == 0 or pd.isna(s) or pd.isna(m): 
            return wmin
        vnorm = np.clip((v - m) / s, -2, 2)
        frac = (vnorm + 2) / 4  # 0..1
        return int(wmin + (1 - frac) * (wmax - wmin))

    def generate_signals(self, bars: pd.DataFrame) -> list:
        close = bars["close"]
        vol = close.pct_change().rolling(20).std().bfill()
        w = self._adaptive_window(vol, self.params.get("lookback_min", 50), self.params.get("lookback_max", 300))
        mu = close.rolling(w).mean()
        sd = close.rolling(w).std().replace(0, np.nan).bfill()
        z = (close - mu) / sd
        entry_z = self.params.get("entry_z", 1.5)
        exit_z  = self.params.get("exit_z", 0.2)
        stop_z  = self.params.get("stop_z", 3.5)

        orders = []
        if len(close) < w + 5:
            return orders

        z_now = z.iloc[-1]
        if pd.isna(z_now):
            return orders

        if z_now < -entry_z:
            orders.append({"side": "buy", "qty": None, "type": "market", "limit_px": None, "note": "zscore_long"})
        elif z_now > entry_z:
            orders.append({"side": "sell", "qty": None, "type": "market", "limit_px": None, "note": "zscore_short"})
        elif abs(z_now) < exit_z:
            orders.append({"side": "flat", "qty": 0, "type": "market", "limit_px": None, "note": "zscore_exit"})
        if abs(z_now) > stop_z:
            orders.append({"side": "flat", "qty": 0, "type": "market", "limit_px": None, "note": "zscore_stop"})
        return orders
