import pandas as pd
import numpy as np

from .base import Strategy


class SupportResistance(Strategy):
    """
    Support/Resistance via rolling highs/lows.
    - Breakout entries: buy on resistance break, sell on support break (with small buffer).
    - Optional mean-revert exit to mid-range.
    - Simple stop if price exceeds outer guardrails by multiple of range.
    """

    def generate_signals(self, bars: pd.DataFrame) -> list:
        if len(bars) < 60:
            return []
        high = bars["high"]
        low = bars["low"]
        close = bars["close"]

        lb = int(self.params.get("window", 50))
        buffer_bps = float(self.params.get("buffer_bps", 5.0))
        use_mr_exit = bool(self.params.get("mean_revert_exit", True))
        stop_mult = float(self.params.get("stop_mult", 1.5))

        res = high.rolling(lb).max().shift(1)
        sup = low.rolling(lb).min().shift(1)
        res_now, sup_now = res.iloc[-1], sup.iloc[-1]
        if np.isnan(res_now) or np.isnan(sup_now):
            return []

        px = close.iloc[-1]
        buf = buffer_bps / 10_000.0
        orders = []

        if px > res_now * (1 + buf):
            orders.append({"side": "buy", "type": "market", "limit_px": None, "note": "resistance_breakout"})
        elif px < sup_now * (1 - buf):
            orders.append({"side": "sell", "type": "market", "limit_px": None, "note": "support_breakdown"})

        if use_mr_exit:
            mid = (res_now + sup_now) / 2.0
            if abs(px - mid) / max(mid, 1e-12) < 0.001:
                orders.append({"side": "flat", "qty": 0, "type": "market", "limit_px": None, "note": "mean_revert_exit"})

        rng = (res_now - sup_now)
        if rng > 0:
            if px < sup_now - stop_mult * rng or px > res_now + stop_mult * rng:
                orders.append({"side": "flat", "qty": 0, "type": "market", "limit_px": None, "note": "range_stop"})

        return orders
