import pandas as pd

REQUIRED_BAR_COLUMNS = {"open", "high", "low", "close", "volume"}


class BacktestEngine:
    def __init__(self, broker, strategy, qty: float):
        self.broker = broker
        self.strategy = strategy
        self.qty = qty
        self.logs: list[dict] = []
        self.signals: list[dict] = []

    def run(self, bars: pd.DataFrame):
        self._validate_bars(bars)
        cumulative_notional = 0.0
        cumulative_volume = 0.0

        for i in range(len(bars)):
            window = bars.iloc[: i + 1]
            last_row = window.iloc[-1]
            bar = {k: last_row[k] for k in ["open", "high", "low", "close", "volume"]}

            vol = float(last_row.get("volume", 0.0)) if pd.notna(last_row.get("volume", 0.0)) else 0.0
            if vol < 0:
                vol = 0.0
            if vol > 0:
                cumulative_volume += vol
                cumulative_notional += float(last_row["close"]) * vol
            typical_price = (float(last_row["high"]) + float(last_row["low"]) + float(last_row["close"])) / 3.0
            bar["typical_price"] = typical_price
            if cumulative_volume > 0:
                bar["vwap"] = cumulative_notional / cumulative_volume
            else:
                bar["vwap"] = typical_price

            orders = self.strategy.generate_signals(window)
            for o in orders:
                side = o.get("side")
                if not side:
                    continue
                note = o.get("note") or o.get("reason") or ""
                requested_qty = o.get("qty") if "qty" in o else None
                req_qty = 0.0 if side == "flat" else (requested_qty if requested_qty is not None else self.qty)
                entry = {
                    "time": window.index[-1],
                    "side": side,
                    "type": o.get("type", "market"),
                    "requested_qty": req_qty,
                    "note": note,
                }
                self.signals.append(entry)

                if side == "flat":
                    self.broker.flatten(window.index[-1], bar, note=note or "strategy_flatten")
                elif side in ("buy", "sell"):
                    qty = o["qty"] if ("qty" in o and o["qty"] is not None) else self.qty
                    if not qty or qty <= 0:
                        continue
                    self.broker.market(window.index[-1], side, qty, bar, note=note)

            pos = self.broker.position
            px = bar["close"]
            cash = self.broker.cash
            pos_val = pos * px
            equity = cash + pos_val
            self.logs.append({
                "time": window.index[-1],
                "equity": equity,
                "pos": pos,
                "price": px,
                "cash": cash,
                "position_value": pos_val,
            })
        return pd.DataFrame(self.logs)

    @staticmethod
    def _validate_bars(bars: pd.DataFrame) -> None:
        if not isinstance(bars, pd.DataFrame):
            raise TypeError("Bars must be provided as a pandas DataFrame.")
        if bars.empty:
            raise ValueError("Bars DataFrame is empty.")
        missing = REQUIRED_BAR_COLUMNS - set(bars.columns)
        if missing:
            raise ValueError(f"Bars missing required columns: {', '.join(sorted(missing))}")
        if not isinstance(bars.index, pd.DatetimeIndex):
            raise ValueError("Bars index must be a pandas DatetimeIndex.")
        if bars.index.has_duplicates:
            raise ValueError("Bars index contains duplicate timestamps.")
        if not bars.index.is_monotonic_increasing:
            raise ValueError("Bars index must be sorted in ascending order.")
        if bars[list(REQUIRED_BAR_COLUMNS)].isnull().values.any():
            raise ValueError("Bars contain NaNs in required OHLCV columns.")
