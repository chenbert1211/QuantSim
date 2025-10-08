import pandas as pd

class BacktestEngine:
    def __init__(self, broker, strategy, qty: float):
        self.broker = broker
        self.strategy = strategy
        self.qty = qty
        self.logs = []

    def run(self, bars: pd.DataFrame):
        for i in range(len(bars)):
            window = bars.iloc[: i+1]
            bar = {k: window.iloc[-1][k] for k in ["open","high","low","close","volume"]}
            bar["vwap"] = (window.iloc[-1]["close"] + window.iloc[-1]["open"]) / 2.0
            orders = self.strategy.generate_signals(window)
            for o in orders:
                if o["side"] == "flat":
                    self.broker.flatten(window.index[-1], bar)
                elif o["side"] in ("buy","sell"):
                    qty = o["qty"] if ("qty" in o and o["qty"] is not None) else self.qty
                    if not qty or qty <= 0:
                        continue
                    self.broker.market(window.index[-1], o["side"], qty, bar)
            # Log equity
            pos = self.broker.position
            px = bar["close"]
            equity = self.broker.cash + pos*px
            self.logs.append({"time": window.index[-1], "equity": equity, "pos": pos, "price": px})
        return pd.DataFrame(self.logs)
