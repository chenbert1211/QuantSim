class SimBroker:
    def __init__(self, fill_model, cash: float = 10_000):
        self.fm = fill_model
        self.initial_cash = float(cash)
        self.cash = float(cash)
        self.position = 0.0
        self.avg_px = 0.0
        self.trades = []  # list of {time, side, qty, price, fees, pnl}

    def _update_position(self, side: str, qty: float, px: float, fees: float):
        if side == "buy":
            total_cost = px*qty + fees
            new_qty = self.position + qty
            self.avg_px = (self.avg_px*self.position + px*qty) / max(new_qty, 1e-12)
            self.position = new_qty
            self.cash -= total_cost
        elif side == "sell":
            proceeds = px*qty - fees
            self.position -= qty
            self.cash += proceeds
            if self.position <= 1e-12:
                self.avg_px = 0.0

    def market(self, ts, side: str, qty: float, bar: dict):
        fill = self.fm.execute({"qty": qty}, bar, side)
        px = fill["price"]
        fees = fill["fees"]
        equity_before = self.cash + self.position * px
        self._update_position(side, qty, fill["price"], fill["fees"])
        equity_after = self.cash + self.position * px
        pnl = equity_after - equity_before
        self.trades.append({
            "time": ts,
            "side": side,
            "qty": qty,
            "price": px,
            "fees": fees,
            "pnl": pnl,
        })
        return fill

    def flatten(self, ts, bar: dict):
        if self.position > 0:
            self.market(ts, "sell", self.position, bar)
        elif self.position < 0:
            self.market(ts, "buy", -self.position, bar)
