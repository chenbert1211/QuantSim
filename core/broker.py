from dataclasses import dataclass, field
from typing import Any, Dict, List

import pandas as pd


@dataclass
class SimBroker:
    cash: float
    fill_model: Any = None
    position: float = 0.0
    trades: List[Dict[str, Any]] = field(default_factory=list)
    fills: List[Dict[str, Any]] = field(default_factory=list)
    position_cost: float = 0.0
    eps_cash: float = 1e-6
    eps_pos: float = 1e-12

    def __post_init__(self):
        self.cash = float(self.cash)
        self.position = float(self.position)
        self.position_cost = float(self.position_cost)
        self.initial_cash = float(self.cash)

    def _log_trade(
        self,
        ts: pd.Timestamp | str,
        side: str,
        qty: float,
        price: float,
        fees: float,
        gain_loss: float = 0.0,
        note: str = "",
    ) -> None:
        """
        Append a trade record capturing execution details, realized P&L, and invested/sold notionals.
        """
        qty = float(qty)
        price = float(price)
        fees = float(fees)
        invested = qty * price + fees if side == "buy" else 0.0
        sold = qty * price - fees if side == "sell" else 0.0
        self.trades.append({
            "time": pd.Timestamp(ts),
            "side": side,
            "qty": qty,
            "price": price,
            "fees": fees,
            "gain_loss": float(gain_loss),
            "invested": invested,
            "sold": sold,
            "note": note,
            "pnl": float(gain_loss),  # backward compatibility for existing consumers
        })

    def _round_cash(self):
        if abs(self.cash) < self.eps_cash:
            self.cash = 0.0
        else:
            self.cash = float(self.cash)

    def _round_pos(self):
        if abs(self.position) < self.eps_pos:
            self.position = 0.0
            self.position_cost = 0.0
        else:
            self.position = float(self.position)
            self.position_cost = float(self.position_cost)

    def _record_fill(self, ts, side: str, qty: float, price: float, fees: float, note: str = ""):
        self.fills.append({
            "time": pd.Timestamp(ts),
            "side": side,
            "qty": float(qty),
            "price": float(price),
            "fees": float(fees),
            "note": note,
        })

    def mark_to_market_equity(self, last_price: float) -> float:
        return float(self.cash + self.position * last_price)

    def invested_value(self, last_price: float) -> float:
        return float(self.position * last_price)

    def adjust_cash(self, ts, delta: float, note: str = "manual_adjustment"):
        self.cash = float(self.cash + delta)
        self._round_cash()
        self._log_trade(ts, side=note, qty=0.0, price=0.0, fees=0.0, gain_loss=0.0, note=note)

    def max_affordable_qty(self, price: float, fee_per_unit: float = 0.0) -> float:
        """Maximum quantity that can be purchased without making cash negative, assuming linear per-unit fees."""
        if price <= 0:
            return 0.0
        denom = price + max(fee_per_unit, 0.0)
        if denom <= 0:
            return 0.0
        qty = self.cash / denom
        return float(max(qty, 0.0))

    def _apply_trade(self, ts, side: str, qty: float, price: float, fees: float, note: str = ""):
        side = side.lower()
        qty = float(qty)
        price = float(price)
        fees = float(fees)
        note = note or ""
        if qty <= 0:
            return None

        gain_loss = 0.0
        if side == "buy":
            cost = qty * price + fees
            self.cash -= cost
            self.position += qty
            self.position_cost += cost
            self._round_cash()
            self._round_pos()
        elif side == "sell":
            position_before = max(self.position, 0.0)
            if position_before <= 0:
                return None
            avg_cost = self.position_cost / position_before if position_before > 0 else 0.0
            proceeds_net = qty * price - fees
            cost_removed = avg_cost * qty
            gain_loss = proceeds_net - cost_removed
            self.cash += proceeds_net
            self.position -= qty
            self.position_cost -= cost_removed
            if self.position_cost < 0 and abs(self.position_cost) < self.eps_cash:
                self.position_cost = 0.0
            self._round_cash()
            self._round_pos()
        else:
            raise ValueError(f"Unsupported side '{side}' for trade application.")

        self._record_fill(ts, side, qty, price, fees, note)
        self._log_trade(ts, side=side, qty=qty, price=price, fees=fees, gain_loss=gain_loss, note=note)
        return {"side": side, "qty": qty, "price": price, "fees": fees, "gain_loss": gain_loss, "note": note}

    def market(self, ts, side: str, req_qty: float, bar: Dict[str, Any], note: str = ""):
        """
        Execute a market order with the fill model. Enforce no-negative-cash on buys by capping filled qty.
        Uses actual filled quantity for position/cash/logging.
        """
        if req_qty <= 0:
            return None

        side = side.lower()
        price_hint = float(bar.get("close", 0.0))

        if side == "buy":
            affordable = self.max_affordable_qty(price_hint)
            if affordable <= 0:
                return None
            req_qty = float(min(req_qty, affordable))
        elif side == "sell":
            if self.position <= 0:
                return None
            req_qty = float(min(req_qty, max(self.position, 0.0)))
            if req_qty <= 0:
                return None

        fill = self.fill_model.execute({"qty": req_qty}, bar, side) if self.fill_model else {
            "price": price_hint,
            "fees": 0.0,
            "qty_filled": req_qty,
        }

        qty = float(fill.get("qty_filled", req_qty))
        if qty <= 0:
            return None
        price = float(fill.get("price", price_hint))
        fees = float(fill.get("fees", 0.0))

        if side == "buy":
            fee_per_unit = fees / qty if qty else 0.0
            cost = qty * price + fees
            if cost > self.cash + self.eps_cash:
                denom = price + max(fee_per_unit, 0.0)
                if denom <= 0:
                    return None
                qty = min(qty, self.cash / denom)
                if qty <= 0:
                    return None
                fees = fee_per_unit * qty

        if side == "sell":
            qty = min(qty, max(self.position, 0.0))
            if qty <= 0:
                return None

        result = self._apply_trade(ts, side, qty, price, fees, note=note)
        return result

    def buy_max(self, ts, price: float, *, fee_per_unit: float = 0.0) -> float:
        """Invest all available cash at the given price (no fill model)."""
        price = float(price)
        fee_per_unit = float(fee_per_unit)
        if not pd.notna(price) or price <= 0:
            return 0.0
        if fee_per_unit < 0:
            fee_per_unit = 0.0
        denom = price + fee_per_unit
        if denom <= 0:
            return 0.0
        qty = self.cash / denom
        if qty <= 0:
            return 0.0
        fees = qty * fee_per_unit
        cost = qty * price + fees
        if cost > self.cash and cost - self.cash > self.eps_cash:
            qty = self.cash / denom
            fees = qty * fee_per_unit
            cost = qty * price + fees
        result = self._apply_trade(ts, "buy", qty, price, fees, note="invest_all")
        return float(result["qty"]) if result else 0.0

    def sell_all(self, ts, price: float, *, fee_per_unit: float = 0.0) -> float:
        """Liquidate entire long position at the given price (no fill model)."""
        price = float(price)
        fee_per_unit = float(fee_per_unit)
        qty = float(max(self.position, 0.0))
        if qty <= 0 or not pd.notna(price) or price <= 0:
            return 0.0
        if fee_per_unit < 0:
            fee_per_unit = 0.0
        fees = qty * fee_per_unit
        result = self._apply_trade(ts, "sell", qty, price, fees, note="sell_all")
        return float(result["qty"]) if result else 0.0

    def flatten(self, ts, bar: Dict[str, Any], note: str = ""):
        if self.position > 0:
            self.market(ts, "sell", self.position, bar, note=note or "flatten_long")
        elif self.position < 0:
            self.market(ts, "buy", abs(self.position), bar, note=note or "flatten_short")
