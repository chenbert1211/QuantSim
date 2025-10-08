from dataclasses import dataclass

@dataclass
class FillConfig:
    commission_bps: float
    exchange_fee_bps: float
    participation: float  # fraction of bar volume we consume (simplified impact)
    latency_ms: int
    partial_fills: bool

class FillModel:
    def __init__(self, cfg: FillConfig):
        self.cfg = cfg

    def execute(self, order: dict, bar: dict, side: str):
        # bar: {open, high, low, close, volume, vwap, spread_bps}
        px_ref = bar.get("vwap", bar["close"])  # more realistic than last
        spread_bps = bar.get("spread_bps", 3.0)
        slip_bps = (self.cfg.participation * 100.0) + spread_bps/2.0
        mult = 1.0 + (slip_bps / 10_000.0) * (1 if side == "buy" else -1)
        fill_px = px_ref * mult
        fees = fill_px * (self.cfg.commission_bps + self.cfg.exchange_fee_bps) / 10_000.0
        return {"price": fill_px, "fees": fees, "qty_filled": order.get("qty"), "latency_ms": self.cfg.latency_ms}
