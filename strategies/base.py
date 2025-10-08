from abc import ABC, abstractmethod
import pandas as pd

class Strategy(ABC):
    """Every strategy exposes `generate_signals` and optional `on_fill`.
    Inputs: a DataFrame of bars and any custom state.
    Output: list of orders: [{"side": "buy"|"sell"|"flat", "qty": float|None, "type": "market"|"limit", "limit_px": float|None}]
    """
    def __init__(self, **params):
        self.params = params
        self.state = {}

    @abstractmethod
    def generate_signals(self, bars: pd.DataFrame) -> list:
        pass

    def on_fill(self, fill_report: dict):
        self.state["last_fill"] = fill_report
