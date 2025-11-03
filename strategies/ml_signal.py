"""
Supervised machine learning strategy that learns a directional signal from
historical bars and emits orders based on class probabilities.

The strategy supports RandomForest and LogisticRegression classifiers and
optionally a Gaussian HMM regime detector (if `hmmlearn` is installed).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .base import Strategy

try:
    from hmmlearn.hmm import GaussianHMM  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    GaussianHMM = None  # type: ignore


DEFAULT_FEATURES: List[str] = [
    "rsi_14",
    "sma_20",
    "sma_50",
    "bb_pos_20_2",
    "zscore_lookback_60",
    "atr_14",
    "ret_1",
    "vol_20",
]


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Exponential-smoothed RSI scaled to [0, 1]."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi / 100.0


def _bollinger_position(close: pd.Series, window: int = 20, k: float = 2.0) -> pd.Series:
    """Bollinger %b scaled to [0, 1]."""
    ma = close.rolling(window).mean()
    std = close.rolling(window).std(ddof=0)
    upper = ma + k * std
    lower = ma - k * std
    width = upper - lower
    pct = (close - lower) / width.replace(0, np.nan)
    return pct


def _rolling_zscore(close: pd.Series, lookback: int) -> pd.Series:
    mean = close.rolling(lookback).mean()
    std = close.rolling(lookback).std(ddof=0)
    return (close - mean) / std.replace(0, np.nan)


def _atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()


class MLSignalStrategy(Strategy):
    """
    Learn a probabilistic directional signal with scikit-learn and trade based on
    configurable probability thresholds.
    """

    def __init__(self, **params):
        super().__init__(**params)
        self.target_horizon: int = int(params.get("target_horizon", 1))
        self.features: List[str] = list(params.get("features", DEFAULT_FEATURES))
        self.model_choice: str = str(params.get("model", "random_forest")).lower()
        if self.model_choice in {"rf", "randomforest"}:
            self.model_choice = "random_forest"
        if self.model_choice in {"logistic_regression"}:
            self.model_choice = "logreg"
        if self.model_choice not in {"random_forest", "logreg"}:
            self.model_choice = "random_forest"

        self.rf_n_estimators: int = int(params.get("rf_n_estimators", 200))
        self.rf_max_depth: Optional[int] = params.get("rf_max_depth")
        self.rf_min_samples_leaf: int = int(params.get("rf_min_samples_leaf", 1))

        self.train_window: int = int(params.get("train_window_bars", 5000))
        self.retrain_interval: int = int(params.get("retrain_interval_bars", 250))
        self.min_train_samples: int = int(params.get("min_train_samples", 200))
        self.neutral_band: float = float(params.get("target_neutral_threshold", 0.0005))

        self.threshold_long: float = float(params.get("threshold_long", 0.55))
        self.threshold_short: float = float(params.get("threshold_short", 0.45))
        self.max_holding_bars: int = int(params.get("max_holding_bars", 200))

        self.risk_cap_fraction: float = float(params.get("risk_cap_fraction", 0.1))
        self.starting_cash: float = float(params.get("starting_cash", 100_000.0))
        self.min_qty: float = float(params.get("min_qty", 0.0))
        self.max_qty: Optional[float] = params.get("max_qty")
        self.allow_short: bool = bool(params.get("allow_short", False))

        self.random_state: int = int(params.get("random_state", 7))
        self.class_weight: Optional[str] = params.get("class_weight", "balanced")

        self.use_hmm: bool = bool(params.get("use_hmm", False)) and GaussianHMM is not None
        self.hmm_states: int = int(params.get("hmm_states", 2))
        self.hmm_min_samples: int = int(params.get("hmm_min_samples", 500))
        self.regime_threshold_overrides = params.get("regime_threshold_overrides", {})

        self.model: Optional[RandomForestClassifier | LogisticRegression] = None
        self.scaler: Optional[StandardScaler] = None
        self.hmm_model: Optional[GaussianHMM] = None  # type: ignore
        self.hmm_feature_cols: Sequence[str] = ("ret_1", "vol_20")
        self.active_features: List[str] = []

        self.state.setdefault("virtual_cash", self.starting_cash)
        self.state.setdefault("position_qty", 0.0)
        self.state.setdefault("position_side", "flat")
        self.state.setdefault("bars_in_position", 0)
        self.state.setdefault("last_processed_len", 0)
        self.state.setdefault("regime", None)
        self.state.setdefault("entry_price", None)
        self.state.setdefault("last_train_len", 0)

    def generate_signals(self, bars: pd.DataFrame) -> List[Dict[str, Optional[float]]]:
        if bars is None or bars.empty:
            return []
        if "close" not in bars:
            return []

        bars = bars.sort_index()
        close = bars["close"].astype(float)
        if not np.isfinite(close.iloc[-1]) or close.iloc[-1] <= 0:
            return []

        features = self._build_feature_frame(bars)
        if features is None or features.empty:
            return []

        self._update_position_age(len(bars))

        if self._should_train(len(features)):
            self._train_model(features)

        if self.model is None or not self.active_features:
            self.state["last_processed_len"] = len(bars)
            return []

        latest_features = features.iloc[-1]
        if latest_features[self.active_features].isna().any():
            self.state["last_processed_len"] = len(bars)
            return []

        self._update_regime(features)

        proba = self._predict_proba(latest_features)
        if not proba:
            self.state["last_processed_len"] = len(bars)
            return []
        self.state["last_proba"] = proba

        orders = self._derive_orders(proba, price=float(close.iloc[-1]))
        self.state["last_processed_len"] = len(bars)
        return orders

    def _build_feature_frame(self, bars: pd.DataFrame) -> pd.DataFrame:
        bars = bars.sort_index()
        close = bars["close"].astype(float)
        high = bars.get("high", close)
        low = bars.get("low", close)

        feat = pd.DataFrame(index=bars.index)
        returns = close.pct_change()
        feat["ret_1"] = returns
        feat["ret_5"] = close.pct_change(periods=5)
        feat["vol_20"] = returns.rolling(20).std(ddof=0)
        feat["sma_20"] = close / close.rolling(20).mean() - 1.0
        feat["sma_50"] = close / close.rolling(50).mean() - 1.0
        feat["rsi_14"] = _rsi(close, 14)
        feat["bb_pos_20_2"] = _bollinger_position(close, 20, 2.0)
        feat["zscore_lookback_60"] = _rolling_zscore(close, 60)
        feat["atr_14"] = _atr(high, low, close, 14) / close.replace(0, np.nan)
        feat["atr_14"] = feat["atr_14"].clip(lower=0)
        feat["momentum_10"] = close / close.shift(10) - 1.0
        feat["momentum_20"] = close / close.shift(20) - 1.0
        feat["volume_change"] = bars.get("volume", pd.Series(index=bars.index)).pct_change()

        future_close = close.shift(-self.target_horizon)
        future_return = (future_close / close) - 1.0
        target = pd.Series(np.nan, index=bars.index, dtype=float)
        mask = future_return.notna()
        up_mask = mask & (future_return > self.neutral_band)
        down_mask = mask & (future_return < -self.neutral_band)
        neutral_mask = mask & ~(up_mask | down_mask)
        target.loc[up_mask] = 1
        target.loc[down_mask] = -1
        target.loc[neutral_mask] = 0
        feat["target"] = target
        feat["future_return"] = future_return
        return feat

    def _should_train(self, current_len: int) -> bool:
        last_trained_len = int(self.state.get("last_train_len", 0))
        if self.model is None:
            return True
        if self.retrain_interval <= 0:
            return False
        return current_len - last_trained_len >= self.retrain_interval

    def _train_model(self, features: pd.DataFrame) -> None:
        selected = [f for f in self.features if f in features.columns]
        if not selected:
            return

        frame = features[selected + ["target"]].dropna()
        if frame.empty:
            return
        frame = frame.iloc[-self.train_window :]
        if len(frame) < self.min_train_samples:
            if self.model is None:
                return
            # keep existing model if already trained
            self.state["last_train_len"] = len(features)
            return

        X = frame[selected]
        y = frame["target"].astype(int)
        unique = np.unique(y.values)
        if len(unique) < 2:
            if self.model is None:
                return
            self.state["last_train_len"] = len(features)
            return

        if self.model_choice == "random_forest":
            model = RandomForestClassifier(
                n_estimators=self.rf_n_estimators,
                max_depth=self.rf_max_depth,
                min_samples_leaf=self.rf_min_samples_leaf,
                class_weight=self.class_weight,
                random_state=self.random_state,
            )
            model.fit(X.values, y.values)
            self.scaler = None
        else:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X.values)
            model = LogisticRegression(
                max_iter=1000,
                class_weight=self.class_weight,
                multi_class="auto",
                solver="lbfgs",
                random_state=self.random_state,
            )
            model.fit(X_scaled, y.values)
            self.scaler = scaler

        self.model = model
        self.active_features = selected
        self.state["last_train_len"] = len(features)

        if self.use_hmm:
            self._fit_hmm(features)

    def _fit_hmm(self, features: pd.DataFrame) -> None:
        if not self.use_hmm or GaussianHMM is None:
            return
        columns = [c for c in self.hmm_feature_cols if c in features.columns]
        if len(columns) < len(self.hmm_feature_cols):
            return
        data = features[columns].dropna()
        data = data.iloc[-max(self.hmm_min_samples, self.train_window // 2) :]
        if len(data) < self.hmm_states * 10:
            return
        try:
            model = GaussianHMM(
                n_components=self.hmm_states,
                covariance_type="diag",
                n_iter=200,
                random_state=self.random_state,
            )
            model.fit(data.values)
            states = model.predict(data.values)
        except Exception:
            return
        self.hmm_model = model
        self.hmm_feature_cols = columns
        self.state["regime"] = int(states[-1])

    def _update_regime(self, features: pd.DataFrame) -> None:
        if not self.use_hmm or self.hmm_model is None:
            return
        columns = [c for c in self.hmm_feature_cols if c in features.columns]
        if len(columns) != len(self.hmm_feature_cols):
            return
        latest = features[columns].iloc[-1]
        if latest.isna().any():
            return
        try:
            state = int(self.hmm_model.predict(latest.values.reshape(-1, len(columns)))[-1])  # type: ignore[arg-type]
        except Exception:
            return
        self.state["regime"] = state

    def _predict_proba(self, latest_features: pd.Series) -> Dict[int, float]:
        if self.model is None or not self.active_features:
            return {}
        X = latest_features[self.active_features].values.reshape(1, -1)
        if self.model_choice == "logreg" and self.scaler is not None:
            X = self.scaler.transform(X)
        try:
            probs = self.model.predict_proba(X)[0]
        except Exception:
            return {}
        classes = getattr(self.model, "classes_", [])
        return {int(c): float(p) for c, p in zip(classes, probs)}

    def _derive_orders(self, proba: Dict[int, float], price: float) -> List[Dict[str, Optional[float]]]:
        orders: List[Dict[str, Optional[float]]] = []
        long_threshold, short_threshold = self._current_thresholds()

        proba_up = proba.get(1, 0.0)
        proba_down = proba.get(-1, 1.0 - proba_up - proba.get(0, 0.0))

        position_qty = float(self.state.get("position_qty", 0.0))
        position_side = self.state.get("position_side", "flat")
        bars_in_pos = int(self.state.get("bars_in_position", 0))

        if (
            position_qty != 0
            and self.max_holding_bars > 0
            and bars_in_pos >= self.max_holding_bars
        ):
            orders.append(self._make_flat_order())
            self._apply_flatten(price)
            return orders

        if position_qty == 0 and proba_up >= long_threshold:
            qty = self._position_size(price)
            if qty > 0:
                orders.append(self._make_buy_order(qty))
                self._apply_buy(price, qty)
        elif position_qty > 0 and proba_up <= short_threshold:
            orders.append(self._make_flat_order())
            self._apply_flatten(price)
        elif self.allow_short and position_qty == 0 and proba_up <= short_threshold:
            qty = self._position_size(price)
            if qty > 0:
                orders.append(self._make_sell_order(qty))
                self._apply_short(price, qty)
        elif self.allow_short and position_side == "short" and proba_up >= long_threshold:
            orders.append(self._make_flat_order())
            self._apply_flatten(price)

        return orders

    def _position_size(self, price: float) -> float:
        if price <= 0 or self.risk_cap_fraction <= 0:
            return 0.0
        cash = float(self.state.get("virtual_cash", self.starting_cash))
        notional_cap = cash * self.risk_cap_fraction
        qty = notional_cap / price
        if self.max_qty is not None:
            qty = min(qty, float(self.max_qty))
        qty = max(qty, 0.0)
        if self.min_qty > 0:
            qty = max(qty, self.min_qty)
        return float(qty)

    def _make_buy_order(self, qty: float) -> Dict[str, Optional[float]]:
        return {"side": "buy", "qty": float(qty), "type": "market", "limit_px": None}

    def _make_sell_order(self, qty: float) -> Dict[str, Optional[float]]:
        return {"side": "sell", "qty": float(qty), "type": "market", "limit_px": None}

    def _make_flat_order(self) -> Dict[str, Optional[float]]:
        return {"side": "flat", "qty": 0.0, "type": "market", "limit_px": None}

    def _apply_buy(self, price: float, qty: float) -> None:
        cash = float(self.state.get("virtual_cash", self.starting_cash))
        cost = qty * price
        self.state["virtual_cash"] = max(cash - cost, 0.0)
        self.state["position_qty"] = float(qty)
        self.state["position_side"] = "long"
        self.state["entry_price"] = float(price)
        self.state["bars_in_position"] = 0

    def _apply_short(self, price: float, qty: float) -> None:
        # Basic short bookkeeping; downstream broker must support shorting.
        cash = float(self.state.get("virtual_cash", self.starting_cash))
        proceeds = qty * price
        self.state["virtual_cash"] = cash + proceeds
        self.state["position_qty"] = -float(qty)
        self.state["position_side"] = "short"
        self.state["entry_price"] = float(price)
        self.state["bars_in_position"] = 0

    def _apply_flatten(self, price: float) -> None:
        qty = float(self.state.get("position_qty", 0.0))
        if qty == 0:
            self.state["position_side"] = "flat"
            self.state["entry_price"] = None
            self.state["bars_in_position"] = 0
            return
        entry_price = float(self.state.get("entry_price", price))
        cash = float(self.state.get("virtual_cash", self.starting_cash))

        if qty > 0:
            proceeds = qty * price
            self.state["virtual_cash"] = cash + proceeds
        else:
            # covering a short
            proceeds = abs(qty) * price
            self.state["virtual_cash"] = max(cash - proceeds, 0.0)

        self.state["position_qty"] = 0.0
        self.state["position_side"] = "flat"
        self.state["entry_price"] = None
        self.state["bars_in_position"] = 0
        self.state["last_exit_pnl"] = (price - entry_price) * qty

    def _update_position_age(self, current_len: int) -> None:
        last_len = int(self.state.get("last_processed_len", 0))
        delta = max(current_len - last_len, 0)
        if float(self.state.get("position_qty", 0.0)) != 0 and delta > 0:
            self.state["bars_in_position"] = int(self.state.get("bars_in_position", 0)) + delta
        elif float(self.state.get("position_qty", 0.0)) == 0:
            self.state["bars_in_position"] = 0

    def _current_thresholds(self) -> Tuple[float, float]:
        long_thr = self.threshold_long
        short_thr = self.threshold_short
        overrides = self.regime_threshold_overrides or {}
        regime = self.state.get("regime")
        if regime is not None:
            override = overrides.get(regime) or overrides.get(str(regime))
            if isinstance(override, dict):
                long_thr = float(override.get("long", long_thr))
                short_thr = float(override.get("short", short_thr))
        return long_thr, short_thr
