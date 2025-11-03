import yaml, pandas as pd, os
from core.data import CCXTCrypto, YahooEquities
from core.fills import FillConfig, FillModel
from core.broker import SimBroker
from core.engine import BacktestEngine
from core.metrics import compute_metrics
from core.reporting import Reporter
from strategies.mean_reversion_bb_rsi import MeanReversionBBRSI
from strategies.support_resistance import SupportResistance

def load_strategy(cfg):
    name = cfg["strategy"]["name"]
    params = cfg["strategy"].get("params", {})
    if name == "zscore_pair":
        from strategies.zscore_pair import ZScoreAdaptive
        return ZScoreAdaptive(**params)
    if name == "mean_reversion_bb_rsi":
        return MeanReversionBBRSI(**params)
    if name == "support_resistance":
        return SupportResistance(**params)
    raise ValueError(f"Unknown strategy '{name}'")

def get_data(cfg):
    symbol = cfg["symbol"]
    tf = cfg["bar"]
    venue = cfg.get("venue", "kraken")
    if venue in ("kraken","binance","coinbase","bitstamp","kucoin","bybit","okx"):
        dp = CCXTCrypto(venue)
    else:
        dp = YahooEquities()
    return dp.ohlcv(symbol, timeframe=tf, start=cfg.get("start"), end=cfg.get("end"))

def ensure_outputs():
    for p in ("outputs/backtests","outputs/live_logs"):
        os.makedirs(p, exist_ok=True)

if __name__ == "__main__":
    cfg = yaml.safe_load(open("config.yaml"))
    ensure_outputs()

    bars = get_data(cfg)
    strat = load_strategy(cfg)

    fm = FillModel(FillConfig(
        commission_bps=cfg["commission_bps"],
        exchange_fee_bps=cfg["exchange_fee_bps"],
        participation=cfg["slippage_model"]["participation"],
        latency_ms=cfg["latency_ms"],
        partial_fills=cfg["partial_fills"]
    ))
    starting_cash = cfg.get("starting_cash", 100_000)
    brk = SimBroker(cash=starting_cash, fill_model=fm)
    eng = BacktestEngine(brk, strat, qty=cfg["qty"])
    logs = eng.run(bars)

    metrics = compute_metrics(logs, pd.DataFrame(brk.trades))
    rep = Reporter(logs, brk.trades)
    if cfg["reporting"]["make_plot"]:
        fig = rep.plot(bars["close"])
        fig.write_html("outputs/backtests/plot.html")
    if cfg["reporting"]["write_excel"]:
        rep.to_excel("outputs/backtests/report.xlsx", extra_sheets={"metrics": metrics})
    if cfg["reporting"]["write_csv"]:
        logs.to_csv("outputs/backtests/equity.csv", index=False)
    print("Backtest done. See outputs/backtests/ for results.")
