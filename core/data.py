import pandas as pd
import ccxt
import yfinance as yf
from typing import Optional

class DataProvider:
    def ohlcv(self, symbol: str, timeframe: str, start: Optional[str]=None, end: Optional[str]=None) -> pd.DataFrame:
        raise NotImplementedError

class CCXTCrypto(DataProvider):
    def __init__(self, exchange: str = "kraken"):
        # create exchange instance without API keys for public OHLCV
        if not hasattr(ccxt, exchange):
            raise ValueError(f"Unknown exchange '{exchange}' for CCXT")
        self.ex = getattr(ccxt, exchange)()

    def ohlcv(self, symbol, timeframe="1m", start=None, end=None):
        tf_map = {"1m":"1m","5m":"5m","1h":"1h","d":"1d"}
        tf = tf_map.get(timeframe, "1m")
        rows = self.ex.fetch_ohlcv(symbol, timeframe=tf)
        df = pd.DataFrame(rows, columns=["ts","open","high","low","close","volume"]).set_index("ts")
        df.index = pd.to_datetime(df.index, unit="ms")
        return df

class YahooEquities(DataProvider):
    def ohlcv(self, symbol, timeframe="1d", start=None, end=None):
        # yfinance intervals: 1m,2m,5m,15m,30m,60m,90m,1h,1d,5d,1wk,1mo,3mo
        interval = timeframe if timeframe in ("1m","2m","5m","15m","30m","60m","90m","1h","1d","5d","1wk","1mo","3mo") else "1d"
        df = yf.download(symbol, start=start, end=end, interval=interval, progress=False)
        if df.empty:
            raise ValueError(f"yfinance returned no data for {symbol} {interval}")
        # yfinance uses multi-index when auto-adjusted; standardize
        df = df.rename(columns={"Open":"open","High":"high","Low":"low","Close":"close","Volume":"volume"})
        if "open" not in df.columns:
            # sometimes yf gives lower-case already
            df = df.rename(columns={c.lower():c.lower() for c in df.columns})
        cols = ["open","high","low","close","volume"]
        return df[cols].copy()
