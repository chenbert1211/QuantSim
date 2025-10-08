import pandas as pd
import plotly.graph_objects as go

class Reporter:
    def __init__(self, logs_df: pd.DataFrame, trades: list):
        self.logs = logs_df
        self.trades = pd.DataFrame(trades)

    def plot(self, price_series: pd.Series):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=self.logs["time"], y=self.logs["equity"], name="Equity"))
        fig.add_trace(go.Scatter(x=price_series.index, y=price_series.values, name="Price", yaxis="y2"))
        fig.update_layout(yaxis2=dict(overlaying='y', side='right', title='Price'),
                          yaxis=dict(title='Equity'),
                          title="Equity vs Price")
        return fig

    def to_excel(self, path: str):
        with pd.ExcelWriter(path) as xw:
            self.logs.to_excel(xw, sheet_name="equity", index=False)
            self.trades.to_excel(xw, sheet_name="trades", index=False)
