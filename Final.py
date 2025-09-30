import pandas as pd
import backtrader as bt
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load and clean DMART data
df = pd.read_csv("dmart_5y_daily.csv", skiprows=2)
df.columns = ["Date", "Close", "High", "Low", "Open", "Volume"]
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df.dropna(subset=["Date"], inplace=True)

# Step 2: Filter to start 1 year later
start_date = df["Date"].min() + pd.DateOffset(years=1)
df = df[df["Date"] >= start_date]

# Step 3: Format for Backtrader
bt_df = df[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
bt_df.rename(columns={"Date": "datetime"}, inplace=True)

# Step 4: Define Backtrader Strategy (Engulfing + Doji)
class CandlestickStrategy(bt.Strategy):
    params = dict(
        atr_period=14,
        swing_window=3,
        cluster_tol=0.0095,
        max_hold=15
    )

    def __init__(self):
        self.atr = bt.indicators.ATR(period=self.p.atr_period)
        self.order = None
        self.entry_bar = None
        self.sl = None
        self.tp = None
        self.key_levels = []

    def detect_swings(self):
        swing_highs, swing_lows = [], []
        for i in range(self.p.swing_window, len(self.data.close) - self.p.swing_window):
            high = self.data.high[i]
            low = self.data.low[i]
            close = self.data.close[i]
            if all(high > self.data.high[i - j] and high > self.data.high[i + j] for j in range(1, self.p.swing_window + 1)):
                swing_highs.append((i, close))
            if all(low < self.data.low[i - j] and low < self.data.low[i + j] for j in range(1, self.p.swing_window + 1)):
                swing_lows.append((i, close))
        return swing_highs + swing_lows

    def cluster_levels(self, swings):
        clusters = []
        for idx, price in swings:
            matched = False
            for cluster in clusters:
                if abs(price - cluster["avg"]) / cluster["avg"] < self.p.cluster_tol:
                    cluster["indices"].append(idx)
                    cluster["prices"].append(price)
                    cluster["avg"] = np.mean(cluster["prices"])
                    matched = True
                    break
            if not matched:
                clusters.append({"indices": [idx], "prices": [price], "avg": price})
        return [c["avg"] for c in clusters if len(c["indices"]) >= 1]

    def is_near_key_level(self):
        return any(abs(self.data.close[0] - level) / level < self.p.cluster_tol for level in self.key_levels)

    def is_doji(self):
        body = abs(self.data.close[0] - self.data.open[0])
        range_ = self.data.high[0] - self.data.low[0]
        return range_ > 0 and body / range_ < 0.1

    def is_engulfing(self, direction):
        prev = self.data.close[-1] - self.data.open[-1]
        curr = self.data.close[0] - self.data.open[0]
        if direction == 'bull':
            return prev < 0 and curr > 0 and self.data.close[0] > self.data.open[-1] and self.data.open[0] < self.data.close[-1]
        if direction == 'bear':
            return prev > 0 and curr < 0 and self.data.close[0] < self.data.open[-1] and self.data.open[0] > self.data.close[-1]
        return False

    def next(self):
        if len(self.data) < 30:
            return

        if not self.key_levels:
            swings = self.detect_swings()
            self.key_levels = self.cluster_levels(swings)

        if self.order:
            if len(self) - self.entry_bar >= self.p.max_hold:
                self.close()
                self.order = None
            return

        atr = self.atr[0]
        price = self.data.close[0]

        # === Buy Signal ===
        if self.is_engulfing('bull') and self.data.close[-1] < self.data.close[-2]:
            self.order = self.buy(size=1)
        elif self.is_doji() and self.is_near_key_level() and self.data.close[-1] < self.data.close[-2]:
            self.order = self.buy(size=1)

        # === Sell Signal ===
        elif self.is_engulfing('bear') and self.data.close[-1] > self.data.close[-2]:
            self.order = self.sell(size=1)
        elif self.is_doji() and self.is_near_key_level() and self.data.close[-1] > self.data.close[-2]:
            self.order = self.sell(size=1)

        # === SL/TP Setup ===
        if self.order:
            self.entry_bar = len(self)
            self.sl = price - 8 * atr if self.order.size > 0 else price + 8 * atr
            self.tp = price + 2.66 * atr if self.order.size > 0 else price - 2.66 * atr

        # === Exit Logic ===
        if self.position:
            if self.position.size > 0 and (price <= self.sl or price >= self.tp):
                self.close()
                self.order = None
            elif self.position.size < 0 and (price >= self.sl or price <= self.tp):
                self.close()
                self.order = None

    def notify_order(self, order):
        if order.status in [order.Completed]:
            print(f"{order.getordername()} executed at {order.executed.price}")
        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            print("Order failed")

    def notify_trade(self, trade):
        if trade.isclosed:
            print(f"Trade PnL: ₹{trade.pnl:.2f}")

# Step 5: Set up Backtrader engine
data = bt.feeds.PandasData(
    dataname=bt_df,
    datetime="datetime",
    open="Open",
    high="High",
    low="Low",
    close="Close",
    volume="Volume"
)

cerebro = bt.Cerebro()
cerebro.addstrategy(CandlestickStrategy)
cerebro.adddata(data)
cerebro.broker.setcash(10000.0)

# Step 6: Run backtest and calculate return
print(f"Starting Portfolio Value: ₹{cerebro.broker.getvalue():.2f}")
cerebro.run()
final_value = cerebro.broker.getvalue()
print(f"Final Portfolio Value: ₹{final_value:.2f}")
percent_return = ((final_value - 10000) / 10000) * 100
print(f"Total Percent Return: {percent_return:.2f}%")

# Step 7: Plot results
cerebro.plot(style='candlestick')


