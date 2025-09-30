import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.dates import date2num, DateFormatter, MonthLocator

# === Ticker Lists ===
stock_tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
crypto_tickers = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "ADA-USD"]
all_tickers = stock_tickers + crypto_tickers

# === Modular Breakout Plot Function ===
def plot_breakouts(ticker):
    print(f"Processing {ticker}...")
    df = yf.Ticker(ticker).history(period="1y", interval="1d")
    if df.empty or len(df) < 30:
        print(f"Skipping {ticker} — insufficient data.")
        return

    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    df = df.apply(pd.to_numeric, errors='coerce').dropna()
    df.index.name = 'Date'
    df = df.reset_index()
    df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
    dates = date2num(df['Date'])

    # === Indicators ===
    df['H-L'] = df['High'] - df['Low']
    df['ATR'] = df['H-L'].rolling(14).mean()
    df['vol_z'] = (df['Volume'] - df['Volume'].rolling(20).mean()) / df['Volume'].rolling(20).std()
    df['body_pct'] = abs(df['Close'] - df['Open']) / df['H-L'] * 100

    # === Breakout Detection ===
    signals = []
    for i in range(1, len(df)):
        if df['Close'].iloc[i] > df['High'].iloc[i - 1]:
            if i >= 20:
                atr = df['ATR'].iloc[i]
                vol_z = df['vol_z'].iloc[i]
                body = df['body_pct'].iloc[i]
                if atr > 1.5 and vol_z > 1.5 and body > 30:
                    entry_price = df['Close'].iloc[i]
                    stop = entry_price - 1.5 * atr
                    target = entry_price + 2.5 * atr
                    confidence = round((atr + vol_z + body) / 3, 2)
                    signals.append({
                        'idx': i,
                        'date': df['Date'].iloc[i],
                        'price': entry_price,
                        'stop': stop,
                        'target': target,
                        'confidence': confidence
                    })

    # === Plot Candlesticks + Breakouts ===
    fig, ax = plt.subplots(figsize=(14, 7))
    for i in range(len(df)):
        o, h, l, c = df.loc[i, ['Open', 'High', 'Low', 'Close']]
        color = 'green' if c >= o else 'red'
        ax.plot([dates[i], dates[i]], [l, h], color='black', linewidth=1)
        rect = Rectangle((dates[i] - 0.3, min(o, c)), 0.6, abs(c - o), color=color)
        ax.add_patch(rect)

    for signal in signals:
        i = signal['idx']
        ax.scatter(dates[i], signal['price'], color='blue', s=100, marker='^',
                   label='Breakout' if i == signals[0]['idx'] else "")
        ax.text(dates[i], signal['price'] + 2, f"{signal['confidence']}",
                fontsize=8, ha='center', color='blue')

    ax.xaxis.set_major_locator(MonthLocator())
    ax.xaxis.set_major_formatter(DateFormatter('%b %Y'))
    fig.autofmt_xdate()
    ax.set_title(f"{ticker} - 1Y Breakout Detection", fontsize=16)
    ax.set_ylabel("Price")
    ax.set_xlabel("Date")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    plt.show()

# === Run for All Tickers ===
for ticker in all_tickers:
    plot_breakouts(ticker)
