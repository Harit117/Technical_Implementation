import yfinance as yf
import pandas as pd
import numpy as np
import mplfinance as mpf

# === Step 1: Fetch Data ===
def fetch_data(symbol):
    df = yf.Ticker(symbol).history(period="1y", interval="1d")
    df.dropna(inplace=True)
    return df

# === Step 2: Candlestick Pattern Detectors ===
def detect_engulfing(df, wick_ratio=0.5):
    open = df['Open'].values
    close = df['Close'].values
    high = df['High'].values
    low = df['Low'].values

    body = np.abs(close - open)
    direction = np.sign(close - open)

    prev_body = body[:-1]
    prev_dir = direction[:-1]

    engulf = (body[1:] > prev_body) & (direction[1:] != prev_dir)
    wick_ok = ((high[1:] - low[1:]) - body[1:]) < wick_ratio * body[1:]

    bullish = engulf & (direction[1:] > 0) & wick_ok
    bearish = engulf & (direction[1:] < 0) & wick_ok

    bullish_series = pd.Series(False, index=df.index)
    bearish_series = pd.Series(False, index=df.index)
    bullish_series.iloc[1:] = bullish
    bearish_series.iloc[1:] = bearish

    return bullish_series, bearish_series

def detect_hammer_shooting(df):
    open = df['Open']
    close = df['Close']
    high = df['High']
    low = df['Low']
    body = (close - open).abs()
    upper = high - np.maximum(open, close)
    lower = np.minimum(open, close) - low

    hammer = (lower >= 2 * body) & (upper <= 0.3 * body)
    shooting = (upper >= 2 * body) & (lower <= 0.3 * body)

    return hammer.astype(bool), shooting.astype(bool)

def detect_doji(df, alpha=0.15):
    open = df['Open']
    close = df['Close']
    high = df['High']
    low = df['Low']
    body = (close - open).abs()
    range_ = high - low
    doji = body <= alpha * range_
    return doji.astype(bool)

def detect_morning_evening_star(df, tolerance=0.3):
    open = df['Open'].values
    close = df['Close'].values
    body = np.abs(close - open)

    ms = []
    es = []
    for i in range(2, len(df)):
        b1 = body[i-2]
        b2 = body[i-1]
        b3 = body[i]
        d1 = np.sign(close[i-2] - open[i-2])
        d3 = np.sign(close[i] - open[i])

        gap = min(open[i-1], close[i-1]) > max(close[i-2], open[i-2]) or \
              max(open[i-1], close[i-1]) < min(close[i-2], open[i-2])

        if b2 < tolerance * max(b1, b3) and gap:
            if d1 < 0 and d3 > 0:
                ms.append(i)
            elif d1 > 0 and d3 < 0:
                es.append(i)

    ms_series = pd.Series(False, index=df.index)
    es_series = pd.Series(False, index=df.index)
    ms_series.iloc[ms] = True
    es_series.iloc[es] = True

    return ms_series, es_series

# === Step 3: Plot Candlestick Chart with Pattern Markers ===
def plot_patterns(df, symbol):
    bullish_engulf, bearish_engulf = detect_engulfing(df)
    hammer, shooting = detect_hammer_shooting(df)
    doji = detect_doji(df)
    morning_star, evening_star = detect_morning_evening_star(df)

    markers = []

    def add_marker(series, color, marker):
        marker_series = pd.Series(np.nan, index=df.index)
        marker_series[series] = df['Close'][series]
        if not marker_series.dropna().empty:
            markers.append(mpf.make_addplot(marker_series, type='scatter', markersize=50, marker=marker, color=color))

    add_marker(bullish_engulf, 'green', '^')     # Bullish Engulfing
    add_marker(bearish_engulf, 'red', '^')       # Bearish Engulfing
    add_marker(hammer, 'blue', '^')              # Hammer
    add_marker(shooting, 'orange', '^')          # Shooting Star
    add_marker(morning_star, 'purple', '^')      # Morning Star
    add_marker(evening_star, 'brown', '^')       # Evening Star
    add_marker(doji, 'black', '^')               # Doji

    mpf.plot(df, type='candle', style='charles',
             title=f'{symbol} Candlestick Patterns',
             ylabel='Price', addplot=markers, volume=False)

# === Run for All Tickers ===
if __name__ == "__main__":
    stock_tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
    crypto_tickers = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "ADA-USD"]
    all_tickers = stock_tickers + crypto_tickers

    for symbol in all_tickers:
        print(f"\n=== Plotting {symbol} ===")
        df = fetch_data(symbol)
        plot_patterns(df, symbol)
