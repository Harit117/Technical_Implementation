import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

# === Step 1: Define tickers ===
stock_tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
crypto_tickers = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "ADA-USD"]
all_tickers = stock_tickers + crypto_tickers

# === Step 2: Swing detection and clustering logic ===
def detect_swings(highs, lows, closes, window=3):
    swing_highs = []
    swing_lows = []
    for i in range(window, len(closes) - window):
        if all(highs[i] > highs[i - j] and highs[i] > highs[i + j] for j in range(1, window + 1)):
            swing_highs.append((i, closes[i]))
        if all(lows[i] < lows[i - j] and lows[i] < lows[i + j] for j in range(1, window + 1)):
            swing_lows.append((i, closes[i]))
    return swing_highs, swing_lows

def cluster_swings(swings, tolerance=0.0095):
    clusters = []
    for idx, price in swings:
        matched = False
        for cluster in clusters:
            if abs(price - cluster["avg"]) / cluster["avg"] < tolerance:
                cluster["indices"].append(idx)
                cluster["prices"].append(price)
                cluster["avg"] = np.mean(cluster["prices"])
                matched = True
                break
        if not matched:
            clusters.append({"indices": [idx], "prices": [price], "avg": price})
    return clusters

def draw_segments(dates, clusters, color, min_cluster_size=1, segment_width=10):
    for cluster in clusters:
        if len(cluster["indices"]) >= min_cluster_size:
            for idx in cluster["indices"]:
                start = max(0, idx - segment_width)
                end = min(len(dates) - 1, idx + segment_width)
                plt.plot(dates[start:end], [cluster["avg"]] * (end - start), color=color, linewidth=1.5)

# === Step 3: Loop through tickers and plot ===
for ticker in all_tickers:
    data = yf.download(ticker, period="1y", interval="1d", auto_adjust=False)
    if data.empty:
        print(f"Skipping {ticker} due to missing data.")
        continue

    data = data.dropna()
    dates = data.index.to_numpy()
    highs = data["High"].to_numpy()
    lows = data["Low"].to_numpy()
    closes = data["Close"].to_numpy()

    swing_highs, swing_lows = detect_swings(highs, lows, closes)
    high_clusters = cluster_swings(swing_highs)
    low_clusters = cluster_swings(swing_lows)

    plt.figure(figsize=(14, 6))
    plt.plot(dates, closes, label=f"{ticker} Close Price", color="blue")
    draw_segments(dates, high_clusters, color="red", min_cluster_size=1)
    draw_segments(dates, low_clusters, color="green", min_cluster_size=1)

    plt.title(f"{ticker} Price with Swing Zone Segments")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
