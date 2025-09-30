import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# === Step 1: Fetch Data Using Ticker().history() ===
def fetch_data(symbol):
    df = yf.Ticker(symbol).history(period="1y", interval="1d")
    df.dropna(inplace=True)
    return df

# === Step 2: Double Top/Bottom Detection (Consecutive Only) ===
def detect_double_top_bottom(series, tolerance=0.03, top_max_gap=10, bottom_min_gap=5, bottom_max_gap=15):
    peaks, troughs = [], []
    used_peak_indices = set()
    used_trough_indices = set()
    arr = series.values

    for i in range(1, len(arr) - 1):
        if arr[i] > arr[i - 1] and arr[i] > arr[i + 1]:
            peaks.append((i, arr[i]))
        elif arr[i] < arr[i - 1] and arr[i] < arr[i + 1]:
            troughs.append((i, arr[i]))

    def find_consecutive_pairs(points, min_gap, max_gap, used_indices):
        pairs = []
        for i in range(len(points) - 1):
            idx1, val1 = points[i]
            idx2, val2 = points[i + 1]
            gap = abs(idx1 - idx2)
            if idx1 in used_indices or idx2 in used_indices:
                continue
            if min_gap <= gap <= max_gap and abs(val1 - val2) / ((val1 + val2) / 2) < tolerance:
                center = (val1 + val2) / 2
                mid_idx = (idx1 + idx2) // 2
                pairs.append({'center': center, 'points': [points[i], points[i + 1]], 'mid_idx': mid_idx})
                used_indices.update([idx1, idx2])
        return pairs

    top_zones = find_consecutive_pairs(peaks, 0, top_max_gap, used_peak_indices)
    bottom_zones = find_consecutive_pairs(troughs, bottom_min_gap, bottom_max_gap, used_trough_indices)

    return {
        'double_top_zones': top_zones,
        'double_bottom_zones': bottom_zones,
        'peaks': peaks,
        'troughs': troughs
    }

# === Step 3: Head and Shoulders Detection ===
def detect_head_and_shoulders(series, tolerance=0.03, min_gap=3, max_gap=15):
    arr = series.values
    peaks = [(i, arr[i]) for i in range(1, len(arr)-1) if arr[i] > arr[i-1] and arr[i] > arr[i+1]]
    troughs = [(i, arr[i]) for i in range(1, len(arr)-1) if arr[i] < arr[i-1] and arr[i] < arr[i+1]]
    hns = []
    inverse_hns = []

    def find_pattern(points, is_inverse=False):
        for i in range(len(points) - 4):
            p1, p2, p3, p4, p5 = points[i:i+5]
            idxs = [pt[0] for pt in [p1, p2, p3, p4, p5]]
            vals = [pt[1] for pt in [p1, p2, p3, p4, p5]]
            gap1 = idxs[1] - idxs[0]
            gap2 = idxs[2] - idxs[1]
            gap3 = idxs[3] - idxs[2]
            gap4 = idxs[4] - idxs[3]
            if not (min_gap <= gap1 <= max_gap and min_gap <= gap2 <= max_gap and min_gap <= gap3 <= max_gap and min_gap <= gap4 <= max_gap):
                continue
            if is_inverse:
                if vals[1] < vals[0] and vals[3] < vals[4] and vals[2] < vals[1] and vals[2] < vals[3]:
                    inverse_hns.append({'head_idx': idxs[2], 'head_val': vals[2]})
            else:
                if vals[1] > vals[0] and vals[3] > vals[4] and vals[2] > vals[1] and vals[2] > vals[3]:
                    hns.append({'head_idx': idxs[2], 'head_val': vals[2]})

    find_pattern(peaks, is_inverse=False)
    find_pattern(troughs, is_inverse=True)

    return hns, inverse_hns

# === Step 4: Plot with Midpoint Markers and H&S ===
def plot_ticker(df, series, info, hns, inverse_hns, symbol):
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(df.index, series, label=f'{symbol} Close', color='black')

    for i, val in info['peaks']:
        ax.plot(df.index[i], val, 'r^', markersize=8)
    for i, val in info['troughs']:
        ax.plot(df.index[i], val, 'bv', markersize=8)

    for zone in info['double_top_zones']:
        mid_idx = zone['mid_idx']
        mid_val = series.iloc[mid_idx]
        ax.plot(df.index[mid_idx], mid_val, marker='^', color='gold', markersize=6)

    for zone in info['double_bottom_zones']:
        mid_idx = zone['mid_idx']
        mid_val = series.iloc[mid_idx]
        ax.plot(df.index[mid_idx], mid_val, marker='v', color='gold', markersize=6)

    for pattern in hns:
        ax.plot(df.index[pattern['head_idx']], pattern['head_val'], marker='o', color='purple', markersize=10)
        ax.text(df.index[pattern['head_idx']], pattern['head_val'], 'H&S', color='purple', fontsize=10, ha='center')

    for pattern in inverse_hns:
        ax.plot(df.index[pattern['head_idx']], pattern['head_val'], marker='o', color='blue', markersize=10)
        ax.text(df.index[pattern['head_idx']], pattern['head_val'], 'Inv H&S', color='blue', fontsize=10, ha='center')

    ax.set_title(f'{symbol} Pattern Detection')
    ax.set_xlabel('Date')
    ax.set_ylabel('Price')
    ax.grid(True)
    plt.tight_layout()
    plt.show()

# === Run for Stocks and Crypto ===
if __name__ == "__main__":
    stock_tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
    crypto_tickers = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "ADA-USD"]
    all_tickers = stock_tickers + crypto_tickers

    for symbol in all_tickers:
        print(f"\n=== {symbol} ===")
        df = fetch_data(symbol)
        series = df['Close']
        info = detect_double_top_bottom(series, tolerance=0.03, top_max_gap=10, bottom_min_gap=5, bottom_max_gap=15)
        hns, inverse_hns = detect_head_and_shoulders(series)

        print("\n📍 Double Top Pairs:")
        for zone in info['double_top_zones']:
            dates = [df.index[i].strftime('%Y-%m-%d') for i, _ in zone['points']]
            print(f"  - {dates[0]} and {dates[1]}")

        print("\n📍 Double Bottom Pairs:")
        for zone in info['double_bottom_zones']:
            dates = [df.index[i].strftime('%Y-%m-%d') for i, _ in zone['points']]
            print(f"  - {dates[0]} and {dates[1]}")

        print("\n🎯 Head and Shoulders:")
        for pattern in hns:
            print(f"  - Head at {df.index[pattern['head_idx']].strftime('%Y-%m-%d')}")

        print("\n🎯 Inverse Head and Shoulders:")
        for pattern in inverse_hns:
            print(f"  - Head at {df.index[pattern['head_idx']].strftime('%Y-%m-%d')}")

        plot_ticker(df, series, info, hns, inverse_hns, symbol)
