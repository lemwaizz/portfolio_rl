"""
data/fetch_data.py

Downloads real stock price data from Yahoo Finance.
Uses AAPL, MSFT, GOOGL — consistently available, high liquidity,
well-studied assets ideal for portfolio management RL.

Run once before training:
    python data/fetch_data.py

Saves:
    data/prices.npy       shape (T, 3) float32
    data/prices.csv       human-readable
    data/prices_plot.png  visual inspection
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("data", exist_ok=True)

TICKERS    = {"AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Google"}
START_DATE = "2018-01-01"
END_DATE   = "2024-01-01"


def fetch():
    print("Fetching price data from Yahoo Finance...")
    print(f"Tickers : {list(TICKERS.keys())}")
    print(f"Period  : {START_DATE} → {END_DATE}\n")

    raw = yf.download(
        list(TICKERS.keys()),
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        progress=True,
    )["Close"]

    # Ensure consistent column order
    raw = raw[list(TICKERS.keys())]
    raw = raw.ffill().dropna()

    print(f"\nRows downloaded : {len(raw)}")
    print(f"Date range      : {raw.index[0].date()} → {raw.index[-1].date()}")
    print(f"\nPrice summary (USD):")
    print(raw.describe().round(2).to_string())

    return raw


def validate(df):
    print("\nQuality checks")
    for col in df.columns:
        rets   = df[col].pct_change().dropna()
        spikes = (rets.abs() > 0.15).sum()
        print(f"  {col:<6}: min=${df[col].min():.2f}  max=${df[col].max():.2f}"
              f"  daily_vol={rets.std()*100:.2f}%  "
              f"days >15% move: {spikes}")


def save(df):
    arr = df.values.astype(np.float32)
    np.save("data/prices.npy", arr)
    df.to_csv("data/prices.csv")
    print(f"\nSaved → data/prices.npy   shape {arr.shape}")
    print(f"Saved → data/prices.csv")
    return arr


def plot(df):
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    colors    = ["#378ADD", "#1D9E75", "#7F77DD"]
    names     = list(TICKERS.values())

    for ax, col, color, name in zip(axes, df.columns, colors, names):
        ax.plot(df.index, df[col], color=color, linewidth=1.0)
        ax.set_ylabel(f"{col} (USD)", fontsize=10)
        ax.set_title(f"{name} ({col}) — daily closing price", fontsize=10)
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Date")
    plt.suptitle("Portfolio Assets — Yahoo Finance Data  (2018–2024)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("data/prices_plot.png", dpi=150, bbox_inches="tight")
    print("Saved → data/prices_plot.png")
    plt.close()


if __name__ == "__main__":
    df = fetch()
    validate(df)
    save(df)
    plot(df)
    print("\nDone. Environment will auto-load data/prices.npy on startup.")