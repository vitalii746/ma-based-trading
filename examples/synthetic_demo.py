"""Offline demonstration of the unleveraged signal engine using synthetic prices."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from trend_regime_detection.backtest import simulate_ma_strategy

def main() -> None:
    rng = np.random.default_rng(42)
    n = 900
    drift = np.repeat([0.0015, -0.0015, 0.001, -0.0007, 0.0015, 0.0002], 150)
    close = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.018, n)))
    opens = np.r_[100, close[:-1]]
    frame = pd.DataFrame({
        "datetime": pd.bdate_range("2020-01-01", periods=n),
        "open": opens, "high": np.maximum(opens, close) * 1.005,
        "low": np.minimum(opens, close) * 0.995, "close": close,
        "volume": np.full(n, 100000),
    })
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    records = []
    fig, ax = plt.subplots(figsize=(10, 5))
    for window in (50, 100, 200):
        result = simulate_ma_strategy(frame, ma_window=window, threshold_pct=5,
                                      fee=0.01, return_history=True,
                                      simulation_start_date=frame["datetime"].iloc[200])
        history = result.pop("history")
        records.append({"ma_window": window, **result})
        dates = pd.to_datetime(history["datetime"])
        ax.plot(dates, history["strategy_portfolio_usd"], label=f"MA{window}")
        if window == 50:
            ax.plot(dates, history["buy_and_hold_portfolio_usd"], linestyle="--", label="Buy and hold")
    summary = pd.DataFrame(records)
    summary.to_csv(out / "synthetic_summary.csv", index=False)
    ax.set(title="Synthetic demonstration (not historical performance)", ylabel="Simulated portfolio value (USD)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "synthetic_equity.png", dpi=150)
    plt.close(fig)
    print(summary[["ma_window", "profit_pct", "buy_and_hold_pct", "trades"]].to_string(index=False))

if __name__ == "__main__":
    main()
