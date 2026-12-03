import pandas as pd

SUPPORTED_THRESHOLD_PCTS = (0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 50.0)


def moving_average(values: list[float], window: int) -> float:
    if window <= 0:
        raise ValueError("window must be positive")
    if len(values) < window:
        raise ValueError("not enough values for the selected window")
    return sum(values[-window:]) / window


def momentum(values: list[float], lookback: int) -> float:
    if lookback <= 0:
        raise ValueError("lookback must be positive")
    if len(values) <= lookback:
        raise ValueError("not enough values for the selected lookback")
    return values[-1] - values[-1 - lookback]


def classify_trend(
    prices: list[float],
    short_window: int = 20,
    long_window: int = 60,
    momentum_lookback: int = 15,
) -> str:
    short_ma = moving_average(prices, short_window)
    long_ma = moving_average(prices, long_window)
    recent_momentum = momentum(prices, momentum_lookback)

    if short_ma > long_ma and recent_momentum > 0:
        return "bullish"
    if short_ma < long_ma and recent_momentum < 0:
        return "bearish"
    return "neutral"


def add_moving_average(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    result = frame.copy()
    result[f"ma_{window}"] = result["close"].rolling(window=window, min_periods=window).mean()
    return result


def validate_threshold_pct(threshold_pct: float) -> float:
    """Return a normalized supported threshold percentage."""

    normalized = float(threshold_pct)
    if normalized not in SUPPORTED_THRESHOLD_PCTS:
        supported_values = ", ".join(f"{value:g}" for value in SUPPORTED_THRESHOLD_PCTS)
        raise ValueError(f"threshold_pct must be one of: {supported_values}")
    return normalized


def add_cross_signal(frame: pd.DataFrame, ma_column: str) -> pd.DataFrame:
    result = frame.copy()
    previous_close = result["close"].shift(1)
    previous_ma = result[ma_column].shift(1)

    crossed_above = (previous_close <= previous_ma) & (result["close"] > result[ma_column])
    crossed_below = (previous_close >= previous_ma) & (result["close"] < result[ma_column])

    result["signal"] = "hold"
    result.loc[crossed_above.fillna(False), "signal"] = "buy"
    result.loc[crossed_below.fillna(False), "signal"] = "sell"
    return result


def add_threshold_signal(
    frame: pd.DataFrame,
    base_column: str,
    threshold_pct: float,
) -> pd.DataFrame:
    """Add signals when close crosses beyond a multiplicative band around a base."""

    threshold_pct = validate_threshold_pct(threshold_pct)
    threshold_multiplier = 1 + threshold_pct / 100

    result = frame.copy()
    upper_band = result[base_column] * threshold_multiplier
    lower_band = result[base_column] / threshold_multiplier
    previous_close = result["close"].shift(1)
    previous_upper_band = upper_band.shift(1)
    previous_lower_band = lower_band.shift(1)

    crossed_above = (previous_close <= previous_upper_band) & (result["close"] > upper_band)
    crossed_below = (previous_close >= previous_lower_band) & (result["close"] < lower_band)

    result["signal"] = "hold"
    result.loc[crossed_above.fillna(False), "signal"] = "buy"
    result.loc[crossed_below.fillna(False), "signal"] = "sell"
    return result
