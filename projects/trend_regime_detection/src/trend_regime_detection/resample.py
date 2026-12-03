import pandas as pd


def resample_intraday(frame: pd.DataFrame, hours: int) -> pd.DataFrame:
    if hours <= 1:
        raise ValueError("hours must be greater than 1 for resampling")

    working = frame.sort_values("datetime").copy()
    working["session_date"] = working["datetime"].dt.normalize()
    working["bar_number"] = working.groupby("session_date").cumcount()
    working["group_id"] = working["bar_number"] // hours

    completed_groups = working.groupby(["session_date", "group_id"])["datetime"].transform("size") == hours
    working = working.loc[completed_groups].copy()

    result = (
        working.groupby(["session_date", "group_id"], as_index=False)
        .agg(
            datetime=("datetime", "last"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            symbol=("symbol", "last"),
        )
        .drop(columns=["session_date", "group_id"])
    )
    result["timeframe"] = f"H{hours}"
    return result


def resample_daily_to_weekly(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily bars into weekly bars ending on Friday."""

    if frame.empty:
        result = frame.copy()
        result["timeframe"] = "W1"
        return result

    working = frame.sort_values("datetime").copy()
    working["week_period"] = working["datetime"].dt.to_period("W-FRI")

    result = (
        working.groupby("week_period", as_index=False)
        .agg(
            datetime=("datetime", "last"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            symbol=("symbol", "last"),
        )
        .sort_values("datetime")
        .drop(columns=["week_period"])
        .reset_index(drop=True)
    )
    result["timeframe"] = "W1"
    return result
